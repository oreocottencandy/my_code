# main.py
import sys
import cv2
import time
import numpy as np

from lane_vision import LaneVision
from qt_warp_ui import WarpControlUI

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer


# ===== 사용자 설정 =====
CAM_INDEX = 0
FRAME_W = 1920
FRAME_H = 1080

PARAM_FILE = "wrap_params.json"

SRC_DEFAULT = {
    "x0": 0,
    "y0": 335,
    "x1": 1919,
    "y1": 335,
    "x2": 150,
    "y2": 200,
    "x3": 1750,
    "y3": 200,
}

WHITE_LOWER = (0, 230, 0)
WHITE_UPPER = (255, 255, 255)
YELLOW_LOWER = (15, 30, 100)
YELLOW_UPPER = (35, 204, 255)

ROI_POLYGON = None
THRESH_VALUE = 1
THRESH_MAX = 255


# ==============================
#   Line center + confidence
# ==============================
def front_center_and_confidence(thresh: np.ndarray):
    """
    thresh: 0/255 이진 이미지 (warp+roi+threshold 결과)
    return:
      center_x (int|None),
      conf (float 0~1),
      debug (BGR 이미지),
      stats (dict)
    """
    H, W = thresh.shape[:2]
    debug = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    ys, xs = np.where(thresh > 0)
    n = len(xs)

    if n < 80:
        cv2.putText(
            debug,
            "conf:0.00 (no line)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
        return (
            None,
            0.0,
            debug,
            {
                "white_ratio": 0.0,
                "peak_norm": 0.0,
                "peak_width_ratio": 0.0,
                "width_ratio": 0.0,
                "height_ratio": 0.0,
                "slenderness": 0.0,
            },
        )

    # ---- center (mean x) ----
    center_x = int(np.mean(xs))

    # ---- histogram (전체 ROI) ----
    hist = np.sum(thresh, axis=0).astype(np.float32)
    peak = float(np.max(hist))
    peak_x = int(np.argmax(hist))
    peak_norm = peak / (255.0 * H + 1e-9)

    # ✅ B) peak width (피크 주변에서 "충분히 큰" 구간 폭)
    # 0.6은 시작값: 더 엄격=0.7, 더 관대=0.5
    level = 0.6 * peak
    if peak <= 1.0:
        peak_width = 0
    else:
        left = peak_x
        while left > 0 and hist[left] >= level:
            left -= 1
        right = peak_x
        while right < (W - 1) and hist[right] >= level:
            right += 1
        peak_width = max(0, right - left - 1)

    peak_width_ratio = peak_width / (W + 1e-9)

    # ---- shape (bounding box 기반) ----
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    width = x_max - x_min + 1
    height_span = y_max - y_min + 1

    width_ratio = width / (W + 1e-9)
    height_ratio = height_span / (H + 1e-9)
    slenderness = height_span / (width + 1e-9)

    white_ratio = n / (H * W + 1e-9)

    # ---- scoring ----
    def clamp01(v):
        return max(0.0, min(1.0, float(v)))

    s_peak = clamp01((peak_norm - 0.02) / (0.30 - 0.02))
    s_h = clamp01((height_ratio - 0.20) / (0.90 - 0.20))
    s_w_inv = clamp01((0.20 - width_ratio) / 0.20)
    s_slend = clamp01((slenderness - 2.0) / (12.0 - 2.0))
    s_white = clamp01((white_ratio - 0.001) / (0.04 - 0.001))

    # ✅ B) peak width score: "너무 넓으면" 덩어리 가능성 ↑ → 감점
    # 전방 시작값: 2%~18% 사이가 적당하다고 가정(환경 따라 튜닝)
    #   - 너무 좁으면 점/노이즈일 수 있어 약간 감점되게 구성
    #   - 너무 넓으면 물체/반사일 확률 높아 감점
    s_pw = clamp01((0.18 - peak_width_ratio) / (0.18 - 0.02))

    conf = clamp01(
        0.28 * s_peak
        + 0.22 * s_h
        + 0.16 * s_w_inv
        + 0.12 * s_slend
        + 0.08 * s_white
        + 0.14 * s_pw  # ✅ 추가
    )

    # ---- debug draw ----
    screen_center = W // 2
    error = center_x - screen_center

    cv2.rectangle(debug, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    cv2.line(debug, (screen_center, 0), (screen_center, H - 1), (255, 0, 0), 2)
    cv2.line(debug, (center_x, 0), (center_x, H - 1), (0, 0, 255), 2)
    cv2.line(debug, (peak_x, 0), (peak_x, H - 1), (0, 255, 255), 2)

    # peak width 범위도 표시(선택)
    if peak_width > 0:
        cv2.line(debug, (left + 1, 0), (left + 1, H - 1), (255, 255, 0), 1)
        cv2.line(debug, (right - 1, 0), (right - 1, H - 1), (255, 255, 0), 1)

    txt1 = f"conf:{conf:.2f} err:{error} center:{center_x} peak:{peak_x}"
    txt2 = f"pwR:{peak_width_ratio:.3f} wR:{width_ratio:.2f} hR:{height_ratio:.2f} peakN:{peak_norm:.2f}"
    cv2.putText(
        debug, txt1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2
    )
    cv2.putText(
        debug, txt2, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )

    stats = {
        "white_ratio": float(white_ratio),
        "peak_norm": float(peak_norm),
        "peak_width_ratio": float(peak_width_ratio),
        "width_ratio": float(width_ratio),
        "height_ratio": float(height_ratio),
        "slenderness": float(slenderness),
        "peak_x": int(peak_x),
        "center_x": int(center_x),
        "error": int(error),
    }
    return center_x, conf, debug, stats


# ==============================
#   Histogram debug image
# ==============================
def make_hist_image_from_thresh(thresh_img: np.ndarray):
    """
    thresh_img: 0/255 이진 이미지
    return: hist_img(BGR), peak_x(int), hist(np.ndarray)
    """
    H, W = thresh_img.shape[:2]

    # ✅ 전체 ROI 히스토그램 (x축으로 흰색 누적)
    hist = np.sum(thresh_img, axis=0).astype(np.float32)
    peak_x = int(np.argmax(hist))

    # 시각화용 이미지
    hist_h = 200
    hist_img = np.zeros((hist_h, W, 3), dtype=np.uint8)

    maxv = float(np.max(hist)) + 1e-9

    for x in range(W):
        v = int((hist[x] / maxv) * (hist_h - 1))
        cv2.line(
            hist_img,
            (x, hist_h - 1),
            (x, hist_h - 1 - v),
            (255, 255, 255),
            1,
        )

    # 피크 표시
    cv2.line(hist_img, (peak_x, 0), (peak_x, hist_h - 1), (0, 0, 255), 2)
    cv2.putText(
        hist_img,
        f"peak_x={peak_x}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    return hist_img, peak_x, hist


def main():
    # ---- OpenCV camera ----
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    ret, frame = cap.read()
    if not ret:
        print("Camera open failed")
        return

    h, w = frame.shape[:2]

    # ---- Vision ----
    vision = LaneVision(
        param_file=PARAM_FILE,
        frame_w=w,
        frame_h=h,
        src_default=SRC_DEFAULT,
        white_lower=WHITE_LOWER,
        white_upper=WHITE_UPPER,
        yellow_lower=YELLOW_LOWER,
        yellow_upper=YELLOW_UPPER,
        roi_polygon=ROI_POLYGON,
        thresh_value=THRESH_VALUE,
        thresh_max=THRESH_MAX,
    )

    # ---- PyQt UI ----
    app = QApplication(sys.argv)
    ui = WarpControlUI(vision, w, h)
    ui.show()

    # ---- Frame loop via Qt Timer ----
    def loop():
        ret, frame = cap.read()
        if not ret:
            return

        out = vision.process(frame)

        # 기본 디버그
        cv2.imshow("src_points", out["src_vis"])
        cv2.imshow("thresh", out["thresh"])

        # ---- 전방: center + confidence ----
        center_x, conf, dbg, stats = front_center_and_confidence(out["thresh"])
        cv2.imshow("front_debug", dbg)

        # ---- 히스토그램 디버그 ----
        hist_img, peak_x, _ = make_hist_image_from_thresh(out["thresh"])
        cv2.imshow("histogram", hist_img)

        # ---- 주행 yes/no (전방만 일단) ----
        # 시작 임계값: 0.55 (환경에 따라 0.4~0.7 튜닝)
        drive_yes = (center_x is not None) and (conf > 0.55)

        # 화면에 표시(원하면)
        if drive_yes:
            cv2.putText(
                dbg,
                "DRIVE: YES",
                (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                dbg,
                "DRIVE: NO",
                (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )

        # ESC 종료
        if cv2.waitKey(1) & 0xFF == 27:
            app.quit()

    timer = QTimer()
    timer.timeout.connect(loop)
    timer.start(10)

    app.exec()

    # ---- Cleanup ----
    timer.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
