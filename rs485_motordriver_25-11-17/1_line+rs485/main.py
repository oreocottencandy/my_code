# main.py
import sys
import cv2
import time
import numpy as np
import math

from lane_vision import LaneVision
from qt_warp_ui import WarpControlUI
from mdrobot_lib import MDRobotRS485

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

PORT = "COM7"
BAUD = 57600
TIMEOUT = 0.2

TMID = 184
DEV_ID = 1

MID_MOTOR = 183
PID_REQ_PID_DATA = 4
PID_VEL_CMD = 130
PID_POSI_VEL_CMD = 219
PID_MAIN_DATA = 193

# ===== AGV 기구 / 튜닝 값 =====
WHEEL_R = 0.0358  # 바퀴 반지름 (m)
TRACK_L = 0.20  # 좌우 바퀴 거리 (m)
BASE_V = 0.25  # 기본 전진 속도 (m/s)
K_OMEGA = 1.4  # 조향 게인

# ===== AGV 튜닝값(일단 안전하게 작게) =====
CONF_TH = 0.55

# "목표 전진 속도"를 rpm으로 직접 정하면 가장 단순함
BASE_RPM = 150  # 처음엔 50~150 정도로 천천히
KP_TURN = 250  # error_norm에 곱해서 좌/우 rpm 차를 만듦
MAX_RPM = 500  # 안전 상한 (나중에 올려)

TX_PERIOD = 0.02  # 20ms(50Hz) 정도 권장 (너무 빠르면 통신 꼬임)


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


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def ms_to_rpm(v_ms, wheel_r):
    return int(v_ms / (2 * math.pi * wheel_r) * 60.0)


def compute_lr_rpm(error_px, img_w):
    # -1 ~ +1
    e = -clamp(error_px / (img_w * 0.5), -1.0, 1.0)

    omega = K_OMEGA * e

    vL = BASE_V - omega * (TRACK_L / 2.0)
    vR = BASE_V + omega * (TRACK_L / 2.0)

    rpmL = clamp(ms_to_rpm(vL, WHEEL_R), -MAX_RPM, MAX_RPM)
    rpmR = clamp(ms_to_rpm(vR, WHEEL_R), -MAX_RPM, MAX_RPM)

    return int(rpmL), int(rpmR)


def main():
    md = MDRobotRS485(
        port=PORT,
        baudrate=BAUD,
        timeout=TIMEOUT,
        tmid=TMID,
        dev_id=DEV_ID,
        mid_motor=MID_MOTOR,
        pid_req_pid_data=PID_REQ_PID_DATA,
        pid_vel_cmd=PID_VEL_CMD,
        pid_posi_vel_cmd=PID_POSI_VEL_CMD,
        pid_main_data=PID_MAIN_DATA,
    )

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    ret, frame = cap.read()
    if not ret:
        print("Camera open failed")
        md.close()
        return

    h, w = frame.shape[:2]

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

    app = QApplication(sys.argv)
    ui = WarpControlUI(vision, w, h)
    ui.show()

    # ✅ 추가: 라인트레이싱 ON/OFF 플래그
    tracing_enabled = False

    # ✅ UI 버튼과 연결될 콜백
    def _start():
        nonlocal tracing_enabled
        tracing_enabled = True

    def _stop():
        nonlocal tracing_enabled
        tracing_enabled = False
        # Stop 버튼 누르면 즉시 모터 정지 1회 전송
        try:
            md.pnt_vel_cmd(1, 0, 1, 0, 0)
        except:
            pass

    # ✅ ui에 콜백 주입 (qt_warp_ui.py에 on_start/on_stop 있어야 함)
    ui.on_start = _start
    ui.on_stop = _stop

    last_tx = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                app.processEvents()
                continue

            out = vision.process(frame)
            thresh = out["thresh"]

            center_x, conf, conf_dbg, stats = front_center_and_confidence(thresh)

            # ✅ Start/Stop에 따라 라인트레이싱 계산 여부 결정
            if not tracing_enabled:
                rpmL, rpmR = 0, 0
            else:
                if (center_x is None) or (conf < CONF_TH):
                    rpmL, rpmR = 0, 0
                else:
                    rpmL, rpmR = compute_lr_rpm(stats["error"], thresh.shape[1])

            # ---- 주기 맞춰 전송 ----
            now = time.time()
            if now - last_tx >= TX_PERIOD:
                # ✅ 네가 이미 맞춰둔 모터 방향/채널 보정 유지
                md.pnt_vel_cmd(
                    m0_enable=1, m0_rpm=rpmR, m1_enable=1, m1_rpm=-rpmL, ret_type=0
                )
                last_tx = now

            dbg = out["src_vis"].copy()
            # ✅ 상태 표시 추가 (RUN/STOP)
            state_txt = "RUN" if tracing_enabled else "STOP"

            cv2.putText(
                dbg,
                f"[{state_txt}] conf={conf:.2f} rpmL={rpmL} rpmR={rpmR}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
            )

            cv2.imshow("src_points", dbg)
            cv2.imshow("thresh", thresh)
            cv2.imshow("conf_dbg", conf_dbg)

            if cv2.waitKey(1) & 0xFF == 27:
                break

            app.processEvents()

    finally:
        try:
            md.pnt_vel_cmd(1, 0, 1, 0, 0)
        except:
            pass

        cap.release()
        cv2.destroyAllWindows()
        md.close()


if __name__ == "__main__":
    main()
