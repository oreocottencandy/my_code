import os
import json
import cv2
import numpy as np

# ================= 설정 =================
CTRL_WIN = "wrap_ctrl"
PARAM_FILE = "wrap_params.json"

IMAGE_PATH = "./line_tracer/line_img/line_img_1.jpg"  # ⭐ 여기에 테스트 이미지 경로


def nothing(x):
    pass


# ================= JSON 저장/로드 =================
def default_params(w, h):
    return {
        "x0": 0,
        "y0": int(h * 0.7),
        "x1": w - 1,
        "y1": int(h * 0.7),
        "x2": int(w * 0.2),
        "y2": int(h * 0.4),
        "x3": int(w * 0.8),
        "y3": int(h * 0.4),
    }


def load_params(w, h):
    params = default_params(w, h)
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            for k in params:
                if k in loaded:
                    params[k] = int(loaded[k])
        except Exception as e:
            print("JSON 로드 실패, 기본값 사용:", e)
    return params


def save_params(params):
    with open(PARAM_FILE, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    print("[SAVE]", params)


# ================= 트랙바 =================
def init_trackbars(w, h, params):
    cv2.namedWindow(CTRL_WIN, cv2.WINDOW_NORMAL)

    for k in ["x0", "x1", "x2", "x3"]:
        cv2.createTrackbar(k, CTRL_WIN, params[k], w - 1, nothing)
    for k in ["y0", "y1", "y2", "y3"]:
        cv2.createTrackbar(k, CTRL_WIN, params[k], h - 1, nothing)


def get_params():
    return {
        "x0": cv2.getTrackbarPos("x0", CTRL_WIN),
        "y0": cv2.getTrackbarPos("y0", CTRL_WIN),
        "x1": cv2.getTrackbarPos("x1", CTRL_WIN),
        "y1": cv2.getTrackbarPos("y1", CTRL_WIN),
        "x2": cv2.getTrackbarPos("x2", CTRL_WIN),
        "y2": cv2.getTrackbarPos("y2", CTRL_WIN),
        "x3": cv2.getTrackbarPos("x3", CTRL_WIN),
        "y3": cv2.getTrackbarPos("y3", CTRL_WIN),
    }


def get_src_points():
    p = get_params()
    return np.float32(
        [
            [p["x0"], p["y0"]],
            [p["x1"], p["y1"]],
            [p["x2"], p["y2"]],
            [p["x3"], p["y3"]],
        ]
    )


def draw_src_points(image):
    vis = image.copy()
    src = get_src_points().astype(int)

    for i, (x, y) in enumerate(src):
        cv2.circle(vis, (x, y), 8, (0, 0, 255), -1)
        cv2.putText(
            vis,
            f"P{i}",
            (x + 5, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    cv2.polylines(vis, [src], True, (255, 0, 0), 2)
    return vis


# ================= 영상 처리 =================
def color_filter(image):
    hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)

    lower_white = np.array([0, 230, 0])
    upper_white = np.array([255, 255, 255])
    white_mask = cv2.inRange(hls, lower_white, upper_white)

    yellow_lower = np.array([15, 30, 100])
    yellow_upper = np.array([35, 204, 255])
    yellow_mask = cv2.inRange(hls, yellow_lower, yellow_upper)

    mask = cv2.bitwise_or(white_mask, yellow_mask)
    return cv2.bitwise_and(image, image, mask=mask)


def roi(image):
    h, w = image.shape[:2]
    mask = np.zeros_like(image)
    polygon = np.array([[(0, h), (w, h), (w, 0), (0, 0)]], dtype=np.int32)
    cv2.fillPoly(mask, polygon, (255, 255, 255))
    return cv2.bitwise_and(image, mask)


def wrapping(image):
    h, w = image.shape[:2]
    src = get_src_points()
    dst = np.float32([[0, h], [w, h], [0, 0], [w, 0]])

    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, M, (w, h))
    return warped


# ================= 중앙선(1개) 중심 검출 =================
def centerline_single_scan(thresh, y_list=(0.85, 0.80, 0.75), min_white=20):
    """
    thresh : 0/255 이진 이미지
    y_list : 사용할 y 위치 비율 (아래쪽 기준)
    min_white : 해당 라인에서 필요한 최소 흰 픽셀 수

    return
    -------
    center_x : int or None
    debug_img : 시각화용 이미지 (BGR)
    """
    h, w = thresh.shape[:2]
    debug = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    centers = []

    for r in y_list:
        y = int(h * r)
        row = thresh[y, :]

        xs = np.where(row > 0)[0]
        if xs.size < min_white:
            cv2.line(debug, (0, y), (w - 1, y), (80, 80, 80), 1)
            continue

        center = int(xs.mean())
        centers.append(center)

        cv2.line(debug, (0, y), (w - 1, y), (0, 255, 255), 1)
        cv2.circle(debug, (center, y), 5, (0, 255, 0), -1)

    if len(centers) == 0:
        return None, debug

    center_x = int(np.mean(centers))

    # 최종 중심선
    cv2.line(debug, (center_x, h - 1), (center_x, 0), (0, 255, 0), 2)

    return center_x, debug


# ================= main =================
def main():
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        print("이미지 로드 실패:", IMAGE_PATH)
        return

    h, w = image.shape[:2]

    params = load_params(w, h)
    init_trackbars(w, h, params)

    print("[w] 현재 src 값 JSON 저장")
    print("[ESC] 종료")

    while True:
        filtered = color_filter(image)
        warped = wrapping(filtered)
        roi_img = roi(warped)

        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

        # (선택) 노이즈 줄이기: 필요 없으면 주석 처리
        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

        # ✅ 중앙선 중심 검출
        center_x, lane_debug = centerline_single_scan(thresh)

        # 화면 중앙 대비 오차 (있으면 출력)
        if center_x is not None:
            error_px = center_x - (thresh.shape[1] // 2)
            print(f"center_x={center_x}, error_px={error_px}")
        else:
            print("center line not detected")

        # ---- 디버그 출력 ----
        cv2.imshow("src_points", draw_src_points(image))
        cv2.imshow("thresh", thresh)
        cv2.imshow("lane_debug", lane_debug)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("w"):
            save_params(get_params())
        elif key == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
