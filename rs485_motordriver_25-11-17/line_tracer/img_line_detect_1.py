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
            vis, f"P{i}", (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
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

        # cv2.imshow("original", image)
        cv2.imshow("src_points", draw_src_points(image))
        # cv2.imshow("filtered", filtered)
        # cv2.imshow("warped", warped)
        cv2.imshow("thresh", thresh)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("w"):
            save_params(get_params())
        elif key == 27:
            # save_params(get_params())
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
