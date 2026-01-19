import os
import json
import cv2
import numpy as np

# ================= 트랙바/저장 설정 =================
CTRL_WIN = "wrap_ctrl"
PARAM_FILE = "wrap_params.json"


def nothing(x):
    pass


def default_params(w, h):
    # 기존에 쓰던 초기값 베이스
    return {
        "x0": 0,
        "y0": 335,
        "x1": w - 1,
        "y1": 335,
        "x2": 150,
        "y2": 200,
        "x3": w - 170,
        "y3": 200,
    }


def load_params(w, h):
    params = default_params(w, h)
    if os.path.exists(PARAM_FILE):
        try:
            with open(PARAM_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)

            # 키가 일부만 있어도 섞어서 사용
            for k in params.keys():
                if k in loaded and isinstance(loaded[k], int):
                    params[k] = loaded[k]
        except Exception as e:
            print("JSON 로드 실패, 기본값 사용:", e)

    # 안전하게 범위 클램프
    params["x0"] = int(np.clip(params["x0"], 0, w - 1))
    params["x1"] = int(np.clip(params["x1"], 0, w - 1))
    params["x2"] = int(np.clip(params["x2"], 0, w - 1))
    params["x3"] = int(np.clip(params["x3"], 0, w - 1))
    params["y0"] = int(np.clip(params["y0"], 0, h - 1))
    params["y1"] = int(np.clip(params["y1"], 0, h - 1))
    params["y2"] = int(np.clip(params["y2"], 0, h - 1))
    params["y3"] = int(np.clip(params["y3"], 0, h - 1))
    return params


def save_params(params):
    try:
        with open(PARAM_FILE, "w", encoding="utf-8") as f:
            json.dump(params, f, indent=2)
        print(f"[SAVE] {PARAM_FILE} 저장 완료:", params)
    except Exception as e:
        print("[SAVE] 저장 실패:", e)


def init_trackbars(w, h, params):
    cv2.namedWindow(CTRL_WIN, cv2.WINDOW_NORMAL)

    cv2.createTrackbar("x0", CTRL_WIN, params["x0"], w - 1, nothing)
    cv2.createTrackbar("y0", CTRL_WIN, params["y0"], h - 1, nothing)

    cv2.createTrackbar("x1", CTRL_WIN, params["x1"], w - 1, nothing)
    cv2.createTrackbar("y1", CTRL_WIN, params["y1"], h - 1, nothing)

    cv2.createTrackbar("x2", CTRL_WIN, params["x2"], w - 1, nothing)
    cv2.createTrackbar("y2", CTRL_WIN, params["y2"], h - 1, nothing)

    cv2.createTrackbar("x3", CTRL_WIN, params["x3"], w - 1, nothing)
    cv2.createTrackbar("y3", CTRL_WIN, params["y3"], h - 1, nothing)


def get_params_from_trackbars():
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
    p = get_params_from_trackbars()
    return np.float32(
        [
            [p["x0"], p["y0"]],
            [p["x1"], p["y1"]],
            [p["x2"], p["y2"]],
            [p["x3"], p["y3"]],
        ]
    )


def draw_src_points(frame):
    vis = frame.copy()
    src = get_src_points().astype(int)

    for i, (x, y) in enumerate(src):
        cv2.circle(vis, (x, y), 8, (0, 0, 255), -1)
        cv2.putText(
            vis, f"P{i}", (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )
    cv2.polylines(vis, [src], True, (255, 0, 0), 2)
    return vis


# ================= 영상 처리 함수 =================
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
    dst = np.float32(
        [
            [0, h],
            [w, h],
            [0, 0],
            [w, 0],
        ]
    )

    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)

    warped = cv2.warpPerspective(image, M, (w, h))
    return warped, Minv


def process_frame(frame):
    filtered_image = color_filter(frame)
    warped_img, _ = wrapping(filtered_image)
    roi_image = roi(warped_img)

    gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    # cv2.imshow("original", frame)
    cv2.imshow("src_points", draw_src_points(frame))
    # cv2.imshow("filtered", filtered_image)
    # cv2.imshow("warped", warped_img)
    cv2.imshow("thresh", thresh)


# ================= main =================
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    if not cap.isOpened():
        print("Camera open failed")
        return

    ret, frame = cap.read()
    if not ret:
        print("First frame read failed")
        return

    h, w = frame.shape[:2]

    # ✅ JSON 로드 후 트랙바 초기화
    params = load_params(w, h)
    init_trackbars(w, h, params)

    print("[w] 현재 src값 JSON 저장")
    print("[ESC] 종료")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        process_frame(frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("w"):
            save_params(get_params_from_trackbars())
        elif key == 27:  # ESC
            # ✅ 종료 직전 자동 저장
            # save_params(get_params_from_trackbars())
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
