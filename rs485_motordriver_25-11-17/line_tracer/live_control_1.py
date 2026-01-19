import cv2
import numpy as np
import time

# ===== 트랙바 윈도우 이름 =====
CTRL_WIN = "wrap_ctrl"


def nothing(x):
    pass


def init_trackbars(w, h):
    cv2.namedWindow(CTRL_WIN, cv2.WINDOW_NORMAL)

    # src[0] : left-bottom
    cv2.createTrackbar("x0", CTRL_WIN, 0, w - 1, nothing)
    cv2.createTrackbar("y0", CTRL_WIN, 335, h - 1, nothing)

    # src[1] : right-bottom
    cv2.createTrackbar("x1", CTRL_WIN, w - 1, w - 1, nothing)
    cv2.createTrackbar("y1", CTRL_WIN, 335, h - 1, nothing)

    # src[2] : left-top
    cv2.createTrackbar("x2", CTRL_WIN, 150, w - 1, nothing)
    cv2.createTrackbar("y2", CTRL_WIN, 200, h - 1, nothing)

    # src[3] : right-top
    cv2.createTrackbar("x3", CTRL_WIN, w - 170, w - 1, nothing)
    cv2.createTrackbar("y3", CTRL_WIN, 200, h - 1, nothing)


def get_warp_src(w, h):
    y_bottom = cv2.getTrackbarPos("y_bottom", CTRL_WIN)
    y_top = cv2.getTrackbarPos("y_top", CTRL_WIN)

    x_left_top = cv2.getTrackbarPos("x_left_top", CTRL_WIN)
    x_right_top = cv2.getTrackbarPos("x_right_top", CTRL_WIN)

    # 안전장치: 위/아래 관계가 깨지지 않도록
    y_top = min(y_top, y_bottom - 1) if y_bottom > 1 else 0

    # src = [[0, 335], [w, 335], [150, 200], [w-170, 200]] 형태를 유지
    src = np.float32(
        [
            [0, y_bottom],
            [w, y_bottom],
            [x_left_top, y_top],
            [x_right_top, y_top],
        ]
    )
    return src


def get_src_points():
    src = np.float32(
        [
            [cv2.getTrackbarPos("x0", CTRL_WIN), cv2.getTrackbarPos("y0", CTRL_WIN)],
            [cv2.getTrackbarPos("x1", CTRL_WIN), cv2.getTrackbarPos("y1", CTRL_WIN)],
            [cv2.getTrackbarPos("x2", CTRL_WIN), cv2.getTrackbarPos("y2", CTRL_WIN)],
            [cv2.getTrackbarPos("x3", CTRL_WIN), cv2.getTrackbarPos("y3", CTRL_WIN)],
        ]
    )
    return src


def process_frame(frame):
    if frame is None:
        return

    filtered_image = color_filter(frame)
    warped_img, _ = wrapping(filtered_image)
    roi_image = roi(warped_img)

    gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    cv2.imshow("original", frame)
    # cv2.imshow("filtered", filtered_image)

    # src 시각화(원본 위에 점 찍어서 확인)
    h, w = frame.shape[:2]
    src = get_warp_src(w, h)
    vis = frame.copy()
    for x, y in src.astype(int):
        cv2.circle(vis, (x, y), 8, (0, 0, 255), -1)
    cv2.polylines(vis, [src.astype(int)], True, (0, 255, 0), 2)
    cv2.imshow("src_points", vis)

    cv2.imshow("warped", warped_img)
    # cv2.imshow("thresh", thresh)
    cv2.waitKey(1)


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

    # ✅ 트랙바 값으로 src를 실시간 생성
    src = get_warp_src(w, h)
    dst = np.float32([[0, h], [w, h], [0, 0], [w, 0]])

    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)

    warped = cv2.warpPerspective(image, M, (w, h))
    return warped, Minv


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    if not cap.isOpened():
        print("Camera open failed")
        return

    # 첫 프레임 읽어서 w,h 얻고 트랙바 초기화
    ret, frame = cap.read()
    if not ret:
        print("First frame read failed")
        return

    h, w = frame.shape[:2]
    init_trackbars(w, h)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        process_frame(frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
