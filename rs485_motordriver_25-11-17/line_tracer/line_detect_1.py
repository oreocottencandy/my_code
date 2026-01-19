import cv2
import numpy as np
import time


def process_frame(frame):
    if frame is None:
        return

    h, w = frame.shape[:2]

    # ---- 파이프라인 ----
    filtered_image = color_filter(frame)
    warped_img, _ = wrapping(filtered_image)
    roi_image = roi(warped_img)

    gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    # ---- 디버그 출력 ----
    cv2.imshow("original", frame)
    cv2.imshow("filtered", filtered_image)
    cv2.imshow("warped", warped_img)
    # cv2.imshow("roi", roi_image)
    cv2.imshow("thresh", thresh)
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

    src = np.float32(
        [[0, 335], [w, 335], [150, 200], [w - 170, 200]]
    )  # 수정하여 버드아이뷰 정확하게 만들기
    dst = np.float32([[0, h], [w, h], [0, 0], [w, 0]])

    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)

    warped = cv2.warpPerspective(image, M, (w, h))
    return warped, Minv


# 선이 제일 많이 검출되는 영역 찾기
# def plothistogram(image):
#     histogram = np.sum(image[image.shape[0] // 2 :, :], axis=0)
#     midpoint = int(histogram.shape[0] / 2)
#     return np.argmax(histogram[:midpoint]), np.argmax(histogram[midpoint:]) + midpoint


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3264)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2448)

    if not cap.isOpened():
        print("Camera open failed")
        return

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
