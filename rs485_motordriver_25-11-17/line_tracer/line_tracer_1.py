import cv2
import numpy as np
import math


def canny_edge_detection(img):
    mat_blur_img = cv2.GaussianBlur(img, (3, 3), 0)
    mat_canny_img = cv2.Canny(mat_blur_img, 70, 170)
    return mat_canny_img


def main():
    cap = cv2.VideoCapture(0)
    img_width, img_height = 640, 480

    cv2.namedWindow("Display window", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Display window", img_width, img_height)

    # ROI 설정: 각 영역의 높이 및 시작 위치 설정
    roi_height_bottom = img_height // 3  # 하단 ROI 높이
    roi_height_middle = img_height // 4  # 중간 ROI 높이
    roi_gap = 20  # 하단 ROI와 중간 ROI 사이의 간격

    roi_start_bottom = img_height - roi_height_bottom  # 하단 ROI 시작 위치
    roi_start_middle = roi_start_bottom - roi_height_middle  # 중간 ROI 시작 위치

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Unable to capture video")
            break

        # 하단 ROI 추출
        roi_bottom = frame[roi_start_bottom:, :]  # 하단 ROI
        # 중간 ROI 추출
        roi_middle = frame[roi_start_middle : roi_start_bottom - roi_gap, :]  # 중간 ROI

        # 색상 공간 변환
        hsv_bottom = cv2.cvtColor(roi_bottom, cv2.COLOR_BGR2HSV)
        hsv_middle = cv2.cvtColor(roi_middle, cv2.COLOR_BGR2HSV)

        # 노란색에서 주황색 범위 설정
        lower_yellow_orange = np.array([20, 100, 100])  # 노란색~주황색의 하한
        upper_yellow_orange = np.array([40, 255, 255])  # 노란색~주황색의 상한

        # 하단 ROI 마스크 생성
        mask_bottom = cv2.inRange(hsv_bottom, lower_yellow_orange, upper_yellow_orange)
        # 중간 ROI 마스크 생성
        mask_middle = cv2.inRange(hsv_middle, lower_yellow_orange, upper_yellow_orange)

        # 마스크에 Canny 엣지 감지 적용
        canny_image_bottom = canny_edge_detection(mask_bottom)
        canny_image_middle = canny_edge_detection(mask_middle)

        # 허프 변환을 사용하여 직선 찾기
        lines_bottom = cv2.HoughLinesP(
            canny_image_bottom,
            1,
            np.pi / 180,
            threshold=15,
            minLineLength=5,
            maxLineGap=3,
        )
        lines_middle = cv2.HoughLinesP(
            canny_image_middle,
            1,
            np.pi / 180,
            threshold=10,
            minLineLength=5,
            maxLineGap=2,
        )

        # 중간 ROI에서 검출된 선을 그리기
        if lines_middle is not None:
            for line in lines_middle:
                x1, y1, x2, y2 = line[0]
                cv2.line(
                    frame,
                    (x1, roi_start_middle + y1),
                    (x2, roi_start_middle + y2),
                    (255, 0, 0),
                    2,
                )  # 파란색 선

        # 하단 ROI 영역을 원본 프레임에 그리기
        cv2.rectangle(
            frame, (0, roi_start_bottom), (img_width, img_height), (0, 255, 0), 2
        )  # 초록색 사각형 - 하단 ROI
        cv2.rectangle(
            frame,
            (0, roi_start_middle),
            (img_width, roi_start_bottom - roi_gap),
            (255, 0, 0),
            2,
        )  # 파란색 사각형 - 중간 ROI

        cv2.imshow("Canny Edge Detection - Bottom", canny_image_bottom)
        cv2.imshow("Canny Edge Detection - Middle", canny_image_middle)
        cv2.imshow("Display window", frame)  # 전체 프레임 표시
        if cv2.waitKey(10) > 0:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
