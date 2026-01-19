import cv2
import numpy as np
import math
import time

# 픽셀당 실제 길이 비율 설정
ym_per_pix = 0.56 / 480  # 세로 픽셀당 미터 56cm
xm_per_pix = 0.37 / 640  # 가로 픽셀당 미터 37cm

# AGV의 축거 (24cm = 0.24m)
L_AGV = 0.24  # AGV의 축거 (m)


def color_filter(image):
    # HLS 색공간으로 변환
    hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)

    # 흰색 및 노란색 범위 설정
    lower = np.array([0, 230, 0])
    upper = np.array([255, 255, 255])
    yellow_lower = np.array([15, 30, 100])
    yellow_upper = np.array([35, 204, 255])

    # 흰색 및 노란색 마스크 생성
    yellow_mask = cv2.inRange(hls, yellow_lower, yellow_upper)
    white_mask = cv2.inRange(hls, lower, upper)
    mask = cv2.bitwise_or(yellow_mask, white_mask)
    masked = cv2.bitwise_and(image, image, mask=mask)

    return masked


def roi(image):
    # 관심 영역 설정
    x, y = image.shape[1], image.shape[0]
    _shape = np.array(
        [[(0, y), (x, y), (x, y // 2 - 40), (0, y // 2 - 40)]], dtype=np.int32
    )
    # 마스크 초기화
    mask = np.zeros_like(image)
    ignore_mask_color = (255,) * image.shape[2] if len(image.shape) > 2 else 255
    cv2.fillPoly(mask, np.int32([_shape]), ignore_mask_color)
    masked_image = cv2.bitwise_and(image, mask)

    return masked_image


def wrapping(image):
    # 조감도 변환
    h, w = image.shape[:2]
    source = np.float32(
        [[20, h], [w - 20, h], [w // 2 - 280, h // 2 - 40], [w // 2 + 280, h // 2 - 40]]
    )
    destination = np.float32([[0, h], [w, h], [0, 0], [w, 0]])

    # 변환 매트릭스 계산
    transform_matrix = cv2.getPerspectiveTransform(source, destination)
    minv = cv2.getPerspectiveTransform(destination, source)
    _image = cv2.warpPerspective(image, transform_matrix, (w, h))

    return _image, minv


def plothistogram(image):
    # 히스토그램 생성
    histogram = np.sum(image[image.shape[0] // 2 :, :], axis=0)
    midpoint = int(histogram.shape[0] / 2)
    leftbase = np.argmax(histogram[:midpoint])
    rightbase = np.argmax(histogram[midpoint:]) + midpoint

    return leftbase, rightbase


def slide_window_search(binary_warped, left_current, right_current):
    # 슬라이딩 윈도우 기반 탐색
    out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255
    nwindows = 7
    window_height = int(binary_warped.shape[0] / nwindows)
    nonzero = binary_warped.nonzero()
    nonzero_y, nonzero_x = np.array(nonzero[0]), np.array(nonzero[1])
    margin, minpix = 60, 60
    left_lane, right_lane = [], []

    for w in range(nwindows):
        win_y_low = binary_warped.shape[0] - (w + 1) * window_height
        win_y_high = binary_warped.shape[0] - w * window_height
        win_xleft_low, win_xleft_high = left_current - margin, left_current + margin
        win_xright_low, win_xright_high = right_current - margin, right_current + margin

        # 윈도우 안에 있는 픽셀 찾기
        good_left = (
            (nonzero_y >= win_y_low)
            & (nonzero_y < win_y_high)
            & (nonzero_x >= win_xleft_low)
            & (nonzero_x < win_xleft_high)
        ).nonzero()[0]
        good_right = (
            (nonzero_y >= win_y_low)
            & (nonzero_y < win_y_high)
            & (nonzero_x >= win_xright_low)
            & (nonzero_x < win_xright_high)
        ).nonzero()[0]
        left_lane.append(good_left)
        right_lane.append(good_right)

        # 새로운 왼쪽 및 오른쪽 윈도우의 중심값
        if len(good_left) > minpix:
            left_current = int(np.mean(nonzero_x[good_left]))
        if len(good_right) > minpix:
            right_current = int(np.mean(nonzero_x[good_right]))

        # 윈도우 그리기
        cv2.rectangle(
            out_img,
            (win_xleft_low, win_y_low),
            (win_xleft_high, win_y_high),
            (0, 255, 0),
            2,
        )
        cv2.rectangle(
            out_img,
            (win_xright_low, win_y_low),
            (win_xright_high, win_y_high),
            (0, 255, 0),
            2,
        )

    # 픽셀들을 연결
    left_lane, right_lane = np.concatenate(left_lane), np.concatenate(right_lane)
    leftx, lefty = nonzero_x[left_lane], nonzero_y[left_lane]
    rightx, righty = nonzero_x[right_lane], nonzero_y[right_lane]

    # 빈 배열 확인 및 처리
    if len(leftx) == 0 or len(lefty) == 0 or len(rightx) == 0 or len(righty) == 0:
        print("Warning: No lane pixels detected.")
        return {
            "left_fitx": np.array([]),
            "right_fitx": np.array([]),
            "ploty": np.array([]),
        }, out_img

    # 차선에 다항식 피팅
    left_fit = np.polyfit(lefty, leftx, 2)
    right_fit = np.polyfit(righty, rightx, 2)
    ploty = np.linspace(0, binary_warped.shape[0] - 1, binary_warped.shape[0])
    left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
    right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]

    # 차선 픽셀 표시
    out_img[nonzero_y[left_lane], nonzero_x[left_lane]] = [255, 0, 0]
    out_img[nonzero_y[right_lane], nonzero_x[right_lane]] = [0, 0, 255]

    return {
        "left_fitx": np.trunc(left_fitx),
        "right_fitx": np.trunc(right_fitx),
        "ploty": ploty,
    }, out_img


def calculate_curvature(left_fitx, right_fitx, ploty):
    # 빈 배열 확인
    if len(left_fitx) == 0 or len(right_fitx) == 0:
        print("Warning: No lane line detected. Skipping curvature calculation.")
        return None, None

    # 차선 곡률 반경 계산
    L_ARC_M_Y = len(ploty) // 2  # 차선 중간 Y 좌표
    R_ARC_M_Y = len(ploty) // 2  # 차선 중간 Y 좌표

    # 왼쪽 차선 곡률 반경 계산
    L_H = math.sqrt(
        (
            left_fitx[L_ARC_M_Y] * xm_per_pix
            - (left_fitx[0] * xm_per_pix + left_fitx[-1] * xm_per_pix) / 2
        )
        ** 2
        + (L_ARC_M_Y * ym_per_pix - 360 * ym_per_pix) ** 2
    )
    L_W = math.sqrt(
        (left_fitx[0] * xm_per_pix - left_fitx[-1] * xm_per_pix) ** 2
        + (720 * ym_per_pix) ** 2
    )
    L_RAD = (L_H / 2) + (L_W**2 / (8 * L_H))

    # 오른쪽 차선 곡률 반경 계산
    R_H = math.sqrt(
        (
            right_fitx[R_ARC_M_Y] * xm_per_pix
            - (right_fitx[0] * xm_per_pix + right_fitx[-1] * xm_per_pix) / 2
        )
        ** 2
        + (R_ARC_M_Y * ym_per_pix - 360 * ym_per_pix) ** 2
    )
    R_W = math.sqrt(
        (right_fitx[0] * xm_per_pix - right_fitx[-1] * xm_per_pix) ** 2
        + (720 * ym_per_pix) ** 2
    )
    R_RAD = (R_H / 2) + (R_W**2 / (8 * R_H))

    return L_RAD, R_RAD


def calculate_center_curvature(L_RAD, R_RAD):
    """
    L_RAD: 왼쪽 차선 곡률 반경 (m)
    R_RAD: 오른쪽 차선 곡률 반경 (m)

    차선 중심의 곡률 반경을 반환합니다.
    """
    return (L_RAD + R_RAD) / 2


def calculate_steering_angle(L_AGV, R_CURV):
    """
    L_AGV: AGV의 축거 (m)
    R_CURV: 곡률반경 (m)
    """
    theta = math.atan(L_AGV / R_CURV)  # 라디안 단위의 각도 계산
    return math.degrees(theta)  # 도(degree) 단위로 변환하여 반환


def calculate_lane_angle(left_fitx, right_fitx, ploty):
    # 차선 중심 계산
    mean_x = (left_fitx + right_fitx) / 2

    # 상단과 하단 좌표 선택
    top_y = ploty[0]
    bottom_y = ploty[-1]
    top_x = mean_x[0]
    bottom_x = mean_x[-1]

    # 길의 각도 계산 (라디안 단위)
    angle_rad = math.atan2(bottom_y - top_y, bottom_x - top_x)
    angle_deg = math.degrees(angle_rad)

    return angle_deg


def detect_lane_direction(left_fitx, right_fitx):
    # 차선 중심을 기준으로 방향을 판단
    start_x = (left_fitx[0] + right_fitx[0]) / 2  # 시작 x 좌표
    end_x = (left_fitx[-1] + right_fitx[-1]) / 2  # 끝 x 좌표

    # 방향 결정
    if end_x > start_x:
        return "Left"
    elif end_x < start_x:
        return "Right"
    else:
        return "Straight"


def draw_lane_lines_with_offset(original_image, warped_image, Minv, draw_info):
    # 차선 표시
    left_fitx, right_fitx, ploty = (
        draw_info["left_fitx"],
        draw_info["right_fitx"],
        draw_info["ploty"],
    )
    warp_zero = np.zeros_like(warped_image).astype(np.uint8)
    color_warp = np.dstack((warp_zero, warp_zero, warp_zero))

    pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
    pts_right = np.array(
        [np.flipud(np.transpose(np.vstack([right_fitx, ploty])))]
    ).astype(np.int32)
    pts = np.hstack((pts_left, pts_right))

    mean_x = np.mean((left_fitx, right_fitx), axis=0)
    pts_mean = np.array(
        [np.flipud(np.transpose(np.vstack([mean_x, ploty])))], dtype=np.int32
    )

    # 차선과 중심선 표시
    cv2.fillPoly(color_warp, np.int_([pts]), (216, 168, 74))  # 차선 영역
    cv2.fillPoly(color_warp, np.int_([pts_mean]), (216, 168, 74))  # 차선 중심선

    # 중앙 오프셋 영역 표시
    image_center_x = original_image.shape[1] // 2
    lane_center_x = int(mean_x[len(mean_x) // 2])
    offset = (image_center_x - lane_center_x) * xm_per_pix  # 실제 오프셋 계산

    # 오프셋 영역 표시를 위해 중앙선을 기준으로 왼쪽 또는 오른쪽으로 offset을 나타냄
    offset_pts = np.array(
        [
            [
                (image_center_x, ploty[0]),
                (lane_center_x, ploty[0]),
                (lane_center_x, ploty[-1]),
                (image_center_x, ploty[-1]),
            ]
        ],
        dtype=np.int32,
    )

    # 오프셋 영역 색상: 왼쪽 치우침은 파란색, 오른쪽 치우침은 초록색으로 시각화
    offset_color = (255, 0, 0) if offset > 0 else (0, 255, 0)
    cv2.fillPoly(color_warp, offset_pts, offset_color)

    # 변환 후 원본 이미지와 합성
    newwarp = cv2.warpPerspective(
        color_warp, Minv, (original_image.shape[1], original_image.shape[0])
    )
    result = cv2.addWeighted(original_image, 1, newwarp, 0.4, 0)

    # 오프셋 정보 표시
    cv2.putText(
        result,
        f"Offset: {offset:.2f} m",
        (50, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )

    return result


# 실시간 비디오 캡처 (웹캠 사용)
cap = cv2.VideoCapture(0)
# cap = cv2.VideoCapture("C:/Users/seha9/OneDrive/Documents/project1_agv/src/avi/video_output.avi")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while cap.isOpened():
    ret, frame = cap.read()  # 비디오에서 프레임 읽기
    if not ret:
        break

    # 단일 프레임 처리
    w_f_img = color_filter(frame)
    w_f_r_img = roi(w_f_img)
    wrapped_img, minverse = wrapping(w_f_r_img)
    _gray = cv2.cvtColor(wrapped_img, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(_gray, 1, 255, cv2.THRESH_BINARY)

    leftbase, rightbase = plothistogram(thresh)
    draw_info, out_img = slide_window_search(thresh, leftbase, rightbase)

    # 곡률 계산
    L_RAD, R_RAD = calculate_curvature(
        draw_info["left_fitx"], draw_info["right_fitx"], draw_info["ploty"]
    )
    if L_RAD is None or R_RAD is None:
        print("Skipping frame due to lack of lane detection.")
        continue
    print(f"Left lane curvature radius: {L_RAD:.2f} m")
    print(f"Right lane curvature radius: {R_RAD:.2f} m")

    # 중심 곡률 반경 계산
    center_radius = calculate_center_curvature(L_RAD, R_RAD)
    print(f"Center curvature radius: {center_radius:.2f} m")

    # 중심 곡률 반경을 이용해 AGV의 조향각 계산
    # steering_angle = calculate_steering_angle(L_AGV, center_radius)
    # print(f"필요한 조향 각도: {steering_angle:.2f} 도")

    # 차선 각도 계산
    lane_angle = calculate_lane_angle(
        draw_info["left_fitx"], draw_info["right_fitx"], draw_info["ploty"]
    )
    print(f"길의 각도: {lane_angle:.2f} 도")

    # Sliding Window Search 결과로 얻은 left_fitx와 right_fitx 사용
    lane_direction = detect_lane_direction(
        draw_info["left_fitx"], draw_info["right_fitx"]
    )
    print(f"차선 방향: {lane_direction}")

    # 차선 그리기
    result = draw_lane_lines_with_offset(frame, thresh, minverse, draw_info)
    out_img_unwarp = cv2.warpPerspective(
        out_img, minverse, (frame.shape[1], frame.shape[0])
    )

    # 실시간 영상 출력
    cv2.imshow("wrap", wrapped_img)
    cv2.imshow("roi", w_f_img)
    cv2.imshow("Original Perspective (Unwarped) Sliding Window Search", out_img_unwarp)
    cv2.imshow("Result", result)

    if cv2.waitKey(1) & 0xFF == ord("q"):  # 'q'를 누르면 종료
        break

# 종료 처리
cap.release()
cv2.destroyAllWindows()
