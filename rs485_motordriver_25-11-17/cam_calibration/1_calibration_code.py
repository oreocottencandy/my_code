import os
import cv2
import numpy as np
import glob
import pickle

CHESSBOARD_SIZE = (6, 8)
SQUARE_SIZE = 15.0
IMAGE_PATH = ".\cam_calibration\captured_images\*.jpg"
CALIB_RESULT_FILE = "./cam_calibration/camera_calib.pkl"

# 보정된 이미지 저장 폴더
UNDISTORT_DIR = "./cam_calibration/cali_img"

os.makedirs(UNDISTORT_DIR, exist_ok=True)

objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = (
    np.mgrid[0 : CHESSBOARD_SIZE[0], 0 : CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
    * SQUARE_SIZE
)

objpoints = []  # 3D 포인터 목록
imgpoints = []  # 2D 코너 포인터 목록

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001,
)

images = glob.glob(IMAGE_PATH)

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 체커보드 코너 찾기
    ret, corners = cv2.findChessboardCorners(
        gray,
        CHESSBOARD_SIZE,
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_NORMALIZE_IMAGE
        + cv2.CALIB_CB_FAST_CHECK,
    )

    if ret:
        # 코너 좌표 정밀화
        corners_sub = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria,
        )

        objpoints.append(objp)
        imgpoints.append(corners_sub)

        cv2.drawChessboardCorners(img, CHESSBOARD_SIZE, corners_sub, ret)
        cv2.imshow("corners", img)
        cv2.waitKey(100)

cv2.destroyAllWindows()

# 카메라 캘리브레이션
if len(objpoints) < 5:
    raise RuntimeError("캘리브레이션에 사용할 이미지가 너무 적습니다.")

img_shape = gray.shape[::-1]  # (width, height)

ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    img_shape,
    None,
    None,
)

# 결과 저장
with open(CALIB_RESULT_FILE, "wb") as f:
    pickle.dump(
        {
            "camera_matrix": camera_matrix,
            "dist_coeffs": dist_coeffs,
            "rvecs": rvecs,
            "tvecs": tvecs,
            "image_size": img_shape,
        },
        f,
    )

# 모든 이미지 왜곡 보정해서 다른 폴더에 저장
for fname in images:
    img = cv2.imread(fname)
    h, w = img.shape[:2]

    new_camera_mtx, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (w, h), 1, (w, h)
    )

    undistorted = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_camera_mtx)

    # 파일 이름만 뽑아서, undistorted 폴더에 저장
    base = os.path.basename(fname)
    save_path = os.path.join(UNDISTORT_DIR, base)

    cv2.imwrite(save_path, undistorted)

print("Saved undistorted images to:", UNDISTORT_DIR)
