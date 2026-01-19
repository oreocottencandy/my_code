import os
import cv2
import numpy as np
import pickle

SAVE_DIR = "./cam_calibration/captured_images"

os.makedirs(SAVE_DIR, exist_ok=True)

captured_imgs = []

# 3264x2448
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    raise RuntimeError("카메라(0)를 열 수 없습니다.")

print("[s] 캡처")
print("[ESC]")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Camera", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        captured_imgs.append(frame.copy())

        # 캡처 즉시 파일로 저장
        save_path = os.path.join(SAVE_DIR, f"raw_{len(captured_imgs)-1:02d}.jpg")
        cv2.imwrite(save_path, frame)

        print(f"캡처됨: {len(captured_imgs)}  | 저장: {save_path}")

    # ESC → 캘리브레이션
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()

print("캘리브레이션 완료")
