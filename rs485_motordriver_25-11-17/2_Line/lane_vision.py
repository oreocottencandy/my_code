# lane_vision.py
import os
import json
import cv2
import numpy as np


class LaneVision:
    def __init__(
        self,
        param_file: str,
        frame_w: int,
        frame_h: int,
        src_default: dict,
        white_lower: tuple,
        white_upper: tuple,
        yellow_lower: tuple,
        yellow_upper: tuple,
        roi_polygon: list | None,
        thresh_value: int = 1,
        thresh_max: int = 255,
    ):
        self.param_file = param_file
        self.w = int(frame_w)
        self.h = int(frame_h)

        self.src_default = dict(src_default)

        self.white_lower = np.array(white_lower, dtype=np.uint8)
        self.white_upper = np.array(white_upper, dtype=np.uint8)
        self.yellow_lower = np.array(yellow_lower, dtype=np.uint8)
        self.yellow_upper = np.array(yellow_upper, dtype=np.uint8)

        self.roi_polygon = roi_polygon  # None이면 전체
        self.thresh_value = int(thresh_value)
        self.thresh_max = int(thresh_max)

        # ✅ PyQt가 이 params를 set/get 하게 됨
        self.params = self.load_params()

    # ---------- params ----------
    def default_params(self):
        p = self.src_default.copy()

        p["x0"] = int(np.clip(p["x0"], 0, self.w - 1))
        p["x1"] = int(np.clip(p["x1"], 0, self.w - 1))
        p["x2"] = int(np.clip(p["x2"], 0, self.w - 1))
        p["x3"] = int(np.clip(p["x3"], 0, self.w - 1))
        p["y0"] = int(np.clip(p["y0"], 0, self.h - 1))
        p["y1"] = int(np.clip(p["y1"], 0, self.h - 1))
        p["y2"] = int(np.clip(p["y2"], 0, self.h - 1))
        p["y3"] = int(np.clip(p["y3"], 0, self.h - 1))
        return p

    def load_params(self):
        params = self.default_params()
        if os.path.exists(self.param_file):
            try:
                with open(self.param_file, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                for k in params.keys():
                    if k in loaded:
                        params[k] = int(loaded[k])
            except Exception as e:
                print("JSON 로드 실패, 기본값 사용:", e)
        return params

    def save_params(self, params: dict | None = None):
        if params is None:
            params = self.params
        try:
            with open(self.param_file, "w", encoding="utf-8") as f:
                json.dump(params, f, indent=2)
            print(f"[SAVE] {self.param_file} 저장 완료:", params)
        except Exception as e:
            print("[SAVE] 저장 실패:", e)

    def get_params(self):
        return dict(self.params)

    def set_params(self, params: dict):
        def cx(v):
            return int(np.clip(int(v), 0, self.w - 1))

        def cy(v):
            return int(np.clip(int(v), 0, self.h - 1))

        self.params = {
            "x0": cx(params["x0"]),
            "y0": cy(params["y0"]),
            "x1": cx(params["x1"]),
            "y1": cy(params["y1"]),
            "x2": cx(params["x2"]),
            "y2": cy(params["y2"]),
            "x3": cx(params["x3"]),
            "y3": cy(params["y3"]),
        }

    def get_src_points(self):
        p = self.params
        return np.float32(
            [
                [p["x0"], p["y0"]],
                [p["x1"], p["y1"]],
                [p["x2"], p["y2"]],
                [p["x3"], p["y3"]],
            ]
        )

    # ---------- debug ----------
    def draw_src_points(self, frame):
        vis = frame.copy()
        src = self.get_src_points().astype(int)
        cv2.polylines(vis, [src], True, (255, 0, 0), 2)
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
        return vis

    # ---------- pipeline ----------
    def color_filter(self, image):
        hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
        white_mask = cv2.inRange(hls, self.white_lower, self.white_upper)
        yellow_mask = cv2.inRange(hls, self.yellow_lower, self.yellow_upper)
        mask = cv2.bitwise_or(white_mask, yellow_mask)
        return cv2.bitwise_and(image, image, mask=mask)

    def warp(self, image):
        src = self.get_src_points()
        dst = np.float32([[0, self.h], [self.w, self.h], [0, 0], [self.w, 0]])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(image, M, (self.w, self.h))
        return warped

    def roi(self, image):
        if self.roi_polygon is None:
            return image
        mask = np.zeros_like(image)
        poly = np.array([self.roi_polygon], dtype=np.int32)
        cv2.fillPoly(mask, poly, (255, 255, 255))
        return cv2.bitwise_and(image, mask)

    def threshold(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(
            gray, self.thresh_value, self.thresh_max, cv2.THRESH_BINARY
        )
        return th

    def process(self, frame):
        filtered = self.color_filter(frame)
        warped = self.warp(filtered)
        roi_img = self.roi(warped)
        thresh = self.threshold(roi_img)

        return {
            "filtered": filtered,
            "warped": warped,
            "roi": roi_img,
            "thresh": thresh,
            "src_vis": self.draw_src_points(frame),
        }
