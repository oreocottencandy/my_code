# qt_warp_ui.py

from PyQt6.QtWidgets import (
    QWidget,
    QLabel,
    QPushButton,
    QSpinBox,
    QGridLayout,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
)


class WarpControlUI(QWidget):
    """
    좌표 전용 컨트롤러 UI
    - LaneVision 객체를 받아서
    - params를 set/get만 한다
    """

    def __init__(self, vision, frame_w, frame_h):
        super().__init__()
        self.vision = vision
        self.setWindowTitle("Warp Src Grid Control")
        # ✅ 추가: start/stop 콜백 (main에서 주입)
        self.on_start = None
        self.on_stop = None
        self.sb = {}
        params = self.vision.get_params()

        for k in ["x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3"]:
            sb = QSpinBox()
            sb.setRange(0, (frame_w - 1) if k.startswith("x") else (frame_h - 1))
            sb.setValue(int(params[k]))
            self.sb[k] = sb

        self.build_ui()

    def build_ui(self):
        grid = QGridLayout()

        # Row 0/1 -> P0, P1
        grid.addWidget(QLabel("P0_X"), 0, 0)
        grid.addWidget(self.sb["x0"], 0, 1)
        grid.addWidget(QLabel("P1_X"), 0, 2)
        grid.addWidget(self.sb["x1"], 0, 3)

        grid.addWidget(QLabel("P0_Y"), 1, 0)
        grid.addWidget(self.sb["y0"], 1, 1)
        grid.addWidget(QLabel("P1_Y"), 1, 2)
        grid.addWidget(self.sb["y1"], 1, 3)

        # Row 2/3 -> P2, P3
        grid.addWidget(QLabel("P2_X"), 2, 0)
        grid.addWidget(self.sb["x2"], 2, 1)
        grid.addWidget(QLabel("P3_X"), 2, 2)
        grid.addWidget(self.sb["x3"], 2, 3)

        grid.addWidget(QLabel("P2_Y"), 3, 0)
        grid.addWidget(self.sb["y2"], 3, 1)
        grid.addWidget(QLabel("P3_Y"), 3, 2)
        grid.addWidget(self.sb["y3"], 3, 3)

        btn_apply = QPushButton("Apply")
        btn_save = QPushButton("Save JSON")
        btn_reload = QPushButton("Reload JSON")

        # ✅ 추가
        btn_start = QPushButton("Start Trace")
        btn_stop = QPushButton("Stop Trace")

        btn_apply.clicked.connect(self.apply)
        btn_save.clicked.connect(self.save)
        btn_reload.clicked.connect(self.reload)

        # ✅ 추가: 콜백 호출
        btn_start.clicked.connect(self.start_trace)
        btn_stop.clicked.connect(self.stop_trace)

        btns = QHBoxLayout()
        btns.addWidget(btn_apply)
        btns.addWidget(btn_save)
        btns.addWidget(btn_reload)

        # ✅ 추가 버튼 배치(같은 줄에 붙이기)
        btns.addWidget(btn_start)
        btns.addWidget(btn_stop)

        box = QGroupBox("Warp Src Points (Grid)")
        v = QVBoxLayout()
        v.addLayout(grid)
        v.addLayout(btns)
        box.setLayout(v)

        root = QVBoxLayout()
        root.addWidget(box)
        self.setLayout(root)

    def start_trace(self):
        if callable(self.on_start):
            self.on_start()

    def stop_trace(self):
        if callable(self.on_stop):
            self.on_stop()

    def ui_params(self):
        return {k: int(self.sb[k].value()) for k in self.sb}

    # ---------- 버튼 동작 ----------
    def apply(self):
        self.vision.set_params(self.ui_params())

    def save(self):
        self.apply()
        self.vision.save_params()

    def reload(self):
        p = self.vision.load_params()
        self.vision.set_params(p)
        for k in self.sb:
            self.sb[k].setValue(int(p[k]))
