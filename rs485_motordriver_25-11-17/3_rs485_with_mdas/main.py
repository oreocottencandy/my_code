# main.py
import time
from mdrobot_lib import MDRobotRS485

# ===== 사용자가 바꾸는 값들 =====
PORT = "COM5"
BAUD = 57600
TIMEOUT = 0.2

TMID = 184
DEV_ID = 1

MID_MOTOR = 183
PID_REQ_PID_DATA = 4
PID_VEL_CMD = 130
PID_POSI_VEL_CMD = 219
PID_MAIN_DATA = 193


if __name__ == "__main__":
    md = MDRobotRS485(
        port=PORT,
        baudrate=BAUD,
        timeout=TIMEOUT,
        tmid=TMID,
        dev_id=DEV_ID,
        mid_motor=MID_MOTOR,
        pid_req_pid_data=PID_REQ_PID_DATA,
        pid_vel_cmd=PID_VEL_CMD,
        pid_posi_vel_cmd=PID_POSI_VEL_CMD,
        pid_main_data=PID_MAIN_DATA,
    )

    try:
        tx = md.request_pid(PID_MAIN_DATA)
        print("TX:", list(tx))

        t0 = time.time()
        while time.time() - t0 < 1.0:
            md.read_and_print()

    finally:
        md.close()
