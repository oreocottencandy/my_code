import serial
from pydualsense import *


# ============================
# 패킷 전송 함수
# ============================


def send_packet(packet_list):
    packet = bytes(packet_list)
    ser.write(packet)
    print("TX:", packet_list)


# ============================
# 조이스틱 함수
# ============================

# def cross_down(state):  # 모터1 100rpm CW
#     print(f"cross {state}")
#     if state:  # 버튼 눌릴 때만
#         send_packet([183, 184, 1, 207, 7, 1, 100, 0, 0, 0, 0, 0, 85])


def circle_down(state):  # 정지 버튼
    print(f"circle {state}")
    if state:  # 버튼 눌릴 때만
        send_packet([183, 184, 1, 207, 7, 1, 0, 0, 1, 0, 0, 0, 184])


def dpad_up(state):  # 전진 1_motor(ccw), 2_motor(cw)
    print(f"dpad {state}")
    if state:  # 버튼 눌릴 때만
        send_packet([183, 184, 1, 207, 7, 1, 212, 254, 1, 44, 1, 0, 185])


def dpad_down(state):  # 후진 1_motor(cw), 2_motor(ccw) 300rpm
    print(f"dpad {state}")
    if state:  # 버튼 눌릴 때만
        send_packet([183, 184, 1, 207, 7, 1, 44, 1, 1, 212, 254, 0, 185])


def dpad_left(state):  # 좌회전 100, 300rpm
    print(f"dpad {state}")
    if state:  # 버튼 눌릴 때만
        send_packet([183, 184, 1, 207, 7, 1, 156, 255, 1, 44, 1, 0, 240])


def dpad_right(state):  # 우회전 300, 100rpm
    print(f"dpad {state}")
    if state:  # 버튼 눌릴 때만
        send_packet([183, 184, 1, 207, 7, 1, 212, 254, 1, 100, 0, 0, 130])


def option_pressed(state):  # 연결 확인용 버튼
    print(f"option_pressed {state}")
    if state:  # 버튼 눌릴 때만
        send_packet([183, 184, 1, 4, 1, 193, 202])


def joystick(stateX, stateY):
    print(f"lj {stateX} {stateY}")


# ============================
# 패킷 계산 함수
# ============================
def calc_checksum(rmid, tmid, dev_id, pid, data):
    data_len = len(data)
    total = rmid + tmid + dev_id + pid + data_len + sum(data)
    chk = ((~total) + 1) & 0xFF
    return chk


def build_packet(rmid, tmid, dev_id, pid, data: bytes):
    data_len = len(data)
    chk = calc_checksum(rmid, tmid, dev_id, pid, data)
    packet = bytes([rmid, tmid, dev_id, pid, data_len]) + data + bytes([chk])
    return packet


def parse_packet(packet: bytes):
    rmid = packet[0]
    tmid = packet[1]
    dev_id = packet[2]
    pid = packet[3]
    data_len = packet[4]
    data = packet[5 : 5 + data_len]
    chk_recv = packet[5 + data_len]

    total = rmid + tmid + dev_id + pid + data_len + sum(data) + chk_recv
    if (total & 0xFF) != 0:
        raise ValueError("Checksum Error! (total=0x{:02X})".format(total & 0xFF))

    return {"RMID": rmid, "TMID": tmid, "ID": dev_id, "PID": pid, "DATA": data}


def format_rx_packet_simple(rx_bytes):
    return " ".join(str(b) for b in rx_bytes)


# --------------------------------------------
# Serial 통신
# --------------------------------------------

ser = serial.Serial(
    port="COM5",
    baudrate=57600,
    parity="N",
    stopbits=1,
    bytesize=8,
    timeout=0.1,  # read loop에 맞게 짧게 설정
)
# ============================
# 듀얼센스 인식
# ============================
dualsense = pydualsense()
dualsense.init()

print("Serial opened:", ser.is_open)

# 이벤트 핸들러 등록
# dualsense.cross_pressed += cross_down
dualsense.circle_pressed += circle_down
dualsense.dpad_down += dpad_down
dualsense.dpad_up += dpad_up
dualsense.dpad_left += dpad_left
dualsense.dpad_right += dpad_right
dualsense.option_pressed += option_pressed
# dualsense.left_joystick_changed += joystick


# =======================================
#   MAIN LOOP : RX 지속 감시
# =======================================

print("Press CROSS to send packet. Press PS_button to exit.")

while not dualsense.state.ps:

    # ★ RX 데이터 있으면 즉시 읽어서 출력
    if ser.in_waiting > 0:
        response = ser.read(256)
        # print("RX:", response.hex())

        try:
            parsed = parse_packet(response)
            print("Parsed:", parsed)

            formatted = format_rx_packet_simple(response)
            print("Formatted:", formatted)
        except Exception as e:
            print("Parse Error:", e)

# 종료
dualsense.close()
ser.close()
print("Closed.")
