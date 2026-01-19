import serial
from pydualsense import *


# ============================
# 패킷 전송 함수
# ============================
def send_packet(packet_list):
    packet = bytes(packet_list)
    ser.write(packet)
    print("TX:", packet_list, " | HEX:", packet.hex())


def cross_down(state):
    print(f"cross {state}")
    if state:  # 버튼 눌릴 때만
        ser.write(packet)
        print("TX:", rmid, tmid, dev_id, pid, data)


def circle_down(state):
    print(f"circle {state}")
    if state:  # 버튼 눌릴 때만
        send_packet([183, 184, 1, 130, 2, 0, 0, 12])
        # print("TX:", packet.hex())


def dpad_down(state):
    print(f"dpad {state}")


def joystick(stateX, stateY):
    print(f"lj {stateX} {stateY}")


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
    port="COM4",
    baudrate=57600,
    parity="N",
    stopbits=1,
    bytesize=8,
    timeout=0.1,  # read loop에 맞게 짧게 설정
)
dualsense = pydualsense()
dualsense.init()

print("Serial opened:", ser.is_open)

# ===== TX Packet 설정 =====

rmid = 183
tmid = 184
dev_id = 1
pid = 4
data = bytes([193])

packet = build_packet(rmid, tmid, dev_id, pid, data)
# print("Packet prepared:", packet.hex())

# 이벤트 핸들러 등록
dualsense.cross_pressed += cross_down
dualsense.circle_pressed += circle_down
dualsense.dpad_down += dpad_down
# dualsense.left_joystick_changed += joystick


# =======================================
#   MAIN LOOP : RX 지속 감시
# =======================================

print("Press CROSS to send packet. Press R1 to exit.")

while not dualsense.state.R1:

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
