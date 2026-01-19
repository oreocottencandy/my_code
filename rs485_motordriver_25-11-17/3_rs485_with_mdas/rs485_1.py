import serial
import time

# =========================
# 기본 설정 (PDF 기준)
# =========================
RMID_MOTOR = 183  # MID_BLDC_CTR
TMID_PC = 184  # MID_BRIDGE_CTR or PC
BAUDRATE = 57600
TIMEOUT = 0.3


# =========================
# Checksum / Packet
# =========================
def calc_checksum(data: bytes) -> int:
    """
    모든 바이트 + CHK == 0
    """
    total = sum(data) & 0xFF
    return ((~total) + 1) & 0xFF


def build_packet(rmid, tmid, dev_id, pid, payload: bytes) -> bytes:
    data_len = len(payload)
    base = bytes([rmid, tmid, dev_id, pid, data_len]) + payload
    chk = calc_checksum(base)
    return base + bytes([chk])


def verify_packet(packet: bytes) -> bool:
    return (sum(packet) & 0xFF) == 0


# =========================
# RS485 송수신
# =========================
class RS485:
    def __init__(self, port):
        self.ser = serial.Serial(port=port, baudrate=BAUDRATE, timeout=TIMEOUT)

    def send(self, packet: bytes):
        self.ser.write(packet)
        self.ser.flush()

    def recv(self) -> bytes | None:
        header = self.ser.read(5)  # RMID~DataLen
        if len(header) < 5:
            return None

        data_len = header[4]
        data = self.ser.read(data_len)
        chk = self.ser.read(1)

        if len(data) != data_len or len(chk) != 1:
            return None

        packet = header + data + chk
        if not verify_packet(packet):
            print("❌ Checksum error")
            return None

        return packet


# =========================
# PID 명령 (PDF 기준)
# =========================
PID_REQ_PID_DATA = 4  # 데이터 요청
PID_MAIN_DATA = 193  # 상태 데이터


def req_pid_data(dev_id, target_pid) -> bytes:
    """
    183, TMID, ID, 4, 1, PID, CHK
    """
    return build_packet(
        rmid=RMID_MOTOR,
        tmid=TMID_PC,
        dev_id=dev_id,
        pid=PID_REQ_PID_DATA,
        payload=bytes([target_pid]),
    )


# =========================
# 패킷 해석
# =========================
def parse_packet(packet: bytes):
    rmid = packet[0]
    tmid = packet[1]
    dev_id = packet[2]
    pid = packet[3]
    data_len = packet[4]
    data = packet[5 : 5 + data_len]

    return {"rmid": rmid, "tmid": tmid, "id": dev_id, "pid": pid, "data": data}


def parse_main_data(data: bytes):
    """
    PID 193 (MAIN_DATA), DataLen = 17
    """
    if len(data) != 17:
        return None

    status = data[4]

    return {
        "status_raw": status,
        "enable": bool(status & 0x01),
        "servo_on": bool(status & 0x02),
        "ready": bool(status & 0x04),
    }


# =========================
# 테스트 실행
# =========================
if __name__ == "__main__":
    rs485 = RS485(port="COM5")  # Linux: /dev/ttyUSB0
    dev_id = 1

    # MAIN_DATA(193) 요청
    pkt = req_pid_data(dev_id, PID_MAIN_DATA)
    print("TX:", pkt.hex(" "))

    rs485.send(pkt)
    time.sleep(0.05)

    resp = rs485.recv()
    if resp:
        print("RX:", resp.hex(" "))
        parsed = parse_packet(resp)
        print("Parsed:", parsed)

        if parsed["pid"] == PID_MAIN_DATA:
            main = parse_main_data(parsed["data"])
            print("MAIN_DATA:", main)
    else:
        print("응답 없음")
