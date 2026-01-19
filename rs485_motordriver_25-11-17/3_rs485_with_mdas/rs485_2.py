import serial
import struct
import time


# ===== Protocol helpers =====


def calc_checksum(packet_wo_chk: bytes) -> int:
    """
    송신용 체크섬:
      byChkSend = sum(RMID..Data)
      CHK = (~byChkSend) + 1  (8-bit)
    문서 규칙 그대로. :contentReference[oaicite:6]{index=6}
    """
    s = sum(packet_wo_chk) & 0xFF
    chk = ((~s) + 1) & 0xFF
    return chk


def build_packet(rmid: int, tmid: int, dev_id: int, pid: int, data: bytes) -> bytes:
    datalen = len(data)
    header = bytes(
        [rmid & 0xFF, tmid & 0xFF, dev_id & 0xFF, pid & 0xFF, datalen & 0xFF]
    )
    pkt_wo_chk = header + data
    chk = calc_checksum(pkt_wo_chk)
    return pkt_wo_chk + bytes([chk])


def verify_packet(packet: bytes) -> bool:
    """
    수신용 체크:
      RMID..CHK 전부 더해서 0이면 정상. :contentReference[oaicite:7]{index=7}
    """
    return (sum(packet) & 0xFF) == 0


def parse_packet(packet: bytes) -> dict:
    """
    패킷 구조 분해(해석 가능한 만큼만)
    """
    if len(packet) < 6:
        raise ValueError("packet too short")

    rmid, tmid, dev_id, pid, datalen = (
        packet[0],
        packet[1],
        packet[2],
        packet[3],
        packet[4],
    )
    expected_len = 5 + datalen + 1
    if len(packet) != expected_len:
        raise ValueError(f"length mismatch: got={len(packet)} expected={expected_len}")

    data = packet[5 : 5 + datalen]
    chk = packet[-1]
    ok = verify_packet(packet)

    return {
        "rmid": rmid,
        "tmid": tmid,
        "id": dev_id,
        "pid": pid,
        "datalen": datalen,
        "data": data,
        "chk": chk,
        "checksum_ok": ok,
    }


def parse_main_data(data: bytes):
    if len(data) != 17:
        return None

    # little-endian 기준으로 해석 (D0가 low byte) ─ 문서 전반의 D0,D1 표기와 동일 흐름
    rpm = struct.unpack_from("<h", data, 0)[0]  # D0,D1
    current_0p1A = struct.unpack_from("<h", data, 2)[0]  # D2,D3
    ctrl_type = data[4]  # D4
    tar_rpm = struct.unpack_from("<h", data, 5)[0]  # D5,D6
    ctrl_out = struct.unpack_from("<h", data, 7)[0]  # D7,D8
    state = data[9]  # D9
    pos = struct.unpack_from("<i", data, 10)[0]  # D10~D13 (LONG)
    brake_out = data[14]  # D14
    temp_c = data[15]  # D15
    state2 = data[16]  # D16

    ctrl_type_map = {
        0: "TQ_OFF(STOP)",
        1: "Speed control",
        2: "Position control",
        3: "Open-loop control",
        4: "Torque control",
        5: "Dynamic brake",
        6: "Sync (slave)",
        7: "TQ_OFF(free)",
        9: "Sync MOT1/MOT2 (dual)",
    }

    return {
        "rpm": rpm,
        "current_A": current_0p1A * 0.1,
        "ctrl_type": ctrl_type,
        "ctrl_type_name": ctrl_type_map.get(ctrl_type, f"Unknown({ctrl_type})"),
        "target_rpm": tar_rpm,
        "control_output": ctrl_out,
        "state": state,
        "position": pos,
        "brake_out": brake_out,
        "temperature_C": temp_c,
        "state2": state2,
    }


# ===== MDROBOT specific (minimal set) =====
MID_MOTOR = 183  # 0xB7, MID_BLDC_CTR :contentReference[oaicite:8]{index=8}
PID_REQ_PID_DATA = 4
PID_VEL_CMD = 130  # 속도명령 (2 bytes INT) :contentReference[oaicite:9]{index=9}
PID_POSI_VEL_CMD = 219  # 위치제어명령 (6 bytes) :contentReference[oaicite:10]{index=10}
PID_MAIN_DATA = (
    193  # MAIN_DATA (브로드캐스트/요청 가능) :contentReference[oaicite:11]{index=11}
)


class MDRobotRS485:
    def __init__(
        self,
        port: str,
        baudrate: int = 19200,
        timeout: float = 0.2,
        tmid: int = 184,
        dev_id: int = 1,
    ):
        """
        tmid: 사용자/브릿지 쪽 MID (예: 184=MDUI/TD 등) :contentReference[oaicite:12]{index=12}
        dev_id: 모터드라이버 ID
        """
        self.ser = serial.Serial(port=port, baudrate=baudrate, timeout=timeout)
        self.tmid = tmid
        self.dev_id = dev_id

    def close(self):
        self.ser.close()

    def send(self, pid: int, data: bytes = b""):
        pkt = build_packet(MID_MOTOR, self.tmid, self.dev_id, pid, data)
        self.ser.write(pkt)
        return pkt

    def request_pid(self, requested_pid: int):
        # 183, TMID, ID, PID_REQ_PID_DATA(4), 1, Requested PID, CHK :contentReference[oaicite:13]{index=13}
        return self.send(PID_REQ_PID_DATA, bytes([requested_pid & 0xFF]))

    def vel_cmd_rpm(self, rpm: int):
        """
        PID_VEL_CMD: 2바이트 INT(rpm)
        문서에 Low byte 먼저라고 되어 있으니(리틀엔디안) <h 사용. :contentReference[oaicite:14]{index=14}
        """
        data = struct.pack("<h", int(rpm))
        return self.send(PID_VEL_CMD, data)

    def posi_vel_cmd(self, target_pos: int, max_rpm: int):
        """
        PID_POSI_VEL_CMD (6 bytes):
          D0~D3: 기준위치 (4bytes)
          D4~D5: 최대기준속도(rpm) (2bytes) :contentReference[oaicite:15]{index=15}
        """
        data = struct.pack("<iH", int(target_pos), int(max_rpm) & 0xFFFF)
        return self.send(PID_POSI_VEL_CMD, data)

    def read_one_packet(self) -> bytes | None:
        """
        매우 단순한 수신기:
          [RMID][TMID][ID][PID][DataLen] 까지 읽고,
          DataLen + CHK 만큼 추가로 읽는다.
        """
        head = self.ser.read(5)
        if len(head) < 5:
            return None

        datalen = head[4]
        tail = self.ser.read(datalen + 1)
        if len(tail) < datalen + 1:
            return None

        return head + tail

    def read_and_print(self):
        pkt = self.read_one_packet()
        if pkt is None:
            return

        info = parse_packet(pkt)

        # 기본 파싱 출력
        print("RX:", list(pkt))
        print(
            f"  RMID={info['rmid']} TMID={info['tmid']} ID={info['id']} "
            f"PID={info['pid']} DataLen={info['datalen']} CHK=0x{info['chk']:02x} "
            f"OK={info['checksum_ok']}"
        )
        # print("  DATA:", (info))

        # PID별로 '알려진' 건 추가 해석 (현재는 예시만)
        if info["pid"] == PID_VEL_CMD and info["datalen"] == 2:
            rpm = struct.unpack("<h", info["data"])[0]
            print("  (VEL_CMD echo) rpm =", rpm)

        if info["pid"] == PID_POSI_VEL_CMD and info["datalen"] == 6:
            pos, vmax = struct.unpack("<iH", info["data"])
            print("  (POSI_VEL_CMD echo) pos =", pos, "max_rpm =", vmax)

        if info["pid"] == PID_MAIN_DATA and info["datalen"] == 17:
            main = parse_main_data(info["data"])
            print("  MAIN_DATA:", main)


if __name__ == "__main__":
    # ===== 사용자 설정 =====
    PORT = "COM5"  # Windows 예시. Linux면 "/dev/ttyUSB0" 같은 형태
    BAUD = 57600
    TMID = 184  # 네가 쓰는 브릿지/메인 MID
    DEV_ID = 1

    md = MDRobotRS485(PORT, baudrate=BAUD, tmid=TMID, dev_id=DEV_ID)

    try:
        # 1) 네가 원했던 "183 184 1 4 1 193" (CHK는 자동 계산)
        #    => MAIN_DATA 요청
        tx = md.request_pid(PID_MAIN_DATA)
        print("TX:", list(tx))

        # 2) 수신 1패킷 출력
        t0 = time.time()
        while time.time() - t0 < 1.0:
            md.read_and_print()

        # 3) 예: 속도 제어 (rpm)
        # md.vel_cmd_rpm(500)

        # 4) 예: 엔코더(위치) 기반 이동
        # md.posi_vel_cmd(target_pos=1000, max_rpm=2000)

    finally:
        md.close()
