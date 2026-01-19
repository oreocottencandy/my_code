# mdrobot_lib.py
import serial
import struct


def calc_checksum(packet_wo_chk: bytes) -> int:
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
    return (sum(packet) & 0xFF) == 0


def parse_packet(packet: bytes) -> dict:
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


def parse_main_data(data: bytes) -> dict | None:
    if len(data) != 17:
        return None

    rpm = struct.unpack_from("<h", data, 0)[0]
    current_0p1A = struct.unpack_from("<h", data, 2)[0]
    ctrl_type = data[4]
    tar_rpm = struct.unpack_from("<h", data, 5)[0]
    ctrl_out = struct.unpack_from("<h", data, 7)[0]
    state = data[9]
    pos = struct.unpack_from("<i", data, 10)[0]
    brake_out = data[14]
    temp_c = data[15]
    state2 = data[16]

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


PID_PNT_VEL_CMD = 207


class MDRobotRS485:
    """
    사용자가 바꾸고 싶은 값들은 __init__ 인자로 받도록 설계:
    - mid_motor, tmid, dev_id
    - pid_req_pid_data, pid_vel_cmd, pid_posi_vel_cmd, pid_main_data
    """

    def __init__(
        self,
        port: str,
        baudrate: int,
        timeout: float,
        tmid: int,
        dev_id: int,
        mid_motor: int,
        pid_req_pid_data: int,
        pid_vel_cmd: int,
        pid_posi_vel_cmd: int,
        pid_main_data: int,
    ):
        self.ser = serial.Serial(port=port, baudrate=baudrate, timeout=timeout)

        # 사용자가 메인에서 지정할 수 있게 전부 멤버로 저장
        self.tmid = tmid
        self.dev_id = dev_id
        self.mid_motor = mid_motor

        self.pid_req_pid_data = pid_req_pid_data
        self.pid_vel_cmd = pid_vel_cmd
        self.pid_posi_vel_cmd = pid_posi_vel_cmd
        self.pid_main_data = pid_main_data

    def close(self):
        self.ser.close()

    def send(self, pid: int, data: bytes = b""):
        pkt = build_packet(self.mid_motor, self.tmid, self.dev_id, pid, data)
        self.ser.write(pkt)
        return pkt

    def pnt_vel_cmd(
        self,
        m0_enable: int,
        m0_rpm: int,
        m1_enable: int,
        m1_rpm: int,
        ret_type: int = 0,
    ):
        """
        PID 207 (7 bytes)
        D0 : ID0 enable (0/1)
        D1,D2 : ID0 rpm (int16, little endian)
        D3 : ID1 enable (0/1)
        D4,D5 : ID1 rpm (int16, little endian)
        D6 : return type (0~6)
        """
        data = struct.pack(
            "<BhBhB",
            int(m0_enable),
            int(m0_rpm),
            int(m1_enable),
            int(m1_rpm),
            int(ret_type),
        )
        return self.send(PID_PNT_VEL_CMD, data)

    def request_pid(self, requested_pid: int):
        return self.send(self.pid_req_pid_data, bytes([requested_pid & 0xFF]))

    def vel_cmd_rpm(self, rpm: int):
        data = struct.pack("<h", int(rpm))
        return self.send(self.pid_vel_cmd, data)

    def posi_vel_cmd(self, target_pos: int, max_rpm: int):
        data = struct.pack("<iH", int(target_pos), int(max_rpm) & 0xFFFF)
        return self.send(self.pid_posi_vel_cmd, data)

    def read_one_packet(self) -> bytes | None:
        head = self.ser.read(5)
        if len(head) < 5:
            return None

        datalen = head[4]
        tail = self.ser.read(datalen + 1)
        if len(tail) < datalen + 1:
            return None

        return head + tail

    def read(self) -> dict | None:
        """
        print 하지 않고 파싱 결과(dict) 반환.
        메인에서 원하는 방식으로 출력/로그/GUI 처리 가능.
        """
        pkt = self.read_one_packet()
        if pkt is None:
            return None
        return parse_packet(pkt)

    def read_and_print(self):
        info = self.read()
        if info is None:
            return

        # 기본 출력 (10진수 위주)
        print(
            "RX:",
            list(
                build_packet(
                    info["rmid"], info["tmid"], info["id"], info["pid"], info["data"]
                )[:-1]
            )
            + [info["chk"]],
        )
        print(
            f"  RMID={info['rmid']} TMID={info['tmid']} ID={info['id']} "
            f"PID={info['pid']} DataLen={info['datalen']} CHK=0x{info['chk']:02x} "
            f"OK={info['checksum_ok']}"
        )

        # MAIN_DATA면 추가 파싱 출력
        if info["pid"] == self.pid_main_data and info["datalen"] == 17:
            main = parse_main_data(info["data"])
            print("  MAIN_DATA:", main)
