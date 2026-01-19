import serial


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

    # Checksum 검사
    total = rmid + tmid + dev_id + pid + data_len + sum(data) + chk_recv
    if (total & 0xFF) != 0:
        raise ValueError("Checksum Error! (total=0x{:02X})".format(total & 0xFF))

    # 정상 수신
    return {"RMID": rmid, "TMID": tmid, "ID": dev_id, "PID": pid, "DATA": data}


ser = serial.Serial(
    port="COM4",
    baudrate=57600,  # 매뉴얼: 기본 57600bps
    parity="N",
    stopbits=1,
    bytesize=8,
    timeout=1,
)

print("Serial opened:", ser.is_open)

# ===== TX Packet 설정 =====

rmid = 0xB7
tmid = 0xB8
dev_id = 0x01
pid = 0x04
data = bytes([0xC1])

packet = build_packet(rmid, tmid, dev_id, pid, data)
print("TX:", packet.hex())

ser.write(packet)

# ===== RX 패킷 수신 =====

response = ser.read(256)
print("RX:", response.hex())

if len(response) > 0:
    parsed = parse_packet(response)
    print("Parsed:", parsed)

ser.close()
