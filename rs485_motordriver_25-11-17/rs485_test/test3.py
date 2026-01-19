import serial

ser = serial.Serial(
    port="COM4", baudrate=57600, parity="N", stopbits=1, bytesize=8, timeout=1
)

packet = bytes([183, 184, 1, 4, 1, 193, 202])  # 7바이트 그대로 전송

ser.write(packet)
print("Sent:", packet.hex())

response = ser.read(256)
print("Response:", response.hex())

ser.close()
