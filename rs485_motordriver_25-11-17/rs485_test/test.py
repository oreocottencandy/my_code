import serial  # pyserial 라이브러리 임포트

# 시리얼 포트 설정
ser = serial.Serial(
    port="COM4",  # Windows: COM3, Linux/Mac: '/dev/ttyUSB0'
    baudrate=57600,  # Baud Rate 설정 (통신 속도)
    timeout=1,  # Timeout 설정 (1초 동안 데이터 없으면 종료)
)

print("시리얼 포트가 열렸습니다:", ser.is_open)  # 포트가 정상적으로 열렸는지 확인

# 포트 닫기
ser.close()
print("시리얼 포트가 닫혔습니다:", not ser.is_open)

## python -m serial.tools.list_ports (port 확인용 명령어)
