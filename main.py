import cv2
import time
from ultralytics import YOLO
import pygame

# เริ่มใช้งาน pygame mixer
pygame.mixer.init()

# โหลดไฟล์เสียง .m4a และแปลงเป็น .wav ก่อน
alert_sound = pygame.mixer.Sound("alert.wav")  # หากคุณยังมีไฟล์ .m4a ให้แปลงเป็น .wav

# ฟังก์ชันสำหรับเล่นเสียง
def play_alert():
    alert_sound.play(-1)  # เล่นเสียงวนลูป (จนกว่าจะหยุด)

# โหลดโมเดล YOLO
model = YOLO("yolov8m.pt")

# เปิดไฟล์วิดีโอ
cap = cv2.VideoCapture(0)

# ตั้งค่า FPS ที่ต้องการ
desired_fps = 60
frame_time = 1 / desired_fps

last_detected_people = 0  # แก้ไขจาก -1 เพื่อให้ตรวจสอบการเจอครั้งแรก

alert_played = False  # ตัวแปรตรวจสอบว่าเสียงเคยเล่นแล้วหรือยัง

while cap.isOpened():
    start_time = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    # ตรวจจับวัตถุในเฟรม
    results = model(frame, conf=0.7, iou=0.3)

    num_people = 0

    for result in results:
        boxes = result.boxes.xyxy
        cls_indices = result.boxes.cls

        for i, box in enumerate(boxes):
            label = model.names[int(cls_indices[i].item())]
            if label == 'person':
                num_people += 1
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, 'person', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, f'People detected: {num_people}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if num_people > 0 and not alert_played:  # ถ้ามีคนและยังไม่เคยเล่นเสียง
        play_alert()  # เล่นเสียงแจ้งเตือน
        alert_played = True  # ตั้งค่าว่าเสียงเคยเล่นแล้ว

    if num_people == 0:
        alert_played = False  # ถ้าไม่พบคนอีก ให้รีเซ็ตเสียงให้เล่นใหม่ได้

    # แสดงเฟรม
    cv2.imshow("Detection", frame)

    # ลดเวลารอ เพื่อเร่งการแสดงผล
    elapsed_time = time.time() - start_time
    delay = max(0, frame_time - elapsed_time)
    if delay > 0:
        time.sleep(delay)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        # เมื่อกดปุ่ม q ให้หยุดการเล่นเสียง
        alert_sound.stop()  # หยุดเสียง
        break

# หยุดเสียงและปิดโปรแกรม
alert_sound.stop()  # หยุดเสียง
cap.release()
cv2.destroyAllWindows()
