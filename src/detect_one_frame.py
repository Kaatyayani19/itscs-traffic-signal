import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

video = cv2.VideoCapture("data/traffic2.mp4")
success, frame = video.read()
video.release()

if not success:
    print("Could not read a frame")
    exit()

results = model(frame, conf=0.5)

for box in results[0].boxes:
    class_id = int(box.cls[0])
    name = model.names[class_id]
    confidence = float(box.conf[0])
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(name, round(confidence, 2), int(x1), int(y1), int(x2), int(y2))