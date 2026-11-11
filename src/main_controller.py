import cv2
import numpy as np
from ultralytics import YOLO
from signal_fsm import TrafficSignalFSM

# 1. Setup Models, Feed, and State Machine
model = YOLO("yolov8n.pt")
video = cv2.VideoCapture("data/traffic2.mp4")
VEHICLE_CLASSES = {2, 3, 5, 7}

# Lane polygon calibrated in Stop 5
lane1_polygon = np.array([[640, 209], [797, 199], [1251, 485], [654, 494]], np.int32)

signal = TrafficSignalFSM(yellow_time=3, red_time=10)

def draw_signal_light(frame, state, remaining_seconds):
    """Draws a vertical 3-aspect traffic light fixture onto the video frame."""
    # Housing dimensions (x=50, y=100, w=70, h=190)
    top_left = (50, 100)
    bottom_right = (120, 290)
    
    # Outer housing
    cv2.rectangle(frame, top_left, bottom_right, (30, 30, 30), -1)
    cv2.rectangle(frame, top_left, bottom_right, (150, 150, 150), 2)
    
    # Light definitions: (center_x, center_y, active_color, dim_color)
    red_color = (0, 0, 255) if state == 'RED' else (30, 30, 80)
    yellow_color = (0, 215, 255) if state == 'YELLOW' else (30, 70, 80)
    green_color = (0, 255, 0) if state == 'GREEN' else (30, 80, 30)

    # Red aspect
    cv2.circle(frame, (85, 135), 20, red_color, -1)
    # Yellow aspect
    cv2.circle(frame, (85, 195), 20, yellow_color, -1)
    # Green aspect
    cv2.circle(frame, (85, 255), 20, green_color, -1)

    # Countdown timer badge
    cv2.putText(frame, f"{remaining_seconds:02d}s", (135, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.putText(frame, f"STATE: {state}", (50, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

while video.isOpened():
    success, frame = video.read()
    if not success:
        break

    results = model(frame, conf=0.5, verbose=False)
    cv2.polylines(frame, [lane1_polygon], isClosed=True, color=(255, 120, 0), thickness=2)

    lane1_count = 0
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        if class_id in VEHICLE_CLASSES:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            if cv2.pointPolygonTest(lane1_polygon, (center_x, center_y), False) >= 0:
                lane1_count += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (center_x, center_y), 4, (0, 0, 255), -1)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), 1)

    # Update State Machine
    signal.update(lane1_count)
    current_state = signal.get_state()
    remaining = signal.get_remaining_time()

    # Draw visual overlays
    draw_signal_light(frame, current_state, remaining)
    cv2.putText(frame, f"Queued Vehicles: {lane1_count}", (50, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("ITSCS - Stop 7: Signal State Machine", frame)
    if cv2.waitKey(20) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()