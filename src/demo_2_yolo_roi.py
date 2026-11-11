import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
video = cv2.VideoCapture("data/traffic2.mp4")
VEHICLE_CLASSES = {2, 3, 5, 7}

# 1. The custom lane boundary array
lane1_polygon = np.array([[640, 209], [797, 199], [1251, 485], [654, 494]], np.int32)

while video.isOpened():
    success, frame = video.read()
    if not success: break
    
    results = model(frame, conf=0.5, verbose=False)
    
    # 2. Draw the virtual boundary on the screen
    cv2.polylines(frame, [lane1_polygon], isClosed=True, color=(255, 0, 0), thickness=2)
    
    lane1_count = 0
    
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        if class_id in VEHICLE_CLASSES:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            
            # 3. Centroid calculation
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            # 4. Ray-casting point polygon test
            is_inside = cv2.pointPolygonTest(lane1_polygon, (center_x, center_y), False)
            
            if is_inside >= 0:
                lane1_count += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (center_x, center_y), 4, (0, 0, 255), -1)
            else:
                # Dim out vehicles not in our specific lane
                cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)
                
    cv2.putText(frame, f"Lane 1 Queue: {lane1_count}", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            
    cv2.imshow("Demo 2: Spatial ROI Counting", frame)
    if cv2.waitKey(25) & 0xFF == ord('q'): break

video.release()
cv2.destroyAllWindows()