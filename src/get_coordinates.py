import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
video = cv2.VideoCapture("data/traffic2.mp4")
VEHICLE_CLASSES = {2, 3, 5, 7}

# The exact coordinates you captured from get_coordinates.py
lane1_polygon = np.array([[640, 209], [797, 199], [1251, 485], [654, 494]], np.int32)

while video.isOpened():
    success, frame = video.read()
    if not success: break
    
    results = model(frame, conf=0.5, verbose=False)
    
    # Draw the blue lane boundary on the screen so you can see it
    cv2.polylines(frame, [lane1_polygon], isClosed=True, color=(255, 0, 0), thickness=2)
    
    lane1_count = 0 # Reset count at the start of every frame
    
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        if class_id in VEHICLE_CLASSES:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            
            # Find the Centroid (exact center dot of the vehicle)
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            # The Check: Is the center dot inside our blue polygon?
            is_inside = cv2.pointPolygonTest(lane1_polygon, (center_x, center_y), False)
            
            if is_inside >= 0:
                # Inside the lane: Add to count, draw green box and red center dot
                lane1_count += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (center_x, center_y), 4, (0, 0, 255), -1)
            else:
                # Outside the lane: Draw a gray box and ignore it
                cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)
                
    # Display the final count in the top-left corner
    cv2.putText(frame, f"Lane 1 Vehicles: {lane1_count}", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            
    cv2.imshow("Stop 5: Lane Counting", frame)
    if cv2.waitKey(25) & 0xFF == ord('q'): break

video.release()
cv2.destroyAllWindows()