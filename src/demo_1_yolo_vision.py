import cv2
from ultralytics import YOLO

# 1. Load the neural network from scratch
model = YOLO("yolov8n.pt")
video = cv2.VideoCapture("data/traffic2.mp4")

# 2. Filter out pedestrians, traffic lights, and irrelevant COCO objects
VEHICLE_CLASSES = {2, 3, 5, 7}

while video.isOpened():
    success, frame = video.read()
    if not success: break
    
    # 3. Forward pass through the network
    results = model(frame, conf=0.5, verbose=False)
    
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        if class_id in VEHICLE_CLASSES:
            confidence = float(box.conf[0])
            name = model.names[class_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            
            # 4. Draw bounding boxes
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{name} {confidence:.2f}", (x1, max(20, y1 - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
    cv2.imshow("Demo 1: Neural Network Perception", frame)
    if cv2.waitKey(25) & 0xFF == ord('q'): break

video.release()
cv2.destroyAllWindows()