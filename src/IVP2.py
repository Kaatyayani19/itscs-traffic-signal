import cv2

# Open the same test video used in your YOLO pipeline
video = cv2.VideoCapture("data/traffic2.mp4")

# Traditional Tool 1: Background Subtractor (MOG2)
# Learns the static background and isolates moving objects
object_detector = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40)

while video.isOpened():
    success, frame = video.read()
    if not success:
        break

    # Traditional Tool 2: Grayscale conversion (simplifies pixel math)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Extract the moving foreground (cars) as a white-on-black mask
    mask = object_detector.apply(gray_frame)
    
    # Traditional Tool 3: Binary Thresholding to remove gray shadows
    _, mask = cv2.threshold(mask, 254, 255, cv2.THRESH_BINARY)
    
    # Traditional Tool 4: Find Contours (outlines of moving blobs)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        # Calculate area and filter out small noise (like blowing leaves)
        area = cv2.contourArea(cnt)
        if area > 800:
            # Traditional Tool 5: Bounding Rectangles
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, "Motion Detected", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # Display the original frame and the mathematical mask side-by-side
    cv2.imshow("Classical OpenCV Baseline", frame)
    cv2.imshow("Background Subtraction Mask", mask)
    
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()