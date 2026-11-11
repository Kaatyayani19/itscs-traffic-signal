import cv2

# Open the same test video
video = cv2.VideoCapture("data/traffic2.mp4")

# Traditional OpenCV Tool 1: Background Subtractor (MOG2)
# This learns the static background and detects moving objects
object_detector = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40)

while video.isOpened():
    success, frame = video.read()
    if not success:
        break

    # Traditional OpenCV Tool 2: Grayscale conversion (simplifies pixel math)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Extract the moving foreground (cars) as a white-on-black mask
    mask = object_detector.apply(gray_frame)
    
    # Traditional OpenCV Tool 3: Thresholding to remove gray shadows
    _, mask = cv2.threshold(mask, 254, 255, cv2.THRESH_BINARY)
    
    # Traditional OpenCV Tool 4: Find Contours (outlines of moving blobs)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        # Calculate area and remove small noise (like blowing leaves)
        area = cv2.contourArea(cnt)
        if area > 800: # Only draw boxes around large moving blobs
            x, y, w, h = cv2.boundingRect(cnt)
            # Draw a blue bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, "Motion Detected", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # Show the original frame and the mask side-by-side
    cv2.imshow("Classical OpenCV Baseline", frame)
    cv2.imshow("Background Subtraction Mask", mask)
    
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()