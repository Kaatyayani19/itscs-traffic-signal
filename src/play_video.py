import cv2

video = cv2.VideoCapture("data/traffic2.mp4")

if not video.isOpened():
    print("Could not open video")
    exit()

while True:
    success, frame = video.read()
    if not success:
        break
    
    cv2.rectangle(frame, (400, 200), (700, 650), (0, 255, 0), 2) 

    cv2.imshow("Traffic", frame)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()