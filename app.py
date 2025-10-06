import cv2
from ultralytics import YOLO

# load model
model = YOLO('./runs/detect/train9/weights/best.pt')

# video file
cap = cv2.VideoCapture("vbv2.mp4")  

if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break


    results = model(frame)

    # detections
    annotated_frame = results[0].plot()

    cv2.imshow("YOLOv8 Video", annotated_frame)

    # exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
