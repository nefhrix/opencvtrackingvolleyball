import cv2
from ultralytics import YOLO
from centroid_tracker import CentroidTracker
# load model
model = YOLO('./runs/detect/train13/weights/best.pt') # custom model

player_tracker = CentroidTracker(max_lost=30) # max_lost means max number of frames the object or box wasnt detected
ball_tracker = CentroidTracker(max_lost=5)
# video file
cap = cv2.VideoCapture("vbv2.mp4")  

if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break


    results = model(frame, imgsz = 1280, device= "0") # returns a list of frames

    # detections
    player_boxes = []
    ball_boxes = []
     
    for box,cls in zip(results[0].boxes.xyxy.cpu().numpy(), results[0].boxes.cls.cpu().numpy()):
        x1, y1, x2, y2 = box[:4]
        if int(cls) == 0:
            player_boxes.append([x1, y1, x2, y2])
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        elif int(cls) == 1: #elif is basically just else if. 
            ball_boxes.append([x1, y1, x2, y2])
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 2)
  

    # update tracker
    tracked_players = player_tracker.update(player_boxes)
    tracked_balls = ball_tracker.update(ball_boxes)  

    #objext ids
    for (object_id, bbox) in tracked_players.items():
        x1, y1, x2, y2 = bbox
        cv2.putText(frame, str(object_id), (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)

    for (object_id, bbox) in tracked_balls.items():
        x1, y1, x2, y2 = bbox
        cv2.putText(frame, str(object_id), (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

    cv2.imshow("Tracking", frame)


    # exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
