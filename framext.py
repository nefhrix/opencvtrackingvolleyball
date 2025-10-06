import cv2
import os

cap = cv2.VideoCapture("vbv2.mp4")
output_dir = "frames"
os.makedirs(output_dir, exist_ok=True)

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imwrite(f"{output_dir}/frame_{frame_count:04d}.jpg", frame)
    frame_count += 1

cap.release()
print(f"Extracted {frame_count} frames to {output_dir}")
