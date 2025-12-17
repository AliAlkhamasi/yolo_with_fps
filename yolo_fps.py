#first yolo object detection + fps counter
from ultralytics import YOLO
import cv2
import time

model = YOLO('yolov8s.pt')
cap = cv2.VideoCapture(1)
prev_time = time.time()
while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    results = model(frame)
    annotated_frame = results[0].plot()

    current_time = time.time()
    fps = 1/ (current_time - prev_time)
    prev_time = current_time
    
    cv2.putText(annotated_frame, f'FPS: {int(fps)}', (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow('YOLO Detection + FPS counter', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()