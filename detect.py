import cv2
import requests
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
url = "http://192.168.1.3/capture"

def get_frame_and_ball():
    try:
        img = requests.get(url, timeout=5)
        img_arr = np.frombuffer(img.content, np.uint8)
        frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return None, None

        frame = cv2.resize(frame, None, fx=2, fy=2)

        results = model(frame, conf=0.25, classes=[32], verbose=False)

        ball_center = None

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            ball_center = (cx, cy)

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)

        return frame, ball_center

    except:
        return None, None