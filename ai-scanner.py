import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO
import time

MODEL_PATH = "v2.pt"
model = YOLO(MODEL_PATH)

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"size": (640, 480)}))
picam2.start()
time.sleep(3)

# ID for every single object
seen_ids_per_class = {0: set(), 1: set(), 2: set(), 3: set()}

# Class counter
counts_per_class = {0: 0, 1: 0, 2: 0, 3: 0}

print("🥜 IMX708 + YOLO11 + TRACK")

while True:
    frame = picam2.capture_array()

    # IMX708 → BGR
    if frame.shape[2] == 4:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    else:
        frame_bgr = frame.copy()

    # Tracking
    results = model.track(
        frame_bgr,
        conf=0.7,    
        classes=[0, 1, 2, 3],
        verbose=False,
        persist=True,
        #tracker="bytetrack.yaml", 
    )

    r = results[0]
    annotated_frame = r.plot()

    # How many nuts are in the frame right now?
    current_per_class = {0: 0, 1: 0, 2: 0, 3: 0}

    if r.boxes is not None and r.boxes.id is not None:
        track_ids = r.boxes.id.int().cpu().tolist()
        class_ids = r.boxes.cls.int().cpu().tolist()
        boxes = r.boxes.xyxy.int().cpu().tolist()

        for tid, cid, box in zip(track_ids, class_ids, boxes):
            if cid not in current_per_class:
                continue 

            current_per_class[cid] += 1

            if tid not in seen_ids_per_class[cid]:
                seen_ids_per_class[cid].add(tid)
                counts_per_class[cid] += 1

            # Id and class recognition
            x1, y1, x2, y2 = box
            cv2.putText(
                annotated_frame,
                "",
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

    # Real time object counting board
    cv2.rectangle(annotated_frame, (10, 10), (250, 120), (0, 0, 0), -1)

    cv2.putText(annotated_frame,
                f"Almonds now: {current_per_class[0]}",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(annotated_frame,
                f"Hazelnuts now: {current_per_class[2]}",
                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(annotated_frame,
                f"Peanuts now: {current_per_class[3]}",
                (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(annotated_frame,
                f"Peppers now: {current_per_class[1]}",
                (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("YOLO v11", annotated_frame)

    key = cv2.waitKey(1)
    if key == ord('q') or key == 27:
        break

picam2.stop()
cv2.destroyAllWindows()