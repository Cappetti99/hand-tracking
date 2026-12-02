from dataclasses import dataclass
import math
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch
from ultralytics import YOLO


@dataclass
class HandGesture:
    last_seen: float
    streak: int = 0
    closed: bool = False

    def update(self, curled_fingers, now):
        if now - self.last_seen > 0.4:
            self.streak = 0
        self.last_seen = now

        if curled_fingers >= 3:
            self.streak = max(0, self.streak) + 1
            if self.streak >= 3 and not self.closed:
                self.closed = True
                return True
        elif curled_fingers <= 1:
            self.streak = min(0, self.streak) - 1
            if self.streak <= -3:
                self.closed = False
        else:
            self.streak = 0
        return False


def count_curled_fingers(points):
    # Il pollice può restare fuori dal pugno, quindi usiamo le altre dita.
    bases = points[[5, 9, 13, 17]]
    joints = points[[6, 10, 14, 18]]
    tips = points[[8, 12, 16, 20]]
    first_segments = joints - bases
    last_segments = tips - joints
    lengths = np.linalg.norm(first_segments, axis=1) * np.linalg.norm(last_segments, axis=1)
    dot_products = np.sum(first_segments * last_segments, axis=1)
    palm_length = np.linalg.norm(bases.mean(axis=0) - points[0])
    reach = np.linalg.norm(tips - bases, axis=1)
    compact = reach < 0.72 * palm_length
    bent = (lengths > 1) & (dot_products < 0.5 * lengths) & (reach < 0.85 * palm_length)
    return np.count_nonzero(compact | bent)


def draw_burst(frame, center, progress):
    x, y = center
    radius = 16 + 95 * progress
    colors = ((0, 230, 255), (230, 105, 255), (255, 235, 50))
    for i in range(10):
        angle = math.tau * i / 10 + progress
        star_x = x + radius * math.cos(angle)
        star_y = y + radius * math.sin(angle) + 22 * progress**2
        star = []
        for j in range(10):
            point_angle = angle + math.tau * j / 10
            size = (14 - 8 * progress) * (1 if j % 2 == 0 else 0.45)
            star.append((round(star_x + size * math.cos(point_angle)),
                         round(star_y + size * math.sin(point_angle))))
        cv2.fillPoly(frame, [np.array(star, dtype=np.int32)], colors[i % 3], cv2.LINE_AA)

    text_position = (max(0, min(x - 40, frame.shape[1] - 95)), max(28, y - 25 - round(45 * progress)))
    cv2.putText(frame, "POF!", text_position, cv2.FONT_HERSHEY_DUPLEX, 0.9, (30, 20, 45), 5, cv2.LINE_AA)
    cv2.putText(frame, "POF!", text_position, cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 240, 255), 2, cv2.LINE_AA)


project = Path(__file__).resolve().parent
checkpoint = project / "runs/pose/hand-pose-pilot/weights/best.pt"
tracker_config = project / "bytetrack-hands.yaml"
model = YOLO(checkpoint)
device = 0 if torch.cuda.is_available() else "cpu"

camera = cv2.VideoCapture(0)
gestures = {}
bursts = []
burst_duration = 0.8

try:
    if not camera.isOpened():
        raise RuntimeError("Impossibile aprire la webcam.")

    while True:
        success, frame = camera.read()
        if not success:
            print("Impossibile leggere un frame dalla webcam.")
            break

        result = model.track(
            frame,
            persist=True,
            tracker=str(tracker_config),
            device=device,
            imgsz=320,
            conf=0.1,
            verbose=False,
        )[0]
        preview = result.plot(color_mode="instance")
        now = monotonic()
        gestures = {track_id: state for track_id, state in gestures.items() if now - state.last_seen < 1}
        if result.boxes.id is not None and result.keypoints is not None:
            track_ids = result.boxes.id.int().tolist()
            hands = result.keypoints.xy.cpu().numpy()
            for track_id, points in zip(track_ids, hands):
                if not np.isfinite(points).all() or np.any(np.all(points == 0, axis=1)):
                    continue
                state = gestures.setdefault(track_id, HandGesture(now))
                if state.update(count_curled_fingers(points), now):
                    center = tuple(points[[0, 5, 9, 13, 17]].mean(axis=0).round().astype(int))
                    bursts.append((center, now))

        bursts = [(center, start) for center, start in bursts if now - start < burst_duration]
        for center, start in bursts:
            draw_burst(preview, center, (now - start) / burst_duration)
        cv2.imshow("Webcam", preview)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.release()
    cv2.destroyAllWindows()
