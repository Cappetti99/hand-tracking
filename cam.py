from dataclasses import dataclass
import math
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.plotting import colors


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),       # Pollice
    (0, 5), (5, 6), (6, 7), (7, 8),       # Indice
    (5, 9), (9, 10), (10, 11), (11, 12),  # Medio
    (9, 13), (13, 14), (14, 15), (15, 16),  # Anulare
    (13, 17), (17, 18), (18, 19), (19, 20), (17, 0),  # Mignolo e palmo
)


@dataclass
class HandGesture:
    last_seen: float
    candidate: str | None = None
    streak: int = 0
    active: str | None = None

    def update(self, gesture, now):
        if gesture != self.candidate or now - self.last_seen > 0.4:
            self.candidate = gesture
            self.streak = 0
        self.last_seen = now
        self.streak += 1
        if gesture is not None and self.streak == 3 and gesture != self.active:
            self.active = gesture
            return gesture != "open"
        return False


def classify_gesture(points):
    # Il pollice può restare fuori dal pugno, quindi usiamo le altre dita.
    bases = points[[5, 9, 13, 17]]
    joints = points[[6, 10, 14, 18]]
    tips = points[[8, 12, 16, 20]]
    first_segments = joints - bases
    last_segments = tips - joints
    lengths = np.linalg.norm(first_segments, axis=1) * np.linalg.norm(last_segments, axis=1)
    dot_products = np.sum(first_segments * last_segments, axis=1)
    palm_length = np.linalg.norm(bases.mean(axis=0) - points[0])
    if palm_length <= 1:
        return None
    reach = np.linalg.norm(tips - bases, axis=1)
    compact = reach < 0.72 * palm_length
    bent = (lengths > 1) & (dot_products < 0.5 * lengths) & (reach < 0.85 * palm_length)
    curled = compact | bent
    extended = (reach >= 0.75 * palm_length) & (lengths > 1) & (dot_products >= 0.5 * lengths)

    if extended[0] and curled[1:].all():
        return "point"
    if extended[:2].all() and curled[2:].all():
        return "victory"
    if np.count_nonzero(curled) >= 3:
        return "fist"
    if np.count_nonzero(curled) <= 1:
        return "open"
    return None


def victory_tips_joined(first, second):
    first_tips = first[[8, 12]]
    second_tips = second[[8, 12]]
    first_palm = first[[5, 9]].mean(axis=0) - first[0]
    second_palm = second[[5, 9]].mean(axis=0) - second[0]
    distance_limit = 0.35 * min(np.linalg.norm(first_palm), np.linalg.norm(second_palm))
    if np.dot(first_tips.mean(axis=0) - first[0], second_tips.mean(axis=0) - second[0]) >= 0:
        return False
    direct = np.linalg.norm(first_tips - second_tips, axis=1).max()
    crossed = np.linalg.norm(first_tips - second_tips[::-1], axis=1).max()
    return min(direct, crossed) <= distance_limit


def show_gesture_image(frame, image):
    height, width = frame.shape[:2]
    image_height, image_width = image.shape[:2]
    scale = min(0.65 * height / image_height, 0.65 * width / image_width)
    size = (max(1, round(image_width * scale)), max(1, round(image_height * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    x, y = (width - size[0]) // 2, (height - size[1]) // 2
    frame[y:y + size[1], x:x + size[0]] = resized


def draw_hand_connections(frame, keypoints, color):
    height, width = frame.shape[:2]
    points = keypoints[:, :2]
    valid = np.isfinite(points).all(axis=1)
    valid &= (points[:, 0] > 0) & (points[:, 0] < width)
    valid &= (points[:, 1] > 0) & (points[:, 1] < height)
    if keypoints.shape[1] == 3:
        valid &= keypoints[:, 2] >= 0.25
    for start, end in HAND_CONNECTIONS:
        if valid[start] and valid[end]:
            a, b = points[[start, end]].round().astype(int).tolist()
            cv2.line(frame, a, b, color, 2, cv2.LINE_AA)


def draw_burst(frame, center, gesture, progress):
    x, y = center
    radius = 16 + 95 * progress
    colors = ((0, 230, 255), (230, 105, 255), (255, 235, 50))
    label = {"fist": "POF!", "victory": "VITTORIA!", "point": "PING!"}[gesture]
    if gesture == "point":
        cv2.circle(frame, center, round(12 + 45 * progress), (255, 235, 50), 3, cv2.LINE_AA)
    star_count = 0 if gesture == "point" else 10
    for i in range(star_count):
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

    (text_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
    text_position = (max(0, min(x - text_width // 2, frame.shape[1] - text_width - 4)),
                     max(28, y - 25 - round(45 * progress)))
    cv2.putText(frame, label, text_position, cv2.FONT_HERSHEY_DUPLEX, 0.9, (30, 20, 45), 5, cv2.LINE_AA)
    cv2.putText(frame, label, text_position, cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 240, 255), 2, cv2.LINE_AA)


project = Path(__file__).resolve().parent
checkpoint = project / "runs/pose/hand-pose-medium/weights/best.pt"
if not checkpoint.is_file():
    checkpoint = project / "runs/pose/hand-pose-pilot/weights/best.pt"
tracker_config = project / "bytetrack-hands.yaml"
gesture_image = cv2.imread(str(project / "assets" / "planko.png"))
if gesture_image is None:
    raise RuntimeError("Impossibile caricare assets/planko.png.")
model = YOLO(checkpoint)
device = 0 if torch.cuda.is_available() else "cpu"

camera = cv2.VideoCapture(0)
gestures = {}
bursts = []
burst_duration = 0.8
two_hand_gesture = HandGesture(monotonic())
image_until = 0.0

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
            conf=0.05,
            verbose=False,
        )[0]
        now = monotonic()
        gestures = {track_id: state for track_id, state in gestures.items() if now - state.last_seen < 1}
        victory_hands = []
        if result.keypoints is not None:
            hands = result.keypoints.data.cpu().numpy()
            track_ids = result.boxes.id.int().tolist() if result.boxes.id is not None else [None] * len(hands)
            for index, (track_id, keypoints) in enumerate(zip(track_ids, hands)):
                color_index = track_id if track_id is not None else len(hands) - 1 - index
                draw_hand_connections(frame, keypoints, colors(color_index, True))
                points = keypoints[:, :2]
                if not np.isfinite(points).all() or np.any(np.all(points == 0, axis=1)):
                    continue
                gesture = classify_gesture(points)
                if gesture == "victory":
                    victory_hands.append(points)
                if track_id is None:
                    continue
                state = gestures.setdefault(track_id, HandGesture(now))
                if state.update(gesture, now):
                    anchor = points[8] if gesture == "point" else points[[0, 5, 9, 13, 17]].mean(axis=0)
                    center = tuple(anchor.round().astype(int))
                    bursts.append((center, gesture, now))

        joined = len(victory_hands) == 2 and victory_tips_joined(*victory_hands)
        if two_hand_gesture.update("joined" if joined else "open", now):
            image_until = now + 2.5

        preview = result.plot(img=frame, color_mode="instance", kpt_line=False)
        bursts = [(center, gesture, start) for center, gesture, start in bursts if now - start < burst_duration]
        for center, gesture, start in bursts:
            draw_burst(preview, center, gesture, (now - start) / burst_duration)
        if now < image_until:
            show_gesture_image(preview, gesture_image)
        cv2.imshow("Webcam", preview)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.release()
    cv2.destroyAllWindows()
