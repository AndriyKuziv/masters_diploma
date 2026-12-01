"""MediaPipe tracking -> per-frame hand crops and body-normalized landmark features.

The same stateful tracker runs offline (preprocess) and live (realtime) so features match.
"""
import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config as C

L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 11, 12, 15, 16
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
POSE_CONNECTIONS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16))


def draw_boxes(frame, tracker):
    for slot in tracker.slots:
        if slot is not None:
            cx, cy, side = slot["box"]
            cv2.rectangle(frame, (int(cx - side / 2), int(cy - side / 2)),
                          (int(cx + side / 2), int(cy + side / 2)), (0, 255, 0), 3)


def draw_landmarks(frame, tracker):
    if tracker.body is not None:
        pose = tracker.body[2]
        pt = lambda i: (int(pose[i][0]), int(pose[i][1]))
        for a, b in POSE_CONNECTIONS:
            cv2.line(frame, pt(a), pt(b), (255, 128, 0), 3)
        for i in C.POSE_IDS:
            cv2.circle(frame, pt(i), 7, (255, 128, 0), -1)
    for slot in tracker.slots:
        if slot is None:
            continue
        pts = [(int(x), int(y)) for x, y, _ in slot["lm"]]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 255, 255), 2)
        for p in pts:
            cv2.circle(frame, p, 4, (255, 255, 255), -1)


def open_camera(index=0, width=C.CAPTURE_WIDTH, height=C.CAPTURE_HEIGHT, fps=C.CAPTURE_FPS):
    backends = { "DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF }
    backend = backends.get(C.CAPTURE_BACKEND, cv2.CAP_ANY) if os.name == "nt" else cv2.CAP_ANY

    cap = cv2.VideoCapture(index, backend)
    if C.CAPTURE_FOURCC:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    return cap


def hand_box(lm):
    xy = lm[:, :2]
    lo, hi = xy.min(0), xy.max(0)
    palm = np.linalg.norm(xy[9] - xy[0])
    side = max(float((hi - lo).max()) * C.CROP_MARGIN, 3.0 * palm, 24.0)

    return np.array([*(lo + hi) / 2, side], np.float32)


def crop_square(frame, box, out):
    h, w = frame.shape[:2]
    cx, cy, side = box
    s = max(2, int(round(side)))
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    patch = np.zeros((s, s, 3), np.uint8)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + s), min(h, y0 + s)
    if xb > xa and yb > ya:
        patch[ya - y0:yb - y0, xa - x0:xb - x0] = frame[ya:yb, xa:xb]

    return cv2.resize(patch, (out, out), interpolation=cv2.INTER_AREA)


def hand_features(lm, center, scale):
    body = (lm[:, :2] - center) / scale
    palm = np.linalg.norm(lm[9, :2] - lm[0, :2]) + 1e-6
    local = (lm - lm[0]) / palm

    return np.concatenate([body.ravel(), local.ravel(), [1.0]]).astype(np.float32)

class HandTracker:
    def __init__(self, fps=30.0, crop_size=C.STORED_CROP, hand_model=C.HAND_MODEL, pose_model=C.POSE_MODEL):
        base = mp_python.BaseOptions
        mode = vision.RunningMode.VIDEO
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base(model_asset_path=str(hand_model)), running_mode=mode, num_hands=2,
            min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base(model_asset_path=str(pose_model)), running_mode=mode, num_poses=1))
        self.crop_size = crop_size
        self.step_ms = max(1, int(round(1000.0 / (fps or 30.0))))
        self.ts_ms = 0
        self.body = None
        self.slots = [None, None]       # signer's left hand, signer's right hand
        self.display_hands = [None, None]
        self.display_pose = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.hands.close()
        self.pose.close()

    def close(self):
        self.hands.close()
        self.pose.close()

    def process(self, frame_bgr, ts_ms=None):
        h, w = frame_bgr.shape[:2]
        self.ts_ms = max(self.ts_ms + 1, ts_ms) if ts_ms is not None else self.ts_ms + self.step_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))
        hand_res = self.hands.detect_for_video(image, self.ts_ms)
        pose_res = self.pose.detect_for_video(image, self.ts_ms)

        if pose_res.pose_landmarks:
            pose = np.array([[p.x * w, p.y * h] for p in pose_res.pose_landmarks[0]], np.float32)
            center = (pose[L_SHOULDER] + pose[R_SHOULDER]) / 2
            width = float(np.linalg.norm(pose[L_SHOULDER] - pose[R_SHOULDER]))
            self.body = (center, max(width, 0.05 * w), pose)
        center, scale, pose = self.body or (np.array([w / 2, h / 2], np.float32), 0.25 * w, None)

        hands = [(np.array([[p.x * w, p.y * h, p.z * w] for p in lms], np.float32),
                hd[0].category_name)
                for lms, hd in zip(hand_res.hand_landmarks, hand_res.handedness)]
        detected = self._assign(hands, pose)
        self.display_hands = detected
        self.display_pose = pose

        crops, feats = [], []
        for s in (0, 1):
            self._update_slot(s, detected[s], center, scale)
            slot = self.slots[s]
            if slot is None:
                crops.append(np.zeros((self.crop_size, self.crop_size, 3), np.uint8))
                feats.append(np.zeros(C.HAND_DIM, np.float32))
                continue
            crop = crop_square(frame_bgr, slot["box"], self.crop_size)
            crops.append(np.ascontiguousarray(crop[:, ::-1]) if s == 0 else crop)
            feats.append(slot["feat"])

        pose_feat = (((pose[C.POSE_IDS] - center) / scale).ravel() if pose is not None
                    else np.zeros(len(C.POSE_IDS) * 2, np.float32))

        return crops[0], crops[1], np.concatenate([feats[0], feats[1], pose_feat]).astype(np.float32)

    def draw_landmarks(self, frame_bgr):
        for slot, landmarks in enumerate(self.display_hands):
            if landmarks is None:
                continue
            color = (255, 180, 0) if slot == 0 else (0, 220, 100)
            points = [tuple(np.round(point[:2]).astype(int)) for point in landmarks]
            for start, end in HAND_CONNECTIONS:
                cv2.line(frame_bgr, points[start], points[end], color, 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(frame_bgr, point, 3, (255, 255, 255), -1, cv2.LINE_AA)

        if self.display_pose is not None:
            points = {
                index: tuple(np.round(self.display_pose[index]).astype(int))
                for index in C.POSE_IDS
            }
            for start, end in POSE_CONNECTIONS:
                if start in points and end in points:
                    cv2.line(frame_bgr, points[start], points[end], (0, 200, 255), 2, cv2.LINE_AA)
            for point in points.values():
                cv2.circle(frame_bgr, point, 5, (0, 200, 255), -1, cv2.LINE_AA)
    

    def _assign(self, hands, pose):
        slots = [None, None]
        if pose is not None:
            pairs = sorted((float(np.linalg.norm(lm[0, :2] - pose[(L_WRIST, R_WRIST)[s]])), i, s)
                            for i, (lm, _) in enumerate(hands) for s in (0, 1))
            used = set()
            for _, i, s in pairs:
                if slots[s] is None and i not in used:
                    slots[s] = hands[i][0]
                    used.add(i)
        
        else:
            for lm, label in hands:
                s = 0 if label == "Right" else 1 # MediaPipe labels assume a mirrored image
                if slots[s] is None:
                    slots[s] = lm
        
        return slots

    def _update_slot(self, s, lm, center, scale):
        slot = self.slots[s]
        if lm is not None:
            box = hand_box(lm)
            if slot is not None:
                box[:2] = 0.6 * box[:2] + 0.4 * slot["box"][:2]
                box[2] = 0.3 * box[2] + 0.7 * slot["box"][2]    # zoom jitter hurts more than slight lag
            self.slots[s] = {"box": box, "feat": hand_features(lm, center, scale),
                             "lm": lm, "age": 0}
        elif slot is not None and slot["age"] < C.MAX_GAP:
            slot["age"] += 1
        else:
            self.slots[s] = None