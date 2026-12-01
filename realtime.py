"""Live recognition: MediaPipe tracking every frame, CNN+RNN prediction on a rolling time window."""

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import config as C
from hand_tracking import HandTracker, draw_boxes, open_camera
from predict import load_bundle, to_model_inputs


class SignRecognizer:
    """Rolling time-window prediction with hand-presence gating and probability smoothing."""

    def __init__(self, model, classes, cfg, window=2.0, hop=0.25, smooth=4, min_presence=0.5):
        self.model, self.classes, self.cfg = model, classes, cfg
        self.window, self.hop, self.min_presence = window, hop, min_presence
        self.smooth = smooth
        self.reset()

    def reset(self):
        self.buffer = deque()
        self.smoother = deque(maxlen=self.smooth)
        self.last_pred = 0.0
        self.label, self.score = "", 0.0

    def update(self, now, left, right, feat):
        self.buffer.append((now, left, right, feat))
        while now - self.buffer[0][0] > self.window:
            self.buffer.popleft()
        if now - self.buffer[0][0] < 0.9 * self.window or now - self.last_pred < self.hop:
            return self.label, self.score
        self.last_pred = now

        feats = np.stack([b[3] for b in self.buffer])
        present = np.maximum(feats[:, C.HAND_DIM - 1], feats[:, 2 * C.HAND_DIM - 1])
        if present.mean() < self.min_presence:
            self.smoother.clear()
            self.label, self.score = "", 0.0
            return self.label, self.score

        inputs = to_model_inputs([b[1] for b in self.buffer], [b[2] for b in self.buffer],
                                feats, self.cfg)
        self.smoother.append(self.model(inputs, training=False).numpy()[0])
        mean = np.mean(self.smoother, axis=0)
        best = int(np.argmax(mean))
        self.label, self.score = self.classes[best], float(mean[best])
        if self.label == "_none":
            self.label, self.score = "", 0.0
        return self.label, self.score

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(Path(C.OUT_DIR) / "model" / "asl_model.keras"))
    p.add_argument("--camera", type=int, default=C.CAMERA_INDEX)
    p.add_argument("--window", type=float, default=2.0, help="seconds; match your clip length")
    p.add_argument("--hop", type=float, default=0.25, help="seconds between predictions")
    p.add_argument("--smooth", type=int, default=4)
    p.add_argument("--threshold", type=float, default=0.6)
    p.add_argument("--min-presence", type=float, default=0.5)
    args = p.parse_args()

    model, classes, cfg = load_bundle(args.model)
    recognizer = SignRecognizer(model, classes, cfg, args.window, args.hop,
                                args.smoothm, args.min_presence)

    cap = open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open camera")

    buffer, smoother = deque(), deque(maxlen=args.smooth)
    label, score, last_pred = "", 0.0, 0.0

    with HandTracker(fps=C.CAPTURE_FPS) as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic()
            label, score = recognizer.update(now, *tracker.process(frame, int(now * 1000)))
            draw_boxes(frame, tracker)
            view = cv2.flip(cv2.resize(frame, (960, 540)), 1)
            text = f"{label}    score:.2f" if label and score >= args.threshold else "..."
            cv2.rectangle(view, (0, 0), (960, 46), (0, 0, 0), -1)
            cv2.putText(view, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0) if score >= args.threshold else (200, 200, 200), 2)
            cv2.imshow("Sing language words recognition (Press 'q' to quit)", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()