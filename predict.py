"""Classify a recorded video with the hand-crop + landmark model."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

import config as C
import data as data_lib
import model as model_lib   # noqa: F401 registers custom layers
from hand_tracking import HandTracker


def load_bundle(model_path):
    model_path = Path(model_path)
    model = keras.models.load_model(model_path)
    classes = json.loads((model_path.parent / "label_map.json").read_text())["classes"]
    cfg = json.loads((model_path.parent / "inference_config.json").read_text())

    return model, classes, cfg


def to_model_inputs(lefts, rights, feats, cfg):
    """Raw per-frame tracker output -> batched model inputs, same path as evaluation."""
    idx = np.round(np.linspace(0, len(feats) - 1, cfg["stored_frames"])).astype(int)
    rgb = lambda crops: np.stack([cv2.cvtColor(crops[i], cv2.COLOR_BGR2RGB) for i in idx])
    inputs = data_lib.make_inputs(tf.constant(rgb(lefts)), tf.constant(rgb(rights)),
                                  tf.constant(np.stack([feats[i] for i in idx])),
                                  cfg["frames"], cfg["crop_size"])
    
    return {k: v[None] for k, v in inputs.items()}


def track_video(path, mirrored=False):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    lefts, rights, feats = [], [], []
    with HandTracker(fps=fps) as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirrored:
                frame = cv2.flip(frame, 1)
            left, right, feat = tracker.process(frame)
            lefts.append(left)
            rights.append(right)
            feats.append(feat)

    cap.release()
    return lefts, rights, feats, fps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--model", default=str(Path(C.OUT_DIR) / "model" / "asl_model.keras"))
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--mirrored", action="store_true")
    p.add_argument("--sliding", action="store_true", help="scan a long video")
    p.add_argument("--window", type=float, default=2.0, help="seconds")
    p.add_argument("--hop", type=float, default=0.5, help="seconds")
    args = p.parse_args()

    model, classes, cfg = load_bundle(args.model)

    lefts, rights, feats, fps = track_video(args.video, args.mirrored)

    if len(feats) < 2:
        raise SystemExit("Could not read the video")

    if not args.sliding:
        probs = model(to_model_inputs(lefts, rights, feats, cfg), training=False).numpy()[0]
        for rank, i in enumerate(np.argsort(-probs)[:args.topk], 1):
            print(f"{rank}. {classes[i]:<25} {probs[i]:.3f}")
        return

    win, hop = int(args.window * fps), max(1, int(args.hop * fps))
    for start in range(0, max(1, len(feats) - win + 1), hop):
        sl = slice(start, start + win)
        probs = model(to_model_inputs(lefts[sl], rights[sl], feats[sl], cfg),
                      training=False).numpy()[0]
        best = int(np.argmax(probs))
        print(f"[{start / fps:6.2f}s - {(start + args.window) / fps:6.2f}s] "
              f"{classes[best]:<25} {probs[best]:.3f}")


if __name__ == "__main__":
    main()
