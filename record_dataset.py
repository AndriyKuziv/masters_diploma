"""Record labelled ASL clips from a webcam into data/raw/<word>/."""
import argparse
import time
from contextlib import nullcontext
from pathlib import Path
from hand_tracking import HandTracker, open_camera

import cv2

import config as C


PERSON_NUMBER = 3

PREVIEW = (960, 540)


def show(frame, text, color, tracker=None):
    if tracker is not None:
        tracker.process(frame)
        frame = frame.copy()
        tracker.draw_landmarks(frame)
    view = cv2.flip(cv2.resize(frame, PREVIEW), 1)
    cv2.putText(view, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.imshow("recorder (q to quit)", view)
    return cv2.waitKey(1) & 0xFF != ord("q")

def countdown(cap, seconds, label, tracker=None):
    end = time.perf_counter() + seconds
    while (left := end - time.perf_counter()) > 0:
        ok, frame = cap.read()
        if not ok or not show(frame, f"{label} in {int(left) + 1}", (0, 200, 255), tracker):
            return False
    return True


def capture(cap, seconds, tracker=None):
    frames = []
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        if not show(frame, "REC", (0, 0, 255), tracker):
            return None, 0.0
    elapsed = time.perf_counter() - start
    return frames, (len(frames) / elapsed if elapsed > 0 else 0.0)


def save(frames, fps, path):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in frames:
        writer.write(frame)
    writer.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--word", required=True)
    p.add_argument("--takes", type=int, default=40)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--countdown", type=int, default=3)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--min-fps", type=float, default=20.0)
    p.add_argument("--raw-dir", default=C.RAW_DIR)
    p.add_argument("--no-landmarks", action="store_false", dest="show_landmarks",
                   help="disable the real-time MediaPipe overlay")
    p.set_defaults(show_landmarks=True)
    args = p.parse_args()

    out_dir = Path(args.raw_dir) / args.word
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open camera")

    existing = len(list(out_dir.glob("*.mp4")))

    tracker_context = HandTracker(fps=C.CAPTURE_FPS) if args.show_landmarks else nullcontext()
    with tracker_context as tracker:
        for take in range(args.takes):
            if not countdown(cap, args.countdown, f"'{args.word}' take {take + 1}/{args.takes}",
                             tracker):
                break
            frames, fps = capture(cap, args.seconds, tracker)
            if frames is None:
                break
            if len(frames) < 2:
                print("camera returned no frames, take skipped")
                continue

            path = out_dir / f"{args.word}_{PERSON_NUMBER * args.takes + (existing + take + 1):04d}.mp4"
            save(frames, fps, path)
            h, w = frames[0].shape[:2]
            print(f"saved {path} ({len(frames)} frames, {fps:.1f} fps, {w}x{h})")
            if fps < args.min_fps:
                print(f"    warning: {fps:.1f} fps is too low for reliable hand tracking; "
                      f"run check_camera.py")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
