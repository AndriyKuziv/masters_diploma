"""Track hands in data/raw/<word>/<clip>.mp4 and write hand-crop + landmark TFRecords."""
import argparse
import json
import math
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

import config as C


def extra_items(root, classes):
    label_of = {c: i for i, c in enumerate(classes)}
    items = []
    for d in sorted(Path(root).iterdir()):
        if d.is_dir() and d.name in label_of:
            items += [(p, label_of[d.name], d.name, True) for p in sorted(d.rglob("*"))
                      if p.suffix.lower() in C.VIDEO_EXT]

    return items


def _track(path, mirrored):
    from hand_tracking import HandTracker
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None

    lefts, rights, feats = [], [], []
    with HandTracker(fps=cap.get(cv2.CAP_PROP_FPS) or 30.0) as tracker:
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
    return (lefts, rights, np.stack(feats)) if len(feats) >= 2 else None


def _wrist_travel(feats, offset):
    xy = feats[:, offset:offset + 2]
    present = feats[:, offset + C.HAND_DIM - 1] > 0
    both = present[1:] & present[:-1]

    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1)[both].sum())


def extract_clip(item, stored_frames, mirrored, min_presence, jpeg_quality):
    path, label, _, *flags = item
    tracked = _track(path, mirrored)
    if tracked is None:
        return None
    left_travel, right_travel = _wrist_travel(tracked[2], 0), _wrist_travel(tracked[2], C.HAND_DIM)
    if flags and flags[0] and left_travel > max(1.5 * right_travel, 0.5):   #left-dominant signer
        tracked = _track(path, not mirrored) or tracked
    lefts, rights, feats = tracked
    present = np.maximum(feats[:, C.HAND_DIM - 1], feats[:, 2 * C.HAND_DIM - 1])
    if present.mean() < min_presence:
        return None
    idx = np.round(np.linspace(0, len(feats) - 1, stored_frames)).astype(int)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    encode = lambda crops: [cv2.imencode(".jpg", crops[i], params)[1].tobytes() for i in idx]
    return encode(lefts), encode(rights), feats[idx], label, path.stem


def make_example(left, right, landmarks, label, video_id):
    import tensorflow as tf

    def b(values):
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=values))
    
    return tf.train.Example(features=tf.train.Features(feature={
        "left": b(left),
        "right": b(right),
        "landmarks": tf.train.Feature(float_list=tf.train.FloatList(value=landmarks.ravel().tolist())),
        "label": tf.train.Feature(int64_list=tf.train.Int64List(value=[label])),
        "video_id": b([video_id.encode()]),
    })).SerializeToString()

def stratified_split(items, val_ratio, test_ratio, seed):
    by_class = defaultdict(list)
    for item in items:
        by_class[item[1]].append(item)

    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}

    for label in sorted(by_class):
        group = by_class[label]
        rng.shuffle(group)
        n = len(group)
        n_test = max(1, int(round(n * test_ratio))) if n >= 4 else int(n >= 2)
        n_val = max(1, int(round(n * val_ratio))) if n >= 4 else int(n >= 3)
        splits["test"] += group[:n_test]
        splits["val"] += group[n_test:n_test + n_val]
        splits["train"] += group[n_test + n_val:]

    return splits


def list_videos(raw_dir, min_per_class):
    raw = Path(raw_dir)
    class_names = sorted(d.name for d in raw.iterdir() if d.is_dir())
    items, kept = [], []
    for name in class_names:
        clips = [p for p in sorted((raw / name).rglob("*"))
                 if p.suffix.lower() in C.VIDEO_EXT]
        if len(clips) < min_per_class:
            print(f"[skip] class '{name}' has only {len(clips)} clips")
            continue
        kept.append(name)
    for label, name in enumerate(kept):
        for p in sorted((raw / name).rglob("*")):
            if p.suffix.lower() in C.VIDEO_EXT:
                items.append((p, label, name))

    return kept, items


def write_split(name, items, out_dir, args):
    import tensorflow as tf
    if not items:
        return {}, 0
    n_shards = max(1, math.ceil(len(items) / C.SHARD_SIZE))
    writers = [
        tf.io.TFRecordWriter(str(out_dir / f"{name}-{i:05d}-of-{n_shards:05d}.tfrecord"))
        for i in range(n_shards)
    ]
    worker = partial(extract_clip, stored_frames=args.stored_frames, mirrored=args.mirrored,
                    min_presence=args.min_presence, jpeg_quality=args.jpeg_quality)
    counts, written = defaultdict(int), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item, result in zip(items, pool.map(worker, items, chunksize=2)):
            if result is None:
                print(f"    [{name}] skipped {item[0]} (unreadable or hands rarely detected)")
                continue
            writers[written % n_shards].write(make_example(*result))
            counts[item[2]] += 1
            written += 1
    for w in writers:
        w.close()
    
    print(f"[{name}] wrote {written}/{len(items)} clips")

    return dict(counts), written


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default=C.RAW_DIR)
    p.add_argument("--out-dir", default=C.TFRECORD_DIR)
    p.add_argument("--stored-frames", type=int, default=C.STORED_FRAMES)
    p.add_argument("--jpeg-quality", type=int, default=C.JPEG_QUALITY)
    p.add_argument("--val-split", type=float, default=0.15)
    p.add_argument("--test-split", type=float, default=0.15)
    p.add_argument("--min-per-class", type=int, default=4)
    p.add_argument("--min-presence", type=float, default=0.3)
    p.add_argument("--mirrored", action="store_true", help="raw clips were saved mirrored")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--train-only-dir", help="extra clips (e.g. WLASL) used for training only")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classes, items = list_videos(args.raw_dir, args.min_per_class)
    if not items:
        raise SystemExit(f"No videos found under {args.raw_dir}")
    print(f"{len(classes)} classes, {len(items)} clips")

    splits = stratified_split(items, args.val_split, args.test_split, args.seed)
    if args.training_only_dir:
        extra = extra_items(args.train_only_dir, classes)
        splits["train"] += extra
        print(f"+{len(extra)} training-only clips from {args.train_only_dir}")
    stats = {
        "classes": classes,
        "stored_frames": args.stored_frames,
        "stored_crop": C.STORED_CROP,
        "feature_dim": C.FEATURE_DIM,
        "counts": {},
        "split_sizes": {},
    }
    for name in ("train", "val", "test"):
        split_dir = out_dir / name
        split_dir.mkdir(exist_ok=True)
        stats["counts"][name], stats["split_sizes"][name] = write_split(name, splits[name], split_dir, args)

    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    (out_dir / "label_map.json").write_text(json.dumps({"classes": classes}, indent=2))
    print(json.dumps(stats["split_sizes"], indent=2))


if __name__ == "__main__":
    main()
