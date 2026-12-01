"""Copy WLASL clips for your vocabulary into data/raw_wlasl/<word>/s<signer>_<video_id>.mp4."""

import argparse
import json
import shutil
from pathlib import Path

import cv2


def trim(src, dst, start, end):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer, i = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i < start or (end != -1 and i > end):
            continue
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
    
    cap.release()
    if writer is None:
        return False
    
    writer.release()
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", required=True, help="WLASL_v0.3.json")
    p.add_argument("--videos", required=True, help="folder with <video_id>.mp4")
    p.add_argument("--out", default="data/raw_wlasl")
    p.add_argument("--words-from", default="data/raw", help="only words that have a folder here")
    p.add_argument("--trim", action="store_true", help="cut by frame_start/frame_end; only for untrimmed source videos")
    args = p.parse_args()

    wanted = {d.name for d in Path(args.words_from).iterdir() if d.is_dir()}
    entries = json.loads(Path(args.json).read_text())
    found, copied, missing = set(), 0, 0

    for entry in entries[:30]: # top 30 words
        word = entry["gloss"].replace(" ", "_")
        if word not in wanted:
            continue

        found.add(word)
        target = Path(args.out) / word
        target.mkdir(parent=True, exist_ok=True)
        
        for inst in entry["instances"]:
            src = Path(args.videos) / f"{inst['video_id']}.mp4"
            if not src.exists():
                missing += 1
                continue
            dst = target / f"{inst.get('signer_id', 'x')}_{inst['video_id']}.mp4"
            if dst.exists():
                continue
            if args.trim and (inst.get("frame_start", 1) > 1 or inst.get("frame_end", -1) != -1):
                copied += trim(src, dst, inst["frame_start"], inst["frame_end"])
            else:
                shutil.copyfile(src, dst)
                copied += 1

    print(f"copied {copied} clips, {missing} instances not downloaded")
    if wanted - found:
        print("not in WLASL:", ", ".join(sorted(wanted - found)))


if __name__ == "__main__":
    main()
