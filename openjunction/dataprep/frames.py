"""Extract evenly spaced frames from each clip, after the split.

Writes frames/<split>/<label>/<clip_id>_<k>.jpg so every frame carries its clip id,
which clip-level evaluation needs later.
"""
import argparse, json, os
import cv2
from .splits import read_manifest


def sample_frames(video_path, n=5):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError(f"cannot read frames from {video_path}")
    idx = [int((k + 0.5) * total / n) for k in range(n)]
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("splits")
    ap.add_argument("--out", default="frames")
    ap.add_argument("--per-clip", type=int, default=5)
    a = ap.parse_args()
    rows = {r["clip_id"]: r for r in read_manifest(a.manifest)}
    splits = json.load(open(a.splits))
    for split in ("train", "val", "test"):
        for cid in splits[split]:
            r = rows[cid]
            d = os.path.join(a.out, split, r["label"])
            os.makedirs(d, exist_ok=True)
            for k, f in enumerate(sample_frames(r["path"], a.per_clip)):
                cv2.imwrite(os.path.join(d, f"{cid}_{k}.jpg"), f)
        print(split, len(splits[split]), "clips")


if __name__ == "__main__":
    main()
