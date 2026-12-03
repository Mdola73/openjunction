"""Vehicle detection for OpenJunction (prototype).

Runs the YOLOX-S object detector (ONNX, COCO classes) on a traffic video and
reports how many vehicles are visible over time, plus a simple congestion level.

Usage:
    python detect.py path/to/video.mp4 --csv results/detections.csv
"""
import argparse, csv
import cv2
import numpy as np
import onnxruntime as ort

VEHICLES = {1: "bicycle", 2: "car", 3: "moto", 5: "bus", 7: "truck"}  # COCO ids
_SESSION = None
_GRID = None


def _load(model_path):
    global _SESSION, _GRID
    if _SESSION is None:
        _SESSION = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        grids, strides = [], []
        for s in (8, 16, 32):
            n = 640 // s
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            g = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(g)
            strides.append(np.full((1, g.shape[1], 1), s))
        _GRID = (np.concatenate(grids, 1), np.concatenate(strides, 1))
    return _SESSION


def detect(frame, model_path="models/yolox_s.onnx", conf=0.2, upscale=2.0):
    """Return a list of (x, y, w, h), label, score for vehicles in a BGR frame.

    Small, far-away vehicles in phone footage are easier to find after upscaling,
    so the frame is enlarged first; boxes are returned in the enlarged frame's pixels.
    """
    session = _load(model_path)
    img = cv2.resize(frame, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC) if upscale != 1 else frame
    h, w = img.shape[:2]
    r = min(640 / h, 640 / w)
    pad = np.full((640, 640, 3), 114, np.uint8)
    resized = cv2.resize(img, (int(w * r), int(h * r)))
    pad[: resized.shape[0], : resized.shape[1]] = resized
    out = session.run(None, {"images": pad.transpose(2, 0, 1)[None].astype(np.float32)})[0]
    grid, stride = _GRID
    out[..., :2] = (out[..., :2] + grid) * stride
    out[..., 2:4] = np.exp(out[..., 2:4]) * stride
    out = out[0]
    scores = out[:, 4:5] * out[:, 5:]
    cls, best = scores.argmax(1), scores.max(1)
    keep = (best > conf) & np.isin(cls, list(VEHICLES))
    boxes, best, cls = out[keep, :4], best[keep], cls[keep]
    if len(boxes) == 0:
        return []
    xywh = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2, boxes[:, 2], boxes[:, 3]], 1) / r
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), best.tolist(), conf, 0.45)
    return [(xywh[i].astype(int).tolist(), VEHICLES[int(cls[i])], float(best[i])) for i in np.array(idx).flatten()]


def level(count):
    """Prototype thresholds for one camera view (to be calibrated on Kigali data)."""
    return "LIGHT" if count <= 1 else ("MEDIUM" if count <= 3 else "HEAVY")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--model", default="models/yolox_s.onnx")
    ap.add_argument("--every", type=float, default=0.5, help="seconds between analysed frames")
    ap.add_argument("--csv", default=None, help="write results to this CSV file")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps * a.every)))
    rows, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            d = detect(frame, a.model)
            kinds = {k: sum(1 for x in d if x[1] == k) for k in VEHICLES.values()}
            rows.append({"time_s": round(i / fps, 1), "vehicles": len(d), "level": level(len(d)), **kinds})
            print(f"{rows[-1]['time_s']:5.1f}s  {len(d):2d} vehicles  {rows[-1]['level']}")
        i += 1
    if a.csv and rows:
        with open(a.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader(); wr.writerows(rows)
        print("saved", a.csv)


if __name__ == "__main__":
    main()
