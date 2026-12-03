"""Leakage-safe, clip-level data splits.

Consecutive frames from one video are nearly identical, so the split is made on
whole clips before any frame is extracted. Training budgets (25/50/100%) are
nested subsets of the training clips, and validation/test never change.

Input: a manifest CSV with columns clip_id,path,label (label in light/medium/heavy),
and optionally group (e.g. recording day) to keep related clips together.
"""
import argparse, csv, json, random
from collections import defaultdict
from .. import CLASSES


def read_manifest(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["label"] not in CLASSES:
            raise ValueError(f"clip {r['clip_id']}: unknown label {r['label']!r}")
        r.setdefault("group", r["clip_id"])
        if not r.get("group"):
            r["group"] = r["clip_id"]
    ids = [r["clip_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate clip_id in manifest")
    return rows


def stratified_split(rows, ratios=(0.70, 0.15, 0.15), seed=0):
    """Split groups of clips into train/val/test, stratified by label.

    Every clip of a group lands in the same split. A group's label is the
    label of most of its clips.
    """
    if abs(sum(ratios) - 1) > 1e-6:
        raise ValueError("ratios must sum to 1")
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    by_label = defaultdict(list)
    for g, members in groups.items():
        labels = [m["label"] for m in members]
        by_label[max(set(labels), key=labels.count)].append(g)
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for label in sorted(by_label):
        gs = sorted(by_label[label])
        rng.shuffle(gs)
        n = len(gs)
        n_val = max(1, round(n * ratios[1])) if n >= 3 else 0
        n_test = max(1, round(n * ratios[2])) if n >= 3 else 0
        parts = {"test": gs[:n_test], "val": gs[n_test:n_test + n_val], "train": gs[n_test + n_val:]}
        for split, sel in parts.items():
            for g in sel:
                out[split].extend(m["clip_id"] for m in groups[g])
    for k in out:
        out[k].sort()
    return out


def budget(train_ids, rows, fraction, seed=0):
    """Nested, label-stratified subset of training clips (25% is inside 50%)."""
    label = {r["clip_id"]: r["label"] for r in rows}
    rng = random.Random(seed)
    chosen = []
    for c in CLASSES:
        ids = sorted(i for i in train_ids if label[i] == c)
        rng.shuffle(ids)
        k = max(1, round(len(ids) * fraction)) if ids else 0
        chosen.extend(ids[:k])
    return sorted(chosen)


def check_no_leakage(splits):
    seen = {}
    for name, ids in splits.items():
        for i in ids:
            if i in seen:
                raise AssertionError(f"clip {i} is in both {seen[i]} and {name}")
            seen[i] = name


def main():
    ap = argparse.ArgumentParser(description="Make clip-level train/val/test splits")
    ap.add_argument("manifest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="splits.json")
    a = ap.parse_args()
    rows = read_manifest(a.manifest)
    s = stratified_split(rows, seed=a.seed)
    check_no_leakage(s)
    s["budgets"] = {str(f): budget(s["train"], rows, f, a.seed) for f in (0.25, 0.5, 1.0)}
    s["seed"] = a.seed
    with open(a.out, "w") as f:
        json.dump(s, f, indent=2)
    print({k: len(v) for k, v in s.items() if isinstance(v, list)}, "->", a.out)


if __name__ == "__main__":
    main()
