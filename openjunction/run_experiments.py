"""Run the full 36-run grid (or a filtered part of it) and collect one results table.

Example:
    python -m openjunction.run_experiments --frames frames --splits splits.json --models cnn mnv2_frozen
"""
import argparse, csv, json, os
from .config import experiment_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--fractions", nargs="*", type=float)
    ap.add_argument("--seeds", nargs="*", type=int)
    a = ap.parse_args()
    from .train import run  # imported here so --help works without torch
    splits = json.load(open(a.splits))
    rows = []
    for cfg in experiment_grid():
        if (a.models and cfg.model not in a.models) or (a.fractions and cfg.fraction not in a.fractions) or (a.seeds and cfg.seed not in a.seeds):
            continue
        done = os.path.join(a.out, cfg.name + ".json")
        r = json.load(open(done)) if os.path.exists(done) else run(cfg, a.frames, splits, a.out)  # resumable
        t = r["test"]
        rows.append({"run": cfg.name, "model": cfg.model, "fraction": cfg.fraction, "seed": cfg.seed,
                     "clip_macro_f1": t["clip"]["macro_f1"], "frame_macro_f1": t["frame"]["macro_f1"],
                     "clip_accuracy": t["clip"]["accuracy"], "medium_f1": t["clip"]["per_class"]["medium"]["f1"],
                     "light_heavy_swaps": t["clip"]["light_heavy_swaps"]})
    if rows:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "results.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"{len(rows)} runs -> {a.out}/results.csv")


if __name__ == "__main__":
    main()
