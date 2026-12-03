"""Summarise runs/results.csv: mean and spread per model and data budget, plus a chart.

    python -m openjunction.analyze runs/results.csv --out runs/data_budget.png
"""
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default="data_budget.png")
    a = ap.parse_args()
    df = pd.read_csv(a.results)
    s = df.groupby(["model", "fraction"])["clip_macro_f1"].agg(["mean", "std", "count"]).reset_index()
    print(s.to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, g in s.groupby("model"):
        ax.errorbar(g["fraction"] * 100, g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3, label=m)
    ax.set_xlabel("Training clips used (%)"); ax.set_ylabel("Test clip macro F1"); ax.set_xticks([25, 50, 100])
    ax.set_title("Does transfer learning help most with little data?"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(a.out, dpi=150); print("saved", a.out)


if __name__ == "__main__":
    main()
