"""So, this file tests whether giving each (race x label) group equal total weight in training closes the per-race AUC gap.

First train the re-weighted models from scripts folder:
    python scripts/run_experiments.py 
then run this file
    python extras/reweighting_report.py

This file would write results/extras/reweighting_<text>_<model>.csv|.png, please have a look there for its results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import RACES  # noqa: E402

COLS = ["auc", "auc_asian", "auc_black", "auc_white", "es_auc", "auc_gap", "sensitivity", "specificity"]


def load(tag, text, model):
    files = sorted((ROOT / "results/runs").glob(f"{tag}{text}_{model}_s*.json"))
    return pd.DataFrame([json.loads(f.read_text()) for f in files])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    a = ap.parse_args()
    rows = []
    for tag, name in (("", "Baseline (unweighted)"), ("rw_", "Group re-weighted")):
        df = load(tag, a.text, a.model)
        rows.append({"setting": name, "seeds": len(df),
                     **{c: f"{df[f'test_{c}'].mean():.3f} ± {df[f'test_{c}'].std(ddof=1):.3f}" for c in COLS}})
        rows[-1]["_df"] = df
    out_dir = ROOT / "results/extras"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in r.items() if k != "_df"} for r in rows]).to_csv(out_dir / f"reweighting_{a.text}_{a.model}.csv", index=False)

    labels = ["Overall"] + [r.capitalize() for r in RACES] + ["ES-AUC"]
    keys = ["auc"] + [f"auc_{r}" for r in RACES] + ["es_auc"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for i, r in enumerate(rows):
        df = r["_df"]
        ax.bar(x + (i - 0.5) * 0.38, [df[f"test_{k}"].mean() for k in keys], 0.38,
               yerr=[df[f"test_{k}"].std(ddof=1) for k in keys], capsize=3, label=r["setting"])
    ax.set_xticks(x, labels)
    ax.set_ylim(0.6, 0.95)
    ax.set_ylabel("Test AUC (mean ± std, 3 seeds)")
    ax.set_title(f"Group re-weighting: {a.model} on {a.text}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"reweighting_{a.text}_{a.model}.png", dpi=200)
    print(pd.read_csv(out_dir / f"reweighting_{a.text}_{a.model}.csv").to_string(index=False))


if __name__ == "__main__":
    main()
