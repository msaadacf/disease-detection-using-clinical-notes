"""This file trains every model on raw notes and GPT-4 summaries from FairCLIP dataset for several seeds.

Usage (from the repo root):
    python scripts/run_experiments.py                         
    python scripts/run_experiments.py --models cnn --texts summary --seeds 42
    python scripts/run_experiments.py --reweight --models gru --tag rw_   # fairness re-weighting later to see if that works any better

For every run it would write:
    results/preds/<tag><text>_<model>_s<seed>.csv   (validation and test probabilities)
    results/runs/<tag><text>_<model>_s<seed>.json   (metrics + efficiency)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import group_weights, load_data          
from src.metrics import evaluate, youden_threshold      
from src.models import NEURAL_MODELS                    
from src.train import run_neural, run_tfidf_lr          

ALL_MODELS = ["tfidf_lr"] + NEURAL_MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--texts", nargs="+", default=["note", "summary"], choices=["note", "summary"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--reweight", action="store_true", help="inverse-frequency (race x label) sample weights")
    ap.add_argument("--tag", default="", help="prefix for output files, e.g. rw_")
    ap.add_argument("--force", action="store_true", help="re-run even if results exist")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    splits = load_data()
    weights = group_weights(splits["train"]) if args.reweight else None
    (ROOT / "results/preds").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/runs").mkdir(parents=True, exist_ok=True)

    for text in args.texts:
        for model in args.models:
            for seed in args.seeds:
                name = f"{args.tag}{text}_{model}_s{seed}"
                out_json = ROOT / f"results/runs/{name}.json"
                if out_json.exists() and not args.force:
                    print(f"skip {name} (done)")
                    continue
                print(f"=== {name}", flush=True)
                if model == "tfidf_lr":
                    val_p, test_p, info = run_tfidf_lr(text, splits, seed, weights)
                else:
                    val_p, test_p, info = run_neural(model, text, splits, seed, weights)

                thr = youden_threshold(splits["val"]["label"], val_p)
                res = {"run": name, "tag": args.tag, "text": text, "model": model, "seed": seed, **info,
                       **{f"val_{k}": v for k, v in evaluate(splits["val"]["label"], val_p, splits["val"]["race"], thr).items()},
                       **{f"test_{k}": v for k, v in evaluate(splits["test"]["label"], test_p, splits["test"]["race"], thr).items()}}
                out_json.write_text(json.dumps(res, indent=2, default=float))

                preds = pd.concat([
                    pd.DataFrame({"split": s, "row": range(len(splits[s])), "label": splits[s]["label"],
                                  "race": splits[s]["race"], "prob": p})
                    for s, p in (("val", val_p), ("test", test_p))])
                preds.to_csv(ROOT / f"results/preds/{name}.csv", index=False)
                print(f"    test AUC {res['test_auc']:.4f} | sens {res['test_sensitivity']:.3f} "
                      f"spec {res['test_specificity']:.3f} | ES-AUC {res['test_es_auc']:.4f} | "
                      f"{info['train_time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
