"""
So, this file reads all runs and aggregates them into reporting tables and figures.

   python scripts/analyze.py

It would write results/tables/*.csv|.md and results/figures/*.png.

"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import RACES, TEXT_COLUMNS, load_data                         # noqa: E402
from src.metrics import bootstrap_ci, delong_test, evaluate, youden_threshold  # noqa: E402

RES = ROOT / "results"
TAB, FIG = RES / "tables", RES / "figures"
MODEL_ORDER = ["tfidf_lr", "gru", "lstm", "cnn", "transformer"]
NICE = {"tfidf_lr": "TF-IDF + LR", "gru": "BiGRU", "lstm": "BiLSTM", "cnn": "1D-CNN", "transformer": "Transformer"}
TEXT_NICE = {"note": "Raw note", "summary": "GPT-4 summary"}


def load_runs(tag=""):
    rows = [json.loads(p.read_text()) for p in sorted((RES / "runs").glob("*.json"))]
    df = pd.DataFrame(rows)
    return df[df["tag"] == tag].copy()


def load_ensemble(text, model, tag=""):
    files = sorted((RES / "preds").glob(f"{tag}{text}_{model}_s*.csv"))
    dfs = [pd.read_csv(f) for f in files]
    out = dfs[0][["split", "row", "label", "race"]].copy()
    out["prob"] = np.mean([d["prob"].to_numpy() for d in dfs], axis=0)
    return out


def pm(s):
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def save(df, name):
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text(to_md(df), encoding="utf-8")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    splits = load_data()
    runs = load_runs()
    runs["model"] = pd.Categorical(runs["model"], MODEL_ORDER, ordered=True)
    runs = runs.sort_values(["text", "model", "seed"])

    # 1. main table: mean +/- std over seeds -----------
    metrics = ["auc", "sensitivity", "specificity", "auc_asian", "auc_black", "auc_white", "es_auc", "auprc", "ece"]
    rows = []
    for (text, model), g in runs.groupby(["text", "model"], observed=True):
        rows.append({"Text": TEXT_NICE[text], "Model": NICE[model], "Seeds": len(g),
                     **{m: pm(g[f"test_{m}"]) for m in metrics}})
    main_tab = pd.DataFrame(rows)
    save(main_tab, "main_results")

    # 2. creating efficiency table -------------------------------------
    eff = (runs.groupby(["text", "model"], observed=True)
           .agg(params=("params", "mean"), size_mb=("size_mb", "mean"), train_time_s=("train_time_s", "mean"),
                infer_ms_per_note=("infer_ms_per_note", "mean"), best_epoch=("best_epoch", "mean"))
           .reset_index())
    eff["text"] = eff["text"].map(TEXT_NICE)
    eff["model"] = eff["model"].map(NICE)
    eff["params"] = eff["params"].map(lambda v: f"{v / 1e6:.2f}M")
    for c in ("size_mb", "train_time_s", "infer_ms_per_note", "best_epoch"):
        eff[c] = eff[c].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}" if c != "train_time_s" else f"{v:.0f}")
    save(eff, "efficiency")

    # 3. seed-ensemble metrics and bootstrap CIs ----------
    ens, ci_rows = {}, []
    for text in ("note", "summary"):
        for model in MODEL_ORDER:
            if not list((RES / "preds").glob(f"{text}_{model}_s*.csv")):
                continue
            e = load_ensemble(text, model)
            ens[(text, model)] = e
            v, t = e[e.split == "val"], e[e.split == "test"]
            thr = youden_threshold(v.label, v.prob)
            m = evaluate(t.label, t.prob, t.race, thr)
            row = {"Text": TEXT_NICE[text], "Model": NICE[model]}
            for k in ["auc", "auc_asian", "auc_black", "auc_white", "es_auc"]:
                lo, hi = bootstrap_ci(t.label.to_numpy(), t.prob.to_numpy(), t.race.to_numpy(), k)
                row[k] = f"{m[k]:.3f} [{lo:.3f}, {hi:.3f}]"
            row.update(sensitivity=f"{m['sensitivity']:.3f}", specificity=f"{m['specificity']:.3f}",
                       auprc=f"{m['auprc']:.3f}", ece=f"{m['ece']:.3f}")
            ci_rows.append(row)
    save(pd.DataFrame(ci_rows), "ensemble_with_ci")

    #  4. DeLong tests
    # choosing the two best configurations by validation AUC, so test data is not used for selection
    val_rank = runs.groupby(["text", "model"], observed=True)["val_auc"].mean().sort_values(ascending=False)
    (t1, m1), (t2, m2) = val_rank.index[:2]
    neural = [k for k in val_rank.index if k[1] != "tfidf_lr"]
    tests = [((t1, m1), (t2, m2), "two best (by val AUC)"),
             ((t1, m1), (t1, "tfidf_lr"), "best vs TF-IDF baseline"),
             (neural[0], neural[1], "two best neural models"),
             ((t1, m1), ("summary" if t1 == "note" else "note", m1), "same model, note vs summary")]
    d_rows, seen = [], set()
    for a, b, why in tests:
        if a == b or a not in ens or b not in ens or frozenset((a, b)) in seen:
            continue
        seen.add(frozenset((a, b)))
        ta, tb = ens[a][ens[a].split == "test"], ens[b][ens[b].split == "test"]
        auc1, auc2, z, p = delong_test(ta.label.to_numpy(), ta.prob.to_numpy(), tb.prob.to_numpy())
        d_rows.append({"Comparison": why, "A": f"{NICE[a[1]]} ({TEXT_NICE[a[0]]})", "AUC A": f"{auc1:.3f}",
                       "B": f"{NICE[b[1]]} ({TEXT_NICE[b[0]]})", "AUC B": f"{auc2:.3f}", "z": f"{z:.2f}",
                       "p-value": f"{p:.4f}"})
    save(pd.DataFrame(d_rows), "delong")
    best = (t1, m1)
    print("Best configuration by validation AUC:", best, "| second:", (t2, m2))

    # 5. figures ---
    # ROC curves of the best model, laid out overall and per race
    e = ens[best]
    t = e[e.split == "test"]
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for name, mask in [("All", np.ones(len(t), bool))] + [(r.capitalize(), (t.race == r).to_numpy()) for r in RACES]:
        fpr, tpr, _ = roc_curve(t.label[mask], t.prob[mask])
        auc = evaluate(t.label, t.prob, t.race, 0.5)["auc" if name == "All" else f"auc_{name.lower()}"]
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})", lw=2 if name == "All" else 1.3)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"{NICE[best[1]]}, {TEXT_NICE[best[0]]}")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "roc_best_by_race.png", dpi=200)
    plt.close(fig)

    # per-race AUC for all models (seed mean +/- std) with one panel per text type
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, text in zip(axes, ("note", "summary")):
        g = runs[runs.text == text]
        x = np.arange(len(MODEL_ORDER))
        for i, r in enumerate(RACES):
            s = g.groupby("model", observed=True)[f"test_auc_{r}"]
            ax.bar(x + (i - 1) * 0.27, s.mean().reindex(MODEL_ORDER), 0.27, yerr=s.std().reindex(MODEL_ORDER),
                   label=r.capitalize(), capsize=2)
        ax.set_xticks(x, [NICE[m] for m in MODEL_ORDER], rotation=20, fontsize=8)
        ax.set_title(TEXT_NICE[text])
        ax.set_ylim(0.5, 1.0)
    axes[0].set_ylabel("Test AUC")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "auc_by_race.png", dpi=200)
    plt.close(fig)

    # reliability diagram for every model on its better text type
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    for ax, text in zip(axes, ("note", "summary")):
        for model in MODEL_ORDER:
            if (text, model) not in ens:
                continue
            t = ens[(text, model)].query("split == 'test'")
            bins = np.minimum((t.prob * 10).astype(int), 9)
            cal = t.groupby(bins).agg(p=("prob", "mean"), y=("label", "mean"))
            ax.plot(cal.p, cal.y, "o-", ms=3, label=NICE[model])
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(title=TEXT_NICE[text], xlabel="Mean predicted probability")
    axes[0].set_ylabel("Observed glaucoma rate")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png", dpi=200)
    plt.close(fig)

    # 6. Ten worst errors of the best model: TO BE INCLUDED in my GitHub repo later.
    t = ens[best].query("split == 'test'").copy()
    t["error"] = (t.label - t.prob).abs()
    worst = t.sort_values("error", ascending=False).head(10)
    src = splits["test"].loc[worst.row]
    worst_out = pd.DataFrame({
        "row": worst.row.to_numpy(), "label": worst.label.to_numpy(), "prob": worst.prob.round(3).to_numpy(),
        "type": np.where(worst.label == 1, "false negative", "false positive"), "race": worst.race.to_numpy(),
        "gpt4_summary": src[TEXT_COLUMNS["summary"]].to_numpy(), "note": src[TEXT_COLUMNS["note"]].to_numpy()})
    worst_out.to_csv(TAB / "worst10_errors.csv", index=False)

    # 7. Check: pseudo-patient overlap between splits 
    tr, te = set(splits["train"].pid), set(splits["test"].pid)
    same_note = set(splits["train"].note.str.strip()) & set(splits["test"].note.str.strip())
    (TAB / "data_checks.txt").write_text(
        f"train/test pseudo-id overlap (age|gender|race|ethnicity): {len(tr & te)} of {len(te)} test ids "
        f"(ages have 2 decimals, so many matches are coincidental; not a reliable patient id)\n"
        f"identical note text in both train and test: {len(same_note)}\n"
        f"label balance train/val/test: "
        + ", ".join(f"{k}={v.label.mean():.3f}" for k, v in splits.items()) + "\n")
    print(main_tab.to_string(index=False))


if __name__ == "__main__":
    main()
