"""In the raw data, I saw text notes mentioning race of the patient, but in some cases. 
So, I'm conducting this test to see whether the notes data has some kind of capacity to make distinction between races at the overall level.
It may help in finding out best courses of actions to reduce race based biased within the models trained on the data.

Test name: Demographic leakage - can race be predicted from the text alone?

If a simple classifier recovers race from notes, then one of the higher level glaucoma models in this experiment could also pick up
race-correlated shortcuts from the text. 
So, I train TF-IDF and multinomial logistic regression to predict race (asian / black / white) and 
report macro one-vs-rest AUC on the test split, with and
without explicit race words masked out.

    python extras/leakage.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import RACES, TEXT_COLUMNS, load_data  # noqa: E402

RACE_WORDS = re.compile(r"\b(black|white|asian|african|american|caucasian|chinese|japanese|korean|vietnamese|"
                        r"indian|filipino|hispanic|latino|latina|race|ethnicity|aa|cauc)\b", re.I)


def run(splits, col, mask_words):
    prep = (lambda s: RACE_WORDS.sub(" ", s)) if mask_words else (lambda s: s)
    tr, va, te = (splits[k][col].map(prep) for k in ("train", "val", "test"))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    Xtr, Xva, Xte = vec.fit_transform(tr), vec.transform(va), vec.transform(te)
    ytr, yva, yte = (splits[k]["race"] for k in ("train", "val", "test"))
    best = None
    for C in (0.3, 1, 3, 10):
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
        auc = roc_auc_score(yva, clf.predict_proba(Xva), multi_class="ovr", average="macro", labels=clf.classes_)
        if best is None or auc > best[0]:
            best = (auc, clf)
    clf = best[1]
    p = clf.predict_proba(Xte)
    per_race = {f"auc_{r}_vs_rest": roc_auc_score(yte == r, p[:, list(clf.classes_).index(r)]) for r in RACES}
    # most race-predictive n-grams for Black vs rest (largest positive coefficients)
    k = list(clf.classes_).index("black")
    top = np.array(vec.get_feature_names_out())[np.argsort(clf.coef_[k])[::-1][:10]]
    return {"macro_auc": roc_auc_score(yte, p, multi_class="ovr", average="macro", labels=clf.classes_),
            "balanced_acc": balanced_accuracy_score(yte, clf.predict(Xte)), **per_race,
            "top_black_ngrams": ", ".join(top)}


def main():
    splits = load_data()
    rows = []
    for text, col in TEXT_COLUMNS.items():
        for mask in (False, True):
            r = run(splits, col, mask)
            rows.append({"text": text, "race_words_masked": mask, **r})
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.insert(len(out.columns) - 1, "chance_balanced_acc", 1 / 3)
    (ROOT / "results/extras").mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(ROOT / "results/extras/race_leakage.csv", index=False)


if __name__ == "__main__":
    main()
