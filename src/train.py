"""Creating training loops for the chosen neural models and a TF-IDF + logistic regression baseline.

Each run function below returns (val_prob, test_prob, info) in which info holds
efficiency numbers sich as parameters, model size, training time, inference speed.
"""
from __future__ import annotations

import copy
import io
import pickle
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .data import MAX_LEN, TEXT_COLUMNS, BucketBatchSampler, NotesDataset, Vocab, collate
from .models import build_model

HPARAMS = {  # shared training hyper-parameters
    "batch_size": 64, "max_epochs": 15, "patience": 3, "weight_decay": 1e-4, "grad_clip": 1.0,
    "lr": {"gru": 1e-3, "lstm": 1e-3, "cnn": 1e-3, "transformer": 5e-4},
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(ds, batch_size, shuffle, seed=0):
    sampler = BucketBatchSampler([len(s) for s in ds.ids], batch_size, shuffle, seed)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=collate)


@torch.no_grad()
def predict(model, ds) -> np.ndarray:
    """Probabilities in the dataset's original row order (given batches are length-sorted internally)."""
    model.eval()
    sampler = BucketBatchSampler([len(s) for s in ds.ids], 128, shuffle=False)
    out = np.empty(len(ds), dtype=np.float32)
    for idx in sampler:
        x, l, _, _ = collate([ds[i] for i in idx])
        out[idx] = torch.sigmoid(model(x, l)).numpy()
    return out


def run_neural(name, text, splits, seed, train_weights=None, verbose=True):
    set_seed(seed)
    col, max_len = TEXT_COLUMNS[text], MAX_LEN[text]
    vocab = Vocab(splits["train"][col])
    ds = {k: NotesDataset(v, col, vocab, max_len, train_weights if k == "train" else None) for k, v in splits.items()}
    train_dl = make_loader(ds["train"], HPARAMS["batch_size"], shuffle=True, seed=seed)

    model = build_model(name, len(vocab), max_len)
    opt = torch.optim.AdamW(model.parameters(), lr=HPARAMS["lr"][name], weight_decay=HPARAMS["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    y_val = splits["val"]["label"].to_numpy()

    best_auc, best_state, best_epoch, bad = -1, None, 0, 0
    t0 = time.perf_counter()
    for epoch in range(1, HPARAMS["max_epochs"] + 1):
        model.train()
        total = 0.0
        for x, l, y, w in train_dl:
            opt.zero_grad()
            loss = (loss_fn(model(x, l), y) * w).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), HPARAMS["grad_clip"])
            opt.step()
            total += loss.item() * len(y)
        val_auc = roc_auc_score(y_val, predict(model, ds["val"]))
        if verbose:
            print(f"  [{name}/{text}/s{seed}] epoch {epoch:2d} loss {total / len(ds['train']):.4f} val AUC {val_auc:.4f}", flush=True)
        if val_auc > best_auc:
            best_auc, best_state, best_epoch, bad = val_auc, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= HPARAMS["patience"]:
                break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)

    val_p = predict(model, ds["val"])
    t1 = time.perf_counter()
    test_p = predict(model, ds["test"])
    infer_ms = 1000 * (time.perf_counter() - t1) / len(ds["test"])

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    info = {"params": sum(p.numel() for p in model.parameters()), "size_mb": buf.tell() / 2**20,
            "train_time_s": train_time, "infer_ms_per_note": infer_ms, "best_epoch": best_epoch,
            "epochs_run": epoch, "vocab_size": len(vocab)}
    return val_p, test_p, info


def run_tfidf_lr(text, splits, seed, train_weights=None, verbose=True):
    """TF-IDF (uni+bigrams) + L2 logistic regression; C picked on validation AUC."""
    col = TEXT_COLUMNS[text]
    t0 = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    Xtr = vec.fit_transform(splits["train"][col])
    Xva = vec.transform(splits["val"][col])
    ytr, yva = splits["train"]["label"], splits["val"]["label"]
    best = None
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(Xtr, ytr, sample_weight=train_weights)
        auc = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C, clf)
    _, C, clf = best
    if verbose:
        print(f"  [tfidf_lr/{text}/s{seed}] C={C} val AUC {best[0]:.4f}", flush=True)
    train_time = time.perf_counter() - t0
    val_p = clf.predict_proba(Xva)[:, 1]
    t1 = time.perf_counter()
    test_p = clf.predict_proba(vec.transform(splits["test"][col]))[:, 1]
    infer_ms = 1000 * (time.perf_counter() - t1) / len(test_p)
    size = len(pickle.dumps((vec, clf)))
    info = {"params": int(clf.coef_.size + 1), "size_mb": size / 2**20, "train_time_s": train_time,
            "infer_ms_per_note": infer_ms, "best_epoch": None, "epochs_run": None,
            "vocab_size": len(vec.vocabulary_), "C": C}
    return val_p, test_p, info
