"""
This file is reserved for loading the data, doing tokenisation and vocabulary work for the FairCLIP's clinical-notes.

The repo publishing this dataset provides its recommended split, so I'm using the same:
(training 7000 / validation 1000 / test 2000).
"""
from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.environ.get("GLAUCOMA_CSV", ROOT / "data" / "clinical_notes.csv"))

TEXT_COLUMNS = {"note": "note", "summary": "gpt4_summary"}   # short name -> csv column
MAX_LEN = {"note": 400, "summary": 128}                       # ~97th / >99th percentile of token counts
RACES = ["asian", "black", "white"]
SPLITS = {"train": "training", "val": "validation", "test": "test"}

PAD, UNK = 0, 1
_TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def load_data(path: Path | str = DATA_PATH) -> dict[str, pd.DataFrame]:
    """Return {'train','val','test'} dataframes with an integer `label` column."""
    df = pd.read_csv(path)
    df["label"] = (df["glaucoma"].str.lower() == "yes").astype(int)
    df["race"] = df["race"].str.lower()
    # Pseudo patient id (first four demographic columns); used only for an overlap sanity check.
    df["pid"] = df[["age", "gender", "race", "ethnicity"]].astype(str).agg("|".join, axis=1)
    out = {}
    for short, name in SPLITS.items():
        out[short] = df[df["use"] == name].reset_index(drop=True)
    return out


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


class Vocab:
    def __init__(self, texts, min_freq: int = 2, max_size: int = 20000):
        counts = Counter(tok for t in texts for tok in tokenize(t))
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(t, UNK) for t in tokenize(text)][:max_len]
        return ids or [UNK]


class NotesDataset(Dataset):
    def __init__(self, df: pd.DataFrame, text_col: str, vocab: Vocab, max_len: int, weights=None):
        self.ids = [vocab.encode(t, max_len) for t in df[text_col]]
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.weights = np.ones(len(df), dtype=np.float32) if weights is None else np.asarray(weights, np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i], self.weights[i]


class BucketBatchSampler(torch.utils.data.Sampler):
    """This function would group notes of similar length into the same batch 
    (this is done because I'm going to be running training models on my laptop's CPU, and less padding is much faster on CPU).
    Batch order is shuffled during every epoch, lengths get a little noise so batches differ between epochs."""

    def __init__(self, lengths, batch_size, shuffle=True, seed=0):
        self.lengths, self.bs, self.shuffle = np.asarray(lengths), batch_size, shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        noise = self.rng.uniform(0, 8, len(self.lengths)) if self.shuffle else 0
        order = np.argsort(self.lengths + noise, kind="stable")
        batches = [order[i:i + self.bs].tolist() for i in range(0, len(order), self.bs)]
        if self.shuffle:
            self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return (len(self.lengths) + self.bs - 1) // self.bs


def collate(batch):
    ids, labels, weights = zip(*batch)
    lengths = torch.tensor([len(x) for x in ids])
    x = torch.full((len(ids), int(lengths.max())), PAD, dtype=torch.long)
    for i, seq in enumerate(ids):
        x[i, : len(seq)] = torch.tensor(seq)
    return x, lengths, torch.tensor(labels), torch.tensor(weights)


def group_weights(df: pd.DataFrame) -> np.ndarray:
    """Inverse-frequency weights over cells normalised to mean 1."""
    cell = df["race"] + "_" + df["label"].astype(str)
    freq = cell.map(cell.value_counts())
    w = 1.0 / freq.to_numpy(dtype=np.float64)
    return (w / w.mean()).astype(np.float32)
