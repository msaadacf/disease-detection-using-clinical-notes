"""This file would help to draw the model architecture figure that I will later use for reporting, saving it here: results/figures/architecture.png

Placement of this file:    python scripts/draw_architecture.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "architecture.png"

fig, ax = plt.subplots(figsize=(7.2, 3.1))
ax.set_xlim(0, 100)
ax.set_ylim(0, 44)
ax.axis("off")


def box(x, y, w, h, text, color, size=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=color, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#333333"))


# shared input path
box(0.5, 17, 11, 10, "Clinical note\nor GPT-4\nsummary", "#e8eef7", bold=True)
arrow(12, 22, 14, 22)
box(14.5, 17, 14.5, 10, "Tokenise\n(lower-case words)\ntruncate 400 / 128", "#e8eef7", size=7)
arrow(29.6, 22, 31.6, 22)
box(32.5, 17, 11, 10, "Embedding\n128-d\n(from scratch)", "#fdf1dc")

# three encoder branches
enc = [(33, "BiGRU / BiLSTM\n1 layer, 128 per direction", "#dcefdc"),
       (19.5, "1D-CNN\nkernels 3, 4, 5 x 128 filters\nReLU", "#dcefdc"),
       (6, "Transformer encoder\n2 layers, 4 heads, FFN 256\n+ learned positions", "#dcefdc")]
for y, text, c in enc:
    arrow(44, 22, 48, y + 4.5)
    box(48.5, y, 20, 9, text, c)
    arrow(69, y + 4.5, 73, 22)

box(73.5, 17, 11, 10, "Masked pooling\nmean + max\n(CNN: max)", "#fdf1dc")
arrow(85, 22, 88, 22)
box(88.5, 17, 11, 10, "Dropout\nLinear -> 1\nsigmoid\np(glaucoma)", "#f6dede", bold=False)

ax.text(50, 43, "Shared pipeline: only the encoder block changes between models",
        ha="center", va="center", fontsize=8, style="italic")
ax.text(58.5, 1.5, "Baseline (no neural encoder): TF-IDF uni/bi-grams  ->  L2 logistic regression",
        ha="center", va="center", fontsize=7.2, color="#444444")
fig.tight_layout(pad=0.2)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=300)
print("saved", OUT)
