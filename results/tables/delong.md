| Comparison | A | AUC A | B | AUC B | z | p-value |
|---|---|---|---|---|---|---|
| two best (by val AUC) | BiLSTM (Raw note) | 0.885 | TF-IDF + LR (Raw note) | 0.880 | 1.38 | 0.1675 |
| two best neural models | BiLSTM (Raw note) | 0.885 | 1D-CNN (Raw note) | 0.884 | 0.44 | 0.6618 |
| same model, note vs summary | BiLSTM (Raw note) | 0.885 | BiLSTM (GPT-4 summary) | 0.806 | 9.76 | 0.0000 |
