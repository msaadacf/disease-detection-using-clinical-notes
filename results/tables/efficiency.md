| text | model | params | size_mb | train_time_s | infer_ms_per_note | best_epoch |
|---|---|---|---|---|---|---|
| Raw note | TF-IDF + LR | 0.05M | 2.33 | 5 | 0.41 | - |
| Raw note | BiGRU | 1.48M | 5.67 | 685 | 1.89 | 6.67 |
| Raw note | BiLSTM | 1.55M | 5.92 | 642 | 2.26 | 7.67 |
| Raw note | 1D-CNN | 1.48M | 5.66 | 364 | 1.12 | 11.33 |
| Raw note | Transformer | 1.60M | 6.12 | 2755 | 5.30 | 10.33 |
| GPT-4 summary | TF-IDF + LR | 0.02M | 1.02 | 2 | 0.06 | - |
| GPT-4 summary | BiGRU | 0.73M | 2.79 | 222 | 0.29 | 4.67 |
| GPT-4 summary | BiLSTM | 0.80M | 3.05 | 103 | 0.38 | 6.67 |
| GPT-4 summary | 1D-CNN | 0.73M | 2.79 | 44 | 0.25 | 4.33 |
| GPT-4 summary | Transformer | 0.81M | 3.12 | 253 | 0.44 | 6.00 |
