# Glaucoma Detection from Clinical Notes

So, I sat down last week to work on a class project: trying to detect glaucoma from free-text ophthalmology notes in the **FairCLIP** dataset (Harvard-FairVLMed). I was inspired to do this project for a class (Data Mining, CSCE 566 at UL Lafayette) with Dr. Min Shi. Given that Dr. Min Shi was one of the authors of this dataset, I spent a lot of time making sure I get my analysis right. The goal of this project is to compare models in predicting glaucoma from the clinicians' notes. Below, I've reported results: overall AUC, sensitivity, specificity, and AUC for Asian, Black and White patients.

Following models are compared: 1D-CNN, Transformer, Bidirectional GRU, Bidirectional LSTM, and TF-IDF with Logistic Regression

All of these models are trained from scratch on my laptop's CPU. I trained every model on the **raw clinical notes** and, separately, on the **GPT-4 summaries** of the same notes, so that two inputs can be compared directly.

## Highlights

- **Raw notes beat GPT-4 summaries for every model**, by 0.07–0.09 AUC. This is the one large and clearly real effect in the study (for the same BiLSTM, DeLong's test gives z = 9.8, p < 0.0001).
- **On raw notes, the BiGRU, BiLSTM, 1D-CNN and the TF-IDF + logistic regression baseline are tied** at about 0.88 AUC. The gaps between them (≤ 0.005) are no bigger than the seed-to-seed noise and therefore these are not statistically significant. I wanted to show top errors for the best performing model, and I chose BiLSTM. The BiLSTM was selected as that reference model because it had the highest *validation* AUC (its 3-seed ensemble scores 0.885 [0.871, 0.899] on test), but it is not in a meaningful mannger better than the others.
- **The models differ in how they trade sensitivity for specificity**, even though their AUCs are the same. The 1D-CNN (and the TF-IDF baseline) catch more glaucoma cases, while the BiGRU and BiLSTM raise fewer false positives.
- **Race gap on raw notes:** AUC is around 0.94 for Asian, 0.91 for Black and 0.87 for White patients, for all 4 models that are tied. On GPT-4 summaries, the per-race AUCs are almost equal (all about 0.80), but only because every group does worse. It may also be because the GPT-4 summaries are build to be slightly less biased toward one race or another. 
- A small Transformer trained from scratch is the weakest and slowest model: 10000 written notes seem to be not enough to train self-attention without pretraining.

<img width="2559" height="1259" alt="required_metrics_note_vs_summary" src="https://github.com/user-attachments/assets/23d4caab-c2b4-4210-a596-a3603d6b1626" />

<img width="2431" height="1023" alt="metrics_heatmap" src="https://github.com/user-attachments/assets/be3085bd-524c-463f-9355-a05ead426802" />

For detailed results and commentary, please refer to the report [`report/Glaucoma_Detection.docx`](report/Glaucoma_Detection.docx).

For a brief overview of the results, refer to my visualizations and brief commentary in the notebook [`notebooks/results_overview.ipynb`](notebooks/results_overview.ipynb).

## Repository layout

```
src/            data.py (loading, tokeniser, vocab, batching) · models.py · train.py · metrics.py (AUC, ES-AUC, ECE, bootstrap, DeLong)
scripts/        run_experiments.py (train everything) · analyze.py (tables + figures) · draw_architecture.py (Fig. 1)
extras/         leakage.py · reweighting_report.py
notebooks/      results_overview.ipynb (comparison plots across models, data types, metrics and races)
results/        runs/ (per-run metrics JSON) · tables/ · figures/ · extras/ · training logs
docs/           VSCODE_GUIDE.md (beginner walkthrough for running this project in VS Code)
```

## How to reproduce

1. **Get the data.** Download the FairCLIP / Harvard-FairVLMed clinical notes from the [FairCLIP project](https://github.com/Harvard-Ophthalmology-AI-Lab/FairCLIP) under its license, and save the CSV as `data/clinical_notes.csv`. The data is not included in this repository.
2. **Set up the environment** (Python 3.13, Windows PowerShell shown):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
   ```

3. **Train** all 5 models × 2 text types × 3 seeds. This takes about 3–4 hours on a 4-core laptop CPU. Finished runs are skipped, so you can stop and resume.

   ```powershell
   python scripts/run_experiments.py
   ```

4. **Analyse** to produce the tables and figures:

   ```powershell
   python scripts/analyze.py
   ```

5. **Access my additional analyses:**

   ```powershell
   python extras/leakage.py
   python scripts/run_experiments.py --reweight --tag rw_ --texts note --models cnn tfidf_lr
   python extras/reweighting_report.py --model cnn --text note
   ```

