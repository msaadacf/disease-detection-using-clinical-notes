# Ten most confident test-set errors: BiLSTM on raw notes

These are the test notes with the largest label minus predicted probability. Full note text is kept only in the git-ignored `worst10_errors.csv`; below each case is paraphrased to show relevant text causing error in my opinion.

**My intuition on errors:** 9 of the 10 worst errors are on rows where race= White patients. This is not entirely surprising given White patients make up 77% of the test set, but White patients also have the lowest per-group AUC. Does the data intrinsically have that bias toward White people where the clinician text is not explicit enough? Or is it because clinicians practiced more caution when writing their notes? Answering this requires a qualitative study with the clinicians. Given I have conducted qualitative studies in past at NielsenIQ, I can already think of a roadmap to conduct this study: Take top 30 worst perfoming errors associated with White patients, compare them apple to apple for the same clinicians' other notes, analyze the differences, and conduct a small observation /  ethnographic study see clinicians write their notes.   

| # | Error | p(glaucoma) | Race | What the note says | Category |
|---|---|---|---|---|---|
| 1 | FN | 0.001 | White | Cupping in both eyes but normal visual field, OCT and IOP; yearly follow-up | Suspect / borderline labelled positive |
| 2 | FN | 0.006 | White | Pigment dispersion, "glaucoma suspect", IOP at goal, monitored off drops | Suspect / borderline labelled positive |
| 3 | FN | 0.006 | Black | "Glaucoma suspect (moderate)", normal field and RNFL, no treatment | Suspect / borderline labelled positive |
| 4 | FP | 0.988 | White | Cataract-surgery consent checklist mentioning eye pressure and pressure control | Glaucoma vocabulary in boilerplate text |
| 5 | FP | 0.986 | White | Sudden vision loss with arcuate field defect; work-up for hereditary optic neuropathy | Glaucoma mimic (other optic neuropathy) |
| 6 | FP | 0.985 | White | Neuro-ophthalmology note: arcuate field change and rim thinning from an intracranial tumour | Glaucoma mimic (other optic neuropathy) |
| 7 | FN | 0.018 | White | Narrow angles, normal IOP/OCT, laser iridotomy planned, "?chronic angle glaucoma" | Angle-closure suspect labelled positive |
| 8 | FP | 0.981 | White | "Non-glaucomatous" field loss, "no pathological cupping" | Negation not captured |
| 9 | FN | 0.020 | White | "Glaucoma suspect" by cup-to-disc ratio and family history; normal tests, monitoring | Suspect / borderline labelled positive |
| 10 | FP | 0.977 | White | Prior laser for pressure, IOP not at goal, field progression, but labelled negative | Probable label noise |

**Summary of categories**

- **Suspect or borderline cases labelled positive (5 of 10, all false negatives):** these notes explicitly call the patient a *glaucoma suspect* with normal structural and functional tests. The model learned that "normal field/OCT, no treatment" means negative. The label definition seems to include suspects, which the text alone does not separate well.
- **Glaucoma mimics (2 of 10):** other optic neuropathies also cause arcuate visual-field defects and rim thinning, and the model keys on those words.
- **Negation (1 of 10):** "non-glaucomatous" and "no pathological cupping" still contain the trigger words. Word-level models without explicit negation handling miss this.
- **Glaucoma words in boilerplate (1 of 10):** surgical consent templates mention eye pressure.
- **Probable label noise (1 of 10):** the note describes treated, progressing glaucoma but is labelled negative.

