# Analysis plan

Written 2026-12-21, after the cohort was built and before any survival model was fitted.

**Question.** Do H&E slide features improve prediction of overall survival beyond clinical variables?

**Time zero.** Tissue collection date, not diagnosis (see `cohort.py`).

**Comparison set.** Patients with clinical, RNA and slide data. Every model uses the same patients and folds.

**Models** (settings fixed in advance, no tuning on outcome)

| Name | Inputs | Model |
|---|---|---|
| clinical | age, sex, stage, Breslow, ulceration, sample type, time since diagnosis, missing flags | ridge Cox, penalty 0.1 |
| rna | 9 published-biology signatures | ridge Cox, penalty 0.1 |
| slide_mean | mean of tile features, 16 principal components | ridge Cox, penalty 0.1 |
| slide_mil | tile features | attention MIL, Cox loss, 3-seed average |
| clinical+slide, clinical+rna, all | inner out-of-fold risks of the parts | stacked ridge Cox |

`slide_mil` is the slide model used in every fusion.

**Primary comparison.** C-index of clinical+slide minus clinical, in 5-fold patient-level cross-validation
repeated 5 times. All other comparisons are secondary and exploratory.

**Uncertainty.** 1,000 paired patient bootstraps of out-of-fold predictions. These intervals do not include
variation from refitting, so they are somewhat too narrow.

**Secondary.** Leave-site-out validation; 2-year calibration and Brier score; the RNA model, frozen,
in the DFCI anti-PD-1 cohort. DFCI has a different time zero (treatment start) and population, so this tests
transportability and is not a like-for-like external validation. No external cohort tests the slide model.

**Sensitivity.** Slide models repeated in patients whose slide and RNA come from the same tissue type,
because many patients have a slide labelled primary and RNA from a metastasis.

**Known encoder caveat.** Phikon was pretrained without labels on TCGA slides, which may include these.
No outcomes leak, but slide results may be slightly optimistic compared with unseen hospitals.

**Amendment, 2026-12-21, still before any survival model was fitted.** On visual inspection, some slides
with a "primary" barcode (01Z) look like lymph node tissue, so the barcode tissue type may be unreliable. The
tissue-match sensitivity analysis uses those labels and should be read with that in mind. No pathologist has
reviewed the slides.

**Second amendment, 2026-12-21, before the evaluation was run or any results were viewed.** 187 of 417 patients
have a slide labelled primary but RNA from a metastasis. 185 of them have only metastatic samples in TCGA, and
they cluster by hospital (88 of 94 at site EE), which suggests mislabelled slides. The planned tissue-match
subset therefore largely selects by hospital. It is kept as planned, and one check is added: clinical and slide
models refitted in patients whose profiled tissue is a metastasis. No model uses the slide barcode as an input.

**Third amendment, 2026-12-21, before any results were viewed.** An external test of the slide model is added,
replacing the statement above that none exists. CPTAC-CM has 68 patients with tumor slides and survival
(26 deaths). One slide per patient is used: the first by barcode, preferring slides marked tumor. `slide_mil` is
trained once on all TCGA patients and scored unchanged. Its C-index is the external result of interest.
`slide_mean`, a reduced clinical model (age, sex, stage) and its stack with `slide_mil` are secondary. With 26
deaths this test can only detect large effects. CPTAC survival is measured from diagnosis.
