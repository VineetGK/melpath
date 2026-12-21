# melpath

Multimodal survival prediction in melanoma from clinical, RNA-seq and whole-slide image data.

**Question:** do H&E slide features improve overall-survival prediction beyond clinical variables?

**Answer: not reliably, in this study.** Adding slides raised the cross-validated C-index from 0.570 to 0.596
(gain 0.026, 95% CI -0.006 to 0.060), and the gain did not carry over to held-out hospitals or an external
cohort. RNA signatures did help within TCGA (clinical + RNA 0.672, gain 0.102, 95% CI 0.059 to 0.149), but the
RNA model was not shown to work in a separate immunotherapy cohort (0.553, 95% CI 0.470 to 0.627).

![C-index by model](reports/fig1_discrimination.png)

Full results: [report](reports/REPORT.md). The [analysis plan](docs/analysis_plan.md) was written before any
survival model was fitted; dated amendments were added before any results were viewed.

## Data

All sources are public. Nothing is redistributed here; the pipeline downloads what it needs.

| Source | Use | Size |
|---|---|---|
| TCGA-SKCM via cBioPortal | clinical and RNA | 454 patients, 220 deaths, 25 tissue source sites |
| TCGA-SKCM via GDC and NCI Imaging Data Commons | H&E diagnostic slides | 455 slides, 417 patients |
| DFCI anti-PD-1 cohort (Liu et al., Nat Med 2019) via cBioPortal | external test of the RNA model | 121 patients, 62 deaths |
| CPTAC-CM via NCI Imaging Data Commons and GDC | external test of the slide model | 68 patients, 26 deaths |

416 TCGA patients have all three data types.

## Design

- **Survival starts at tissue collection, not diagnosis.** Half of patients were sampled about a year or
  more after diagnosis. Counting that time as follow-up would introduce immortal time bias.
- **Slides are read remotely.** The full archive is about 590 GB. The reader fetches a small overview, finds
  tissue, and requests up to 256 random patches per slide at 20x, roughly 13 GB in total. Only features
  and previews are kept.
- **Features** come from [Phikon](https://huggingface.co/owkin/phikon), a pathology foundation model
  (check its licence before reuse).
- **Models:** ridge Cox for clinical and RNA data, attention-based multiple instance learning for slides,
  and stacked combinations trained on inner out-of-fold predictions.
- **Evaluation:** repeated 5-fold and leave-site-out validation, paired bootstrap intervals, 2-year
  calibration and Brier score.

## Run it

Needs [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is recommended; 4 GB of memory is enough.

```
uv sync
uv run melpath cohort
uv run --no-project --python 3.12 --with idc-index python scripts/build_mirror_manifest.py
uv run melpath slides
uv run melpath evaluate
uv run melpath attention
uv run melpath cptac
uv run melpath external
uv run pytest
```

Slide extraction can be stopped and resumed. Outputs go to `reports/`.

## Limitations

- 187 patients have a slide labelled primary tumor but RNA from a metastasis. The pattern by hospital suggests
  mislabelled slides. No model uses that label, but no pathologist has reviewed the slides.
- The external slide cohort is small (26 deaths), so it can only detect large effects.
- The external RNA cohort starts its clock at treatment, so it tests transportability only.
- Phikon was pretrained, without labels, on TCGA slides that may include these.
- Research code only. Not for clinical use.

## Layout

`src/melpath/`: `cohort.py` (clinical and RNA database), `slides.py` (slide reading and features),
`cptac.py` (external slide test), `models.py`, `metrics.py`, `evaluate.py`, `figures.py`, `net.py` (HTTP), `cli.py`.
