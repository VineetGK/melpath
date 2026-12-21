# Do H&E slides improve melanoma survival prediction beyond clinical data?

**Not reliably, in this study.** Adding slide features raised the C-index from 0.570 to 0.596 in
cross-validation, but the interval for the gain included zero, and the gain did not carry over to held-out
hospitals or an external cohort. RNA immune and tumor signatures improved prediction within TCGA.

## Main results

416 TCGA patients, 192 deaths, 25 tissue source sites. C-index: 0.5 is chance, 1.0 is perfect ranking.

| Model | Cross-validation (95% CI) | Gain over clinical (95% CI) | Leave-site-out (95% CI) |
|---|---|---|---|
| Clinical | 0.570 (0.528 to 0.611) | reference | 0.598 (0.549 to 0.641) |
| Slide, attention MIL | 0.584 (0.547 to 0.626) | +0.014 (-0.036 to 0.070) | 0.523 (0.477 to 0.579) |
| Slide, mean pooling | 0.571 (0.531 to 0.617) | +0.001 (-0.052 to 0.063) | 0.547 (0.499 to 0.596) |
| **Clinical + slide (primary)** | 0.596 (0.556 to 0.636) | **+0.026 (-0.006 to 0.060)** | 0.547 (0.501 to 0.597) |
| RNA signatures | 0.666 (0.629 to 0.709) | +0.096 (0.047 to 0.152) | 0.659 (0.611 to 0.708) |
| Clinical + RNA | 0.672 (0.634 to 0.713) | +0.102 (0.059 to 0.149) | 0.663 (0.616 to 0.711) |
| Clinical + RNA + slide | 0.668 (0.630 to 0.708) | +0.098 (0.055 to 0.145) | 0.647 (0.600 to 0.695) |

![C-index by model](fig1_discrimination.png)

In leave-site-out testing, clinical + RNA gained +0.064 (0.010 to 0.122) over clinical, while clinical + slide
lost 0.051 (-0.099 to 0.005). The slide model may have learned hospital-specific appearance, but this study does
not prove that.

## External tests

| Test | Patients (deaths) | C-index (95% CI) |
|---|---|---|
| Slide attention MIL, CPTAC-CM | 68 (26) | 0.499 (0.359 to 0.629) |
| Slide mean pooling, CPTAC-CM | 68 (26) | 0.536 (0.399 to 0.665) |
| Age, sex and stage, CPTAC-CM | 68 (26) | 0.632 (0.525 to 0.739) |
| Clinical + slide, CPTAC-CM | 68 (26) | 0.555 (0.433 to 0.678) |
| RNA, DFCI anti-PD-1 cohort | 121 (62) | 0.553 (0.470 to 0.627) |

Neither the slide nor the RNA model was shown to work outside TCGA. Both cohorts are small, and the DFCI cohort
differs in population, treatment and time zero.

## Sensitivity checks

| Patients | Clinical | Clinical + slide | Gain (95% CI) |
|---|---|---|---|
| Slide and RNA labels agree (227, 88 deaths) | 0.532 | 0.549 | +0.018 (-0.049 to 0.090) |
| Metastatic tissue (320, 164 deaths) | 0.564 | 0.589 | +0.025 (-0.011 to 0.064) |

Both agree with the primary result.

## Two-year predictions

Brier score, lower is better: no model 0.239, clinical 0.231, clinical + slide 0.230, clinical + RNA 0.209,
all three 0.211.

![Calibration](fig3_calibration.png)
![Survival by predicted risk](fig2_survival_by_risk.png)

## What the slide model looked at

Four held-out patients, chosen by extreme predicted risk. This is a plausibility check only, and no pathologist
has reviewed it.

![Attention](fig4_attention.png)

## Limitations

- Intervals do not include variation from refitting, so they are somewhat too narrow.
- Comparisons other than the primary one are exploratory and not corrected for multiple testing.
- Up to 256 random patches per patient were used, with no tumor annotation. More patches, tumor-only sampling or
  another encoder might do better; this study tested one fixed design.
- The encoder was pretrained without labels on TCGA slides, which may include these.
- Some slide tissue labels look wrong (see the analysis plan). No model used them.
- Research only. Not for clinical use.

Methods and dated amendments: [analysis plan](../docs/analysis_plan.md). Exact values: `results.json` and
`external_slides.json`.
