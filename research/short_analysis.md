# Short-Class Error Analysis & Validation-Only Threshold Calibration

## Summary

On the 2-board test split (`boards 11 & 12`), the `short` defect class exhibits **43.38% precision** (`1,125` false positives, `862` true positives, `42` false negatives) at the default `0.25` confidence threshold, even though its Ultralytics AP@50 is **92.07%**.

By contrast, on the 2-board validation split (`boards 09 & 10`), `short` has **86.99% precision** (`83` FPs, `555` TPs, `73` FNs).

## Validation-Split Error Analysis (`conf >= 0.25`, `IoU >= 0.50`)

- **TP confidence (`n=555`):** mean `0.7302`, median `0.7431`, p10 `0.6820`, p25 `0.7074`
- **FP confidence (`n=83`):** mean `0.5927`, median `0.6428`, p10 `0.3473`, p25 `0.4699`
- **FP breakdown on validation:**
  - Poor localization (`0.10 <= IoU < 0.50` with a `short` GT): **34** (41.0%)
  - Duplicate predictions on an already-matched `short` GT: **24** (28.9%)
  - Background false positives (no GT overlap): **23** (27.7%)
  - Class confusion with another defect (`open_circuit`): **2** (2.4%)

Generated validation plots:
- `research/results/short_pr_curve_val.png`
- `research/results/short_conf_dist_val.png`
- `research/results/val_short_threshold_sweep.csv`

## Why Test Precision Drops to 43.38%

Diagnostic inspection of the frozen test predictions (`conf >= 0.25`) shows:
- **1,088 of 1,125** `short` FPs (96.7%) are **background false positives** on normal copper traces (predominantly board `12` and rotated variants `rotation_90_light` / `rotation_270_light`).
- **37 of 1,125** are poor localization (`0.10 <= IoU < 0.50`).
- **0** are class confusion with other defect types.
- Test `short` FP confidence has mean `0.5604`, median `0.5891`, p75 `0.6600`, p90 `0.6826` (vs. TP median `0.7521`, p10 `0.7201`).

Because the training set contains only **6 physical boards**, closely spaced parallel copper traces on unseen board `12` trigger high-confidence `short` false positives (`0.40–0.68`).

## Validation-Only Threshold Calibration

Sweeping confidence thresholds `[0.15, ..., 0.75]` strictly on **validation** (maximizing per-class F1 with floor `>= 0.25`) yielded:
- `mouse_bite`: `0.30`, `spur`: `0.70`, `missing_hole`: `0.60`, `short`: `0.55`, `open_circuit`: `0.25`, `spurious_copper`: `0.35`.

Evaluating these frozen thresholds ONCE on **test**:

| Scope | Baseline (`0.25`) | Calibrated (val-frozen) | Delta |
|---|---:|---:|---:|
| **Test `short` Precision** | 43.38% | **55.42%** | +12.04 pp |
| **Test `short` Recall** | 95.35% | **95.02%** | -0.33 pp |
| **Test `short` FPs** | 1,125 | **691** | -434 (-38.6%) |
| **Test `short` F1** | 59.63% | **70.01%** | +10.38 pp |
| **Test Macro Precision** | 81.14% | **86.81%** | +5.67 pp |
| **Test Macro Recall** | 96.75% | **93.62%** | -3.13 pp |
| **Test Macro F1** | 87.02% | **89.01%** | +1.99 pp |

## Decision: Preserve Baseline in Production

Although raising `short` to `0.55` cuts test FPs by 38.6% with minimal recall loss, unconstrained F1 calibration also pushed `spur` to `0.70` (dropping `spur` test recall from **96.29%** to **79.34%**, increasing missed spurs from 35 to 195), and `short` still has **691** FPs (`55.42%` precision) at `0.55`.

Therefore, the production backend retains the uniform `0.25` threshold (`CONF_THRESHOLD = 0.25`) to avoid silently dropping recall on other defect classes, and this limitation is documented honestly. Resolving the `short` false positives properly requires **training on a larger variety of PCB boards** and **hard-negative mining on defect-free copper trace crops**.

Machine-readable data: `research/results/short_analysis_and_calibration.json`.
