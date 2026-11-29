# Reproducible Evaluation Results

This document records the clean, reproducible evaluation of the existing **Exp2 Best** YOLO11n checkpoint (`models/best.pt`) on the board-level dataset (`configs/pcb_final.yaml`).

> [!IMPORTANT]
> **Benchmark limitation:** The 2-board test split (boards `11` and `12`, 2,232 images, 5,576 instances) was previously used to compare earlier model versions during development. Treat these numbers as a **development benchmark**, not a completely untouched independent hold-out.

## Provenance & Configuration

- **Checkpoint:** `models/best.pt` (`5,503,834` bytes, SHA-256 `c8338721a4bfd4b9fe2e8e97ef108704f007d6080d2bf81bf96323cc0274f517`)
- **Dataset config:** `configs/pcb_final.yaml` (`datasets/pcb-yolo-final`)
- **Environment:** Python `3.12.10`, PyTorch `2.14.1+cpu`, Ultralytics `8.4.191`, CPU execution
- **Parameters:** `imgsz=640`, `val_conf=0.001`, `val_iou=0.70`, operational matching `conf>=0.25`, `IoU>=0.50` (greedy class-wise matching)
- **Machine-readable outputs:**
  - `research/results/test_evaluation.json`
  - `research/results/test_per_class_metrics.csv`
  - `research/results/val_evaluation.json`
  - `research/results/val_per_class_metrics.csv`

## Original Reported vs. Reproduced Test Metrics (Boards 11 & 12)

| Metric | Previously Reported (README / Config) | Reproduced (Ultralytics `val()`) | Reproduced (Operational `conf>=0.25`) | Notes |
|---|---:|---:|---:|---|
| **mAP@50** | 94.04% | **95.09%** | — | Ultralytics uses continuous PR interpolation vs. original custom 101-pt script |
| **mAP@50–95** | 42.44% | **43.00%** | — | Same protocol difference |
| **Precision** | 80.00% (README) / 87.56% (UI) | **88.07%** | **81.14%** | `87.56%` in UI came from `val()` peak-F1 P; `80.00%` came from `conf>=0.25` macro P |
| **Recall** | 96.83% | **94.50%** | **96.75%** | Matches operational macro recall within 0.08% |
| **Macro F1** | — | — | **87.02%** | Newly measured |

## Reproduced Per-Class Test Metrics (`conf>=0.25`, `IoU>=0.50`)

| Class | Support | TP | FP | FN | Precision | Recall | F1 | Ultralytics AP@50 | Ultralytics AP@50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mouse_bite` | 980 | 945 | 18 | 35 | 98.13% | 96.43% | 97.27% | 98.96% | 50.81% |
| `spur` | 944 | 909 | 243 | 35 | 78.91% | 96.29% | 86.74% | 97.58% | 46.86% |
| `missing_hole` | 1,012 | 975 | 56 | 37 | 94.57% | 96.34% | 95.45% | 92.86% | 33.37% |
| **`short`** | 904 | 862 | **1,125** | 42 | **43.38%** | 95.35% | **59.63%** | 92.07% | 33.64% |
| `open_circuit` | 916 | 898 | 92 | 18 | 90.71% | 98.03% | 94.23% | 98.18% | 48.84% |
| `spurious_copper` | 820 | 804 | 187 | 16 | 81.13% | 98.05% | 88.79% | 90.88% | 44.47% |

## Reproduced Validation Metrics (Boards 09 & 10, 1,628 Images, 3,720 Instances)

- **Ultralytics `val()`:** `mAP@50 = 94.32%`, `mAP@50–95 = 48.14%`, `Precision = 91.48%`, `Recall = 92.82%`
- **Operational (`conf>=0.25`, `IoU>=0.50`):** `Macro Precision = 87.30%`, `Macro Recall = 94.25%`, `Macro F1 = 90.08%`
- On validation, `short` has **86.99% precision** (83 FP, 73 FN), whereas `spur` has **60.40% precision** (411 FP, 29 FN).

## Exact Reproduction Commands

From the repository root:

```bash
python research/evaluate.py --split test
python research/evaluate.py --split val
```
