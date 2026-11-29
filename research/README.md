# Research & Evaluation Scripts

This directory contains the offline training, dataset auditing, ONNX export, and reproducible evaluation scripts for **PCB-AI-Inspector**. Nothing in `research/` is imported by the FastAPI backend or React frontend.

## Setup

Install the research dependencies in a dedicated virtual environment (separate from `backend/requirements.txt`):

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r research/requirements.txt
```

## Key Scripts

| Script | Purpose |
|---|---|
| `evaluate.py` | Reproducible evaluation on `val` or `test` (`configs/pcb_final.yaml`), outputting JSON + CSV in `research/results/` |
| `train_colab_exp2.py` | Experiment 2 controlled fine-tuning script (Colab T4) that produced `models/best.pt` |
| `export_onnx.py` | Exports `models/best.pt` to `models/best.onnx` and verifies parity against PyTorch |
| `analyze_predictions.py` | Validation-split TP/FP/FN error breakdown |
| `evaluate_class_thresholds.py` | Per-class confidence threshold evaluation on validation predictions |
| `audit_splits.py` | Checks board/image leakage across splits |

## Reproducing Test & Validation Metrics

Run from the repository root:

```bash
python research/evaluate.py --split test
python research/evaluate.py --split val
```

See `research/results.md` for recorded baseline numbers and protocol details.
