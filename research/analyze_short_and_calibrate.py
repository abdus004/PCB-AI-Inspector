"""Short-class error analysis and validation-only threshold calibration.

Strict split hygiene:
  - All error-pattern analysis and threshold selection use ONLY the validation split.
  - Once thresholds are frozen from validation, a single evaluation is run on test.
  - Baseline (0.25 uniform) and calibrated results are saved separately.

Usage (run from repository root):
    python research/analyze_short_and_calibrate.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "research") not in sys.path:
    sys.path.insert(0, str(ROOT / "research"))

from evaluate_class_thresholds import CLASSES, compute_iou, read_gt_boxes, read_pred_boxes  # noqa: E402

VAL_GT = ROOT / "datasets/pcb-yolo-final/labels/val"
VAL_PRED = ROOT / "runs/detect/runs/detect/repro_eval/val_ultralytics/labels"
TEST_GT = ROOT / "datasets/pcb-yolo-final/labels/test"
TEST_PRED = ROOT / "runs/detect/runs/detect/repro_eval/test_ultralytics/labels"
OUT_DIR = ROOT / "research/results"


def load_split(gt_dir: Path, pred_dir: Path) -> list[tuple[str, list[dict], list[dict]]]:
    items = []
    for gt_file in sorted(gt_dir.glob("*.txt")):
        items.append((gt_file.stem, read_gt_boxes(gt_file), read_pred_boxes(pred_dir / gt_file.name)))
    return items


def analyze_short_errors(items: list[tuple[str, list[dict], list[dict]]], conf_thr: float = 0.25, iou_thr: float = 0.50) -> dict:
    """Categorize Short FPs and inspect TP/FP confidence distributions."""
    tp_confs: list[float] = []
    fp_confs: list[float] = []
    fn_count = 0
    fp_reasons = Counter()
    confusion_classes = Counter()
    fp_boards = Counter()

    for stem, gt_boxes, pred_boxes in items:
        board = stem.split("_")[1] if "_" in stem else "unknown"
        short_preds = sorted(
            [p for p in pred_boxes if p["class"] == 3 and p["confidence"] >= conf_thr],
            key=lambda x: x["confidence"],
            reverse=True,
        )
        matched_short_gt: set[int] = set()

        for p in short_preds:
            # 1. Try matching unmatched Short GT
            best_same_iou = 0.0
            best_same_idx = None
            for idx, g in enumerate(gt_boxes):
                if idx in matched_short_gt or g["class"] != 3:
                    continue
                s = compute_iou(p["box"], g["box"])
                if s > best_same_iou:
                    best_same_iou = s
                    best_same_idx = idx

            if best_same_idx is not None and best_same_iou >= iou_thr:
                matched_short_gt.add(best_same_idx)
                tp_confs.append(p["confidence"])
                continue

            # It is a False Positive — classify why
            fp_confs.append(p["confidence"])
            fp_boards[board] += 1

            # Check duplicate against already-matched Short GT
            best_dup_iou = max(
                (compute_iou(p["box"], gt_boxes[idx]["box"]) for idx in matched_short_gt),
                default=0.0,
            )
            # Check class confusion against any non-Short GT
            best_other_iou = 0.0
            best_other_cls = None
            for g in gt_boxes:
                if g["class"] == 3:
                    continue
                s = compute_iou(p["box"], g["box"])
                if s > best_other_iou:
                    best_other_iou = s
                    best_other_cls = g["class"]

            if best_dup_iou >= iou_thr:
                fp_reasons["duplicate_on_matched_short"] += 1
            elif best_same_iou >= 0.10:
                fp_reasons["poor_localization_short_iou_0.10_0.50"] += 1
            elif best_other_iou >= 0.30 and best_other_cls is not None:
                fp_reasons["class_confusion_with_other_defect"] += 1
                confusion_classes[CLASSES[best_other_cls]] += 1
            else:
                fp_reasons["background_false_positive"] += 1

        for idx, g in enumerate(gt_boxes):
            if g["class"] == 3 and idx not in matched_short_gt:
                fn_count += 1

    def _stats(vals: list[float]) -> dict:
        if not vals:
            return {"count": 0}
        arr = np.array(vals)
        return {
            "count": int(arr.size),
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "p25": round(float(np.percentile(arr, 25)), 4),
            "p75": round(float(np.percentile(arr, 75)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
        }

    return {
        "tp_conf_stats": _stats(tp_confs),
        "fp_conf_stats": _stats(fp_confs),
        "fn_count": fn_count,
        "fp_reasons": dict(fp_reasons),
        "fp_class_confusion_breakdown": dict(confusion_classes),
        "fp_by_board": dict(fp_boards),
        "tp_confs": tp_confs,
        "fp_confs": fp_confs,
    }


def eval_thresholds(items: list[tuple[str, list[dict], list[dict]]], thresholds: dict[int, float], iou_thr: float = 0.50) -> dict:
    stats = {c: {"TP": 0, "FP": 0, "FN": 0} for c in CLASSES}
    for _, gt_boxes, pred_boxes in items:
        preds = [p for p in pred_boxes if p["confidence"] >= thresholds[p["class"]]]
        preds.sort(key=lambda x: x["confidence"], reverse=True)
        matched: set[int] = set()
        for p in preds:
            best_iou = 0.0
            best_idx = None
            for idx, g in enumerate(gt_boxes):
                if idx in matched or g["class"] != p["class"]:
                    continue
                s = compute_iou(p["box"], g["box"])
                if s > best_iou:
                    best_iou = s
                    best_idx = idx
            if best_idx is not None and best_iou >= iou_thr:
                matched.add(best_idx)
                stats[p["class"]]["TP"] += 1
            else:
                stats[p["class"]]["FP"] += 1
        for idx, g in enumerate(gt_boxes):
            if idx not in matched:
                stats[g["class"]]["FN"] += 1

    per_class = {}
    for cid, cname in CLASSES.items():
        tp, fp, fn = stats[cid]["TP"], stats[cid]["FP"], stats[cid]["FN"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        per_class[cname] = {
            "threshold": thresholds[cid],
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 6),
            "recall": round(r, 6),
            "f1": round(f1, 6),
        }
    macro_p = sum(v["precision"] for v in per_class.values()) / len(CLASSES)
    macro_r = sum(v["recall"] for v in per_class.values()) / len(CLASSES)
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(CLASSES)
    return {
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "macro_f1": round(macro_f1, 6),
        "per_class": per_class,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    val_items = load_split(VAL_GT, VAL_PRED)
    test_items = load_split(TEST_GT, TEST_PRED)

    # 1. Validation Short error analysis
    val_short = analyze_short_errors(val_items, conf_thr=0.25, iou_thr=0.50)

    # 2. Validation threshold sweep for ALL classes (to pick F1-optimal thresholds on val only)
    sweep_vals = [round(0.15 + 0.05 * i, 2) for i in range(13)]  # 0.15 .. 0.75
    short_sweep_rows = []
    best_thr_per_class = {}
    for cid, cname in CLASSES.items():
        best_f1 = -1.0
        best_t = 0.25
        for t in sweep_vals:
            thrs = {c: 0.25 for c in CLASSES}
            thrs[cid] = t
            res = eval_thresholds(val_items, thrs)
            m = res["per_class"][cname]
            if cid == 3:
                short_sweep_rows.append({
                    "conf_threshold": t,
                    "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                    "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                })
            # Only consider thresholds >= 0.25 for calibration (to avoid lowering floor below baseline)
            if t >= 0.25 and m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_t = t
        best_thr_per_class[cid] = best_t

    # Save Short validation sweep CSV
    with (OUT_DIR / "val_short_threshold_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(short_sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(short_sweep_rows)

    # Plot Short validation PR curve & confidence distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(
        [r["recall"] for r in short_sweep_rows],
        [r["precision"] for r in short_sweep_rows],
        marker="o",
        linewidth=2,
    )
    for r in short_sweep_rows:
        if r["conf_threshold"] in {0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75}:
            ax.annotate(f"{r['conf_threshold']:.2f}", (r["recall"], r["precision"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Recall (Validation)")
    ax.set_ylabel("Precision (Validation)")
    ax.set_title("Short Class Precision-Recall vs. Confidence Threshold (Validation Split)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "short_pr_curve_val.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(val_short["tp_confs"], bins=15, range=(0.25, 1.0), alpha=0.65, label=f"TP (n={len(val_short['tp_confs'])})")
    ax.hist(val_short["fp_confs"], bins=15, range=(0.25, 1.0), alpha=0.65, label=f"FP (n={len(val_short['fp_confs'])})")
    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Count")
    ax.set_title("Short Class Confidence Distribution (Validation Split, conf >= 0.25)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "short_conf_dist_val.png", dpi=150)
    plt.close(fig)

    # 3. Compare Baseline (0.25) vs Validation-Calibrated Thresholds on VAL, then freeze & run ONCE on TEST
    baseline_thrs = {c: 0.25 for c in CLASSES}
    val_baseline = eval_thresholds(val_items, baseline_thrs)
    val_calibrated = eval_thresholds(val_items, best_thr_per_class)

    # Single frozen test evaluation
    test_baseline = eval_thresholds(test_items, baseline_thrs)
    test_calibrated = eval_thresholds(test_items, best_thr_per_class)
    test_short = analyze_short_errors(test_items, conf_thr=0.25, iou_thr=0.50)

    report = {
        "val_short_error_analysis": {k: v for k, v in val_short.items() if k not in {"tp_confs", "fp_confs"}},
        "test_short_error_analysis_diagnostic": {k: v for k, v in test_short.items() if k not in {"tp_confs", "fp_confs"}},
        "frozen_val_calibrated_thresholds": {CLASSES[k]: v for k, v in best_thr_per_class.items()},
        "val_baseline": val_baseline,
        "val_calibrated": val_calibrated,
        "test_baseline": test_baseline,
        "test_calibrated": test_calibrated,
    }
    (OUT_DIR / "short_analysis_and_calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Validation Short Error Analysis (conf>=0.25) ===")
    print("TP conf:", val_short["tp_conf_stats"])
    print("FP conf:", val_short["fp_conf_stats"])
    print("FP reasons:", val_short["fp_reasons"])
    print("FP class confusion:", val_short["fp_class_confusion_breakdown"])
    print("\n=== Frozen Val-Calibrated Thresholds ===")
    print({CLASSES[k]: v for k, v in best_thr_per_class.items()})
    print("\n=== Validation: Baseline vs Calibrated ===")
    print("Baseline:  ", val_baseline["macro_precision"], val_baseline["macro_recall"], val_baseline["macro_f1"])
    print("Calibrated:", val_calibrated["macro_precision"], val_calibrated["macro_recall"], val_calibrated["macro_f1"])
    print("Val Short: ", val_baseline["per_class"]["short"], "->", val_calibrated["per_class"]["short"])
    print("\n=== Test (Frozen): Baseline vs Calibrated ===")
    print("Baseline:  ", test_baseline["macro_precision"], test_baseline["macro_recall"], test_baseline["macro_f1"])
    print("Calibrated:", test_calibrated["macro_precision"], test_calibrated["macro_recall"], test_calibrated["macro_f1"])
    print("Test Short:", test_baseline["per_class"]["short"], "->", test_calibrated["per_class"]["short"])
    print("\n=== Diagnostic Test Short FP Breakdown ===")
    print("TP conf:", test_short["tp_conf_stats"])
    print("FP conf:", test_short["fp_conf_stats"])
    print("FP reasons:", test_short["fp_reasons"])
    print("FP by board:", test_short["fp_by_board"])


if __name__ == "__main__":
    main()
