"""Reproducible evaluation pipeline for PCB-AI-Inspector.

Evaluates a trained YOLO checkpoint on the fixed board-level dataset split
without modifying weights, datasets, or labels.

Reports:
  1. Ultralytics standard validation metrics (mAP@50, mAP@50-95, P, R, per-class AP).
  2. Operational greedy-matching metrics at conf=0.25, IoU=0.50 (TP, FP, FN, P, R, F1)
     matching the protocol used in research/evaluate_class_thresholds.py.
  3. Full provenance (model SHA-256, library versions, dataset split, parameters).

Outputs:
  - Machine-readable JSON report
  - Per-class CSV table

Usage (run from repository root):
    python research/evaluate.py
    python research/evaluate.py --split test --weights models/best.pt --data configs/pcb_final.yaml
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import sys
import types
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch


def _ensure_torchvision_importable() -> None:
    """Work around a circular import in torch 2.14.1 when importing torchvision."""
    try:
        import torchvision  # noqa: F401
    except ImportError as exc:
        if "NP_SUPPORTED_MODULES" not in str(exc):
            raise
        dynamo_dir = Path(torch.__file__).parent / "_dynamo"
        pkg = types.ModuleType("torch._dynamo")
        pkg.__path__ = [str(dynamo_dir)]
        sys.modules["torch._dynamo"] = pkg
        spec = importlib.util.spec_from_file_location("torch._dynamo.config", dynamo_dir / "config.py")
        cfg = importlib.util.module_from_spec(spec)
        sys.modules["torch._dynamo.config"] = cfg
        spec.loader.exec_module(cfg)
        pkg.config = cfg
        import torchvision  # noqa: F401


_ensure_torchvision_importable()
import ultralytics
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "research") not in sys.path:
    sys.path.insert(0, str(ROOT / "research"))

from evaluate_class_thresholds import CLASSES, compute_iou, read_gt_boxes, read_pred_boxes  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(cfg["path"])
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    rel_images = Path(cfg[split])
    images_dir = (base / rel_images).resolve()
    # Standard YOLO convention: images/<split> -> labels/<split>
    parts = list(rel_images.parts)
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        labels_dir = (base / Path(*parts)).resolve()
    else:
        labels_dir = (images_dir.parent / "labels").resolve()
    return images_dir, labels_dir


def greedy_match_eval(
    images_dir: Path,
    labels_dir: Path,
    pred_labels_dir: Path,
    conf_threshold: float,
    iou_threshold: float,
) -> tuple[dict[int, dict], dict]:
    """Greedy class-wise matching (highest confidence first), matching README protocol."""
    gt_files = sorted(labels_dir.glob("*.txt"))
    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    stats = {c: {"TP": 0, "FP": 0, "FN": 0} for c in CLASSES}
    total_gt = 0

    for gt_file in gt_files:
        gt_boxes = read_gt_boxes(gt_file)
        total_gt += len(gt_boxes)
        pred_file = pred_labels_dir / gt_file.name
        active_preds = [
            p for p in read_pred_boxes(pred_file)
            if p["confidence"] >= conf_threshold
        ]
        active_preds.sort(key=lambda x: x["confidence"], reverse=True)
        matched_gt: set[int] = set()

        for p in active_preds:
            best_iou = 0.0
            best_idx = None
            for idx, g in enumerate(gt_boxes):
                if idx in matched_gt or g["class"] != p["class"]:
                    continue
                score = compute_iou(p["box"], g["box"])
                if score > best_iou:
                    best_iou = score
                    best_idx = idx
            if best_idx is not None and best_iou >= iou_threshold:
                matched_gt.add(best_idx)
                stats[p["class"]]["TP"] += 1
            else:
                stats[p["class"]]["FP"] += 1

        for idx, g in enumerate(gt_boxes):
            if idx not in matched_gt:
                stats[g["class"]]["FN"] += 1

    per_class = {}
    for cid, cname in CLASSES.items():
        tp = stats[cid]["TP"]
        fp = stats[cid]["FP"]
        fn = stats[cid]["FN"]
        p_val = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_val = (2 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
        per_class[cid] = {
            "class_id": cid,
            "class_name": cname,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": tp + fn,
            "precision": round(p_val, 6),
            "recall": round(r_val, 6),
            "f1": round(f1_val, 6),
        }

    macro_p = sum(v["precision"] for v in per_class.values()) / len(CLASSES)
    macro_r = sum(v["recall"] for v in per_class.values()) / len(CLASSES)
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(CLASSES)
    summary = {
        "image_count": len(image_files),
        "label_file_count": len(gt_files),
        "gt_instance_count": total_gt,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "macro_f1": round(macro_f1, 6),
    }
    return per_class, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible YOLO11n PCB defect evaluation")
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--data", type=Path, default=Path("configs/pcb_final.yaml"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--val-conf", type=float, default=0.001, help="Confidence floor for Ultralytics val()")
    parser.add_argument("--val-iou", type=float, default=0.70, help="NMS IoU for Ultralytics val()")
    parser.add_argument("--op-conf", type=float, default=0.25, help="Operational confidence threshold")
    parser.add_argument("--op-iou", type=float, default=0.50, help="Operational matching IoU threshold")
    parser.add_argument("--pred-iou", type=float, default=0.70, help="NMS IoU during predict() for operational eval")
    parser.add_argument("--out-dir", type=Path, default=Path("research/results"))
    parser.add_argument("--project", type=Path, default=Path("runs/detect/repro_eval"))
    args = parser.parse_args()

    weights_path = args.weights.resolve()
    data_path = args.data.resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")

    images_dir, labels_dir = resolve_split_dirs(data_path, args.split)
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Split directories missing: {images_dir} / {labels_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "0" if torch.cuda.is_available() else "cpu"

    print(f"Loading checkpoint: {weights_path}")
    weights_sha = sha256_file(weights_path)
    model = YOLO(str(weights_path))

    # 1. Ultralytics standard validation on the designated split (mAP@50, mAP@50-95, per-class AP)
    # Also saves conf>=val_conf predictions to <project>/<split>_ultralytics/labels for greedy matching.
    run_name = f"{args.split}_ultralytics"
    print(f"\n[1/2] Running Ultralytics model.val(split={args.split}, imgsz={args.imgsz}, conf={args.val_conf}, iou={args.val_iou})...")
    val_metrics = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        batch=16,
        workers=0,
        conf=args.val_conf,
        iou=args.val_iou,
        device=device,
        project=str(args.project),
        name=run_name,
        exist_ok=True,
        save_txt=True,
        save_conf=True,
        plots=True,
        verbose=True,
    )

    box_metrics = val_metrics.box
    ultra_overall = {
        "precision": round(float(val_metrics.results_dict.get("metrics/precision(B)", 0.0)), 6),
        "recall": round(float(val_metrics.results_dict.get("metrics/recall(B)", 0.0)), 6),
        "map50": round(float(val_metrics.results_dict.get("metrics/mAP50(B)", 0.0)), 6),
        "map50_95": round(float(val_metrics.results_dict.get("metrics/mAP50-95(B)", 0.0)), 6),
    }
    ultra_per_class = {}
    for i, cid in enumerate(box_metrics.ap_class_index):
        cid_int = int(cid)
        ultra_per_class[cid_int] = {
            "precision": round(float(box_metrics.p[i]), 6),
            "recall": round(float(box_metrics.r[i]), 6),
            "f1": round(float(box_metrics.f1[i]), 6),
            "ap50": round(float(box_metrics.ap50[i]), 6),
            "ap50_95": round(float(box_metrics.ap[i]), 6),
        }

    # 2. Operational greedy-matching evaluation at op_conf / op_iou from saved predictions
    pred_labels_dir = (Path(val_metrics.save_dir) / "labels").resolve()
    print(f"\n[2/2] Running operational greedy matching (conf>={args.op_conf}, IoU>={args.op_iou}) on {pred_labels_dir}...")
    op_per_class, op_summary = greedy_match_eval(
        images_dir=images_dir,
        labels_dir=labels_dir,
        pred_labels_dir=pred_labels_dir,
        conf_threshold=args.op_conf,
        iou_threshold=args.op_iou,
    )

    # Merge per-class table
    combined_rows = []
    for cid, cname in CLASSES.items():
        u = ultra_per_class.get(cid, {})
        o = op_per_class[cid]
        combined_rows.append({
            "class_id": cid,
            "class_name": cname,
            "support": o["support"],
            "op_tp": o["tp"],
            "op_fp": o["fp"],
            "op_fn": o["fn"],
            "op_precision": o["precision"],
            "op_recall": o["recall"],
            "op_f1": o["f1"],
            "ultralytics_precision": u.get("precision"),
            "ultralytics_recall": u.get("recall"),
            "ultralytics_ap50": u.get("ap50"),
            "ultralytics_ap50_95": u.get("ap50_95"),
        })

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
        "model": {
            "path": str(args.weights),
            "sha256": weights_sha,
            "size_bytes": weights_path.stat().st_size,
        },
        "dataset": {
            "config": str(args.data),
            "split": args.split,
            "images_dir": str(images_dir),
            "labels_dir": str(labels_dir),
            "image_count": op_summary["image_count"],
            "label_file_count": op_summary["label_file_count"],
            "gt_instance_count": op_summary["gt_instance_count"],
        },
        "configuration": {
            "imgsz": args.imgsz,
            "val_conf": args.val_conf,
            "val_iou": args.val_iou,
            "pred_iou": args.pred_iou,
            "op_conf": args.op_conf,
            "op_iou": args.op_iou,
        },
        "ultralytics_overall": ultra_overall,
        "operational_overall": op_summary,
        "per_class": combined_rows,
    }

    json_path = args.out_dir / f"{args.split}_evaluation.json"
    csv_path = args.out_dir / f"{args.split}_per_class_metrics.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(combined_rows[0].keys()))
        writer.writeheader()
        writer.writerows(combined_rows)

    print("\n=== Ultralytics Standard Metrics ===")
    print(f"  mAP@50:    {ultra_overall['map50']:.4f}")
    print(f"  mAP@50-95: {ultra_overall['map50_95']:.4f}")
    print(f"  Precision: {ultra_overall['precision']:.4f}")
    print(f"  Recall:    {ultra_overall['recall']:.4f}")

    print(f"\n=== Operational Greedy Metrics (conf>={args.op_conf}, IoU>={args.op_iou}) ===")
    print(f"  Macro Precision: {op_summary['macro_precision']:.4f}")
    print(f"  Macro Recall:    {op_summary['macro_recall']:.4f}")
    print(f"  Macro F1:        {op_summary['macro_f1']:.4f}")
    print("\nPer-class operational:")
    for r in combined_rows:
        print(
            f"  {r['class_name']:16s} | P={r['op_precision']:.4f} R={r['op_recall']:.4f} "
            f"F1={r['op_f1']:.4f} | TP={r['op_tp']:4d} FP={r['op_fp']:4d} FN={r['op_fn']:3d} "
            f"| AP50={r['ultralytics_ap50']:.4f} AP50-95={r['ultralytics_ap50_95']:.4f}"
        )
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")


if __name__ == "__main__":
    main()
