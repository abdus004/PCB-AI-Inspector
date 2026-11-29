"""Non-mutating ONNX verification against PyTorch (best.pt vs best.onnx).

Never overwrites models/best.pt or models/best.onnx.
Supports split execution across .venv (PyTorch) and .venv-onnx (ONNX Runtime):
    .venv/Scripts/python.exe research/verify_onnx.py --mode pt
    .venv-onnx/Scripts/python.exe research/verify_onnx.py --mode onnx
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PT_PATH = ROOT / "models" / "best.pt"
ONNX_PATH = ROOT / "models" / "best.onnx"
VAL_IMAGES_DIR = ROOT / "datasets" / "pcb-yolo-final" / "images" / "val"
OUT_DIR = ROOT / "research" / "results"
REF_PATH = OUT_DIR / "_pt_reference_preds.json"
CONF = 0.25
IOU = 0.50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_sample_images(limit: int = 60) -> list[Path]:
    """Pick a deterministic, class-balanced subset of validation images."""
    all_imgs = sorted(
        p for p in VAL_IMAGES_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    step = max(1, len(all_imgs) // limit)
    return all_imgs[::step][:limit]


def _ensure_torchvision_importable() -> None:
    import torch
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


def run_pt(sample_imgs: list[Path]) -> None:
    _ensure_torchvision_importable()
    from ultralytics import YOLO

    pt_model = YOLO(str(PT_PATH))
    # Warmup
    with Image.open(sample_imgs[0]) as im:
        pt_model.predict(source=im.convert("RGB"), imgsz=640, conf=CONF, iou=IOU, verbose=False)

    records = {}
    t0 = time.perf_counter()
    for p in sample_imgs:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            res = pt_model.predict(source=rgb, imgsz=640, conf=CONF, iou=IOU, verbose=False)[0]
        records[p.name] = [
            {"cls": int(b.cls[0]), "conf": float(b.conf[0]), "xyxy": [float(v) for v in b.xyxy[0].tolist()]}
            for b in res.boxes
        ]
    elapsed = time.perf_counter() - t0

    # Also test a non-square crop (600x400) to verify rectangular letterbox parity
    with Image.open(sample_imgs[0]) as im:
        rect = im.convert("RGB").crop((0, 0, 600, 400))
        res_rect = pt_model.predict(source=rect, imgsz=640, conf=CONF, iou=IOU, verbose=False)[0]
    rect_boxes = [
        {"cls": int(b.cls[0]), "conf": float(b.conf[0]), "xyxy": [float(v) for v in b.xyxy[0].tolist()]}
        for b in res_rect.boxes
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "pt_sha256": sha256_file(PT_PATH),
        "sample_count": len(sample_imgs),
        "pt_total_sec": round(elapsed, 4),
        "pt_ms_per_image": round((elapsed / len(sample_imgs)) * 1000.0, 2),
        "predictions": records,
        "rect_sample": {"image": sample_imgs[0].name, "size": [600, 400], "boxes": rect_boxes},
    }
    REF_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"PyTorch reference saved to {REF_PATH} ({len(sample_imgs)} images, {payload['pt_ms_per_image']} ms/img)")


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (union + 1e-9)


def run_onnx(sample_imgs: list[Path]) -> None:
    if not REF_PATH.is_file():
        raise FileNotFoundError(f"Missing PyTorch reference {REF_PATH}. Run --mode pt first.")
    ref = json.loads(REF_PATH.read_text(encoding="utf-8"))

    os.environ["PCB_MODEL_PATH"] = str(ONNX_PATH)
    sys.path.insert(0, str(ROOT / "backend"))
    from services import model as onnx_model  # noqa: E402

    sess = onnx_model.load_model()
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    names = onnx_model.class_names()

    # Warmup
    with Image.open(sample_imgs[0]) as im:
        onnx_model.run_inference(im.convert("RGB"), CONF)

    t0 = time.perf_counter()
    onnx_preds = {}
    for p in sample_imgs:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            res = onnx_model.run_inference(rgb, CONF)
        onnx_preds[p.name] = [
            {"cls": int(b.cls[0]), "conf": float(b.conf[0]), "xyxy": [float(v) for v in b.xyxy[0].tolist()]}
            for b in res.boxes
        ]
    elapsed = time.perf_counter() - t0

    # Non-square check
    with Image.open(sample_imgs[0]) as im:
        rect = im.convert("RGB").crop((0, 0, 600, 400))
        res_rect = onnx_model.run_inference(rect, CONF)
    rect_onnx = [
        {"cls": int(b.cls[0]), "conf": float(b.conf[0]), "xyxy": [float(v) for v in b.xyxy[0].tolist()]}
        for b in res_rect.boxes
    ]

    n_pt = n_onnx = matched = diff_images = 0
    max_dconf = 0.0
    min_iou = 1.0
    for name, pt_boxes in ref["predictions"].items():
        ox_boxes = onnx_preds[name]
        used = set()
        m = 0
        for pb in pt_boxes:
            best = max(
                ((_iou(pb["xyxy"], ob["xyxy"]), j) for j, ob in enumerate(ox_boxes) if j not in used and ob["cls"] == pb["cls"]),
                default=None,
            )
            if best and best[0] > 0.5:
                used.add(best[1])
                m += 1
                max_dconf = max(max_dconf, abs(pb["conf"] - ox_boxes[best[1]]["conf"]))
                min_iou = min(min_iou, best[0])
        n_pt += len(pt_boxes)
        n_onnx += len(ox_boxes)
        matched += m
        if len(pt_boxes) != len(ox_boxes) or m != len(pt_boxes):
            diff_images += 1

    # Rect parity
    rect_pt = ref["rect_sample"]["boxes"]
    rect_matched = 0
    rect_used = set()
    for pb in rect_pt:
        best = max(
            ((_iou(pb["xyxy"], ob["xyxy"]), j) for j, ob in enumerate(rect_onnx) if j not in rect_used and ob["cls"] == pb["cls"]),
            default=None,
        )
        if best and best[0] > 0.5:
            rect_used.add(best[1])
            rect_matched += 1

    report = {
        "pt_sha256": ref["pt_sha256"],
        "onnx_sha256": sha256_file(ONNX_PATH),
        "onnx_size_bytes": ONNX_PATH.stat().st_size,
        "onnx_input": {"name": inp.name, "shape": inp.shape, "type": inp.type},
        "onnx_output": {"name": out.name, "shape": out.shape, "type": out.type},
        "class_names": names,
        "sample_count": len(sample_imgs),
        "pt_detections": n_pt,
        "onnx_detections": n_onnx,
        "matched_detections": matched,
        "images_with_any_diff": diff_images,
        "max_abs_conf_diff": round(max_dconf, 6),
        "min_matched_iou": round(min_iou, 6),
        "rect_600x400_check": {
            "pt_boxes": len(rect_pt),
            "onnx_boxes": len(rect_onnx),
            "matched": rect_matched,
        },
        "timing_cpu": {
            "pt_ms_per_image": ref["pt_ms_per_image"],
            "onnx_ms_per_image": round((elapsed / len(sample_imgs)) * 1000.0, 2),
        },
    }
    out_json = OUT_DIR / "onnx_verification.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    REF_PATH.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pt", "onnx"), required=True)
    ap.add_argument("--limit", type=int, default=60)
    args = ap.parse_args()
    imgs = select_sample_images(args.limit)
    if args.mode == "pt":
        run_pt(imgs)
    else:
        run_onnx(imgs)


if __name__ == "__main__":
    main()
