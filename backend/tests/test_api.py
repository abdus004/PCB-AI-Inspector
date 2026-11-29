"""Automated API and ONNX model-pipeline tests for the PCB-AI-Inspector backend.

Run from the repository root (or backend/) using the ONNX Runtime environment:
    .venv-onnx/Scripts/python.exe -m unittest discover -s backend/tests -v
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Isolate storage and SQLite DB in a temporary directory before importing app modules.
_TMP_DIR = tempfile.TemporaryDirectory()
os.environ["PCB_STORAGE_DIR"] = str(Path(_TMP_DIR.name) / "storage")
os.environ["PCB_DB_PATH"] = str(Path(_TMP_DIR.name) / "test_inspections.db")
os.environ["PCB_MODEL_PATH"] = str(REPO_ROOT / "models" / "best.onnx")

import config  # noqa: E402
import main  # noqa: E402
from services import model as model_service  # noqa: E402


def _make_jpeg_bytes(width: int = 600, height: int = 600) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 1] = 80
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _sample_pcb_bytes() -> bytes:
    val_dir = REPO_ROOT / "datasets" / "pcb-yolo-final" / "images" / "val"
    if val_dir.is_dir():
        first = next(val_dir.glob("*.jpg"), None)
        if first is not None:
            return first.read_bytes()
    return _make_jpeg_bytes(600, 600)


class TestModelPipeline(unittest.TestCase):
    def test_letterbox_square_and_rectangular_stride32(self) -> None:
        sq = Image.new("RGB", (600, 600), (114, 114, 114))
        x_sq, r_sq, left_sq, top_sq = model_service._letterbox(sq)
        self.assertEqual(x_sq.shape, (1, 3, 640, 640))
        self.assertAlmostEqual(r_sq, 640 / 600, places=4)
        self.assertEqual((left_sq, top_sq), (0, 0))

        rect = Image.new("RGB", (600, 400), (114, 114, 114))
        x_rect, _, _, _ = model_service._letterbox(rect)
        self.assertEqual(x_rect.shape[0], 1)
        self.assertEqual(x_rect.shape[1], 3)
        self.assertEqual(x_rect.shape[2] % 32, 0)
        self.assertEqual(x_rect.shape[3], 640)
        self.assertLess(x_rect.shape[2], 640)

    def test_nms_suppresses_overlapping_box(self) -> None:
        boxes = np.array([
            [10.0, 10.0, 50.0, 50.0],
            [12.0, 12.0, 49.0, 49.0],
            [200.0, 200.0, 240.0, 240.0],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        keep = model_service._nms(boxes, scores, iou_thr=0.5)
        self.assertEqual(keep, [0, 2])


class TestBackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client_cm = TestClient(main.app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_cm.__exit__(None, None, None)

    def test_health_and_model_info(self) -> None:
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertTrue(r_health.json()["model_loaded"])

        r_info = self.client.get("/model-info")
        self.assertEqual(r_info.status_code, 200)
        data = r_info.json()
        self.assertEqual(data["number_of_classes"], 6)
        self.assertEqual(data["image_size"], 640)
        self.assertEqual(data["confidence_threshold"], 0.25)

    def test_inspect_history_report_and_delete_lifecycle(self) -> None:
        img_bytes = _sample_pcb_bytes()
        r_ins = self.client.post(
            "/inspect",
            files={"file": ("sample_pcb.jpg", img_bytes, "image/jpeg")},
        )
        self.assertEqual(r_ins.status_code, 201)
        payload = r_ins.json()
        insp_id = payload["inspection_id"]
        self.assertRegex(insp_id, r"^PCB-\d{8}-[0-9A-F]{6}$")
        self.assertIn(payload["status"], {"defects_detected", "no_visible_defects_detected", "inconclusive"})

        # List & get
        r_list = self.client.get("/inspections?limit=10&offset=0")
        self.assertEqual(r_list.status_code, 200)
        self.assertTrue(any(i["inspection_id"] == insp_id for i in r_list.json()["items"]))

        r_get = self.client.get(f"/inspections/{insp_id}")
        self.assertEqual(r_get.status_code, 200)

        # Stored images & PDF report
        for suffix, expected_ct in [
            ("original", "image/jpeg"),
            ("annotated", "image/jpeg"),
            ("thumbnail", "image/jpeg"),
        ]:
            r_img = self.client.get(f"/inspections/{insp_id}/{suffix}")
            self.assertEqual(r_img.status_code, 200)
            self.assertEqual(r_img.headers["content-type"], expected_ct)

        r_pdf = self.client.get(f"/inspections/{insp_id}/report")
        self.assertEqual(r_pdf.status_code, 200)
        self.assertEqual(r_pdf.headers["content-type"], "application/pdf")
        self.assertTrue(r_pdf.content.startswith(b"%PDF-"))

        # Delete & verify 404
        r_del = self.client.delete(f"/inspections/{insp_id}")
        self.assertEqual(r_del.status_code, 200)
        self.assertTrue(r_del.json()["deleted"])
        self.assertEqual(self.client.get(f"/inspections/{insp_id}").status_code, 404)

    def test_legacy_predict_endpoints(self) -> None:
        img_bytes = _sample_pcb_bytes()
        r1 = self.client.post("/predict", files={"file": ("board.jpg", img_bytes, "image/jpeg")})
        self.assertEqual(r1.status_code, 200)
        self.assertIn("detections", r1.json())

        r2 = self.client.post("/predict/annotated", files={"file": ("board.jpg", img_bytes, "image/jpeg")})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.headers["content-type"], "image/jpeg")

    def test_validation_and_error_handling(self) -> None:
        # Empty file
        self.assertEqual(
            self.client.post("/inspect", files={"file": ("empty.jpg", b"", "image/jpeg")}).status_code,
            400,
        )
        # Invalid bytes
        self.assertEqual(
            self.client.post("/inspect", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")}).status_code,
            400,
        )
        # Too small (<16x16)
        tiny = _make_jpeg_bytes(8, 8)
        self.assertEqual(
            self.client.post("/inspect", files={"file": ("tiny.jpg", tiny, "image/jpeg")}).status_code,
            400,
        )
        # Oversized (>10 MB)
        too_big = b"\xff\xd8\xff" + b"0" * (config.MAX_UPLOAD_BYTES + 10)
        self.assertEqual(
            self.client.post("/inspect", files={"file": ("big.jpg", too_big, "image/jpeg")}).status_code,
            413,
        )
        # Invalid ID format
        self.assertEqual(self.client.get("/inspections/not-valid-id").status_code, 404)
        self.assertEqual(self.client.get("/inspections/PCB-20260101-AAAAAA").status_code, 404)


if __name__ == "__main__":
    unittest.main()
