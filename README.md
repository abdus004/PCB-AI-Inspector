# PCB-AI-Inspector

AI-assisted printed circuit board (PCB) defect inspection. Upload or capture a PCB image, run a fine-tuned **YOLO11n** detector exported to **ONNX Runtime** through a **FastAPI** backend, review annotated results in a **React** interface, store inspection history in **SQLite**, and download an A4 **PDF** report.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-inference-005CED)](https://onnxruntime.ai/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-4-06B6D4?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)

> [!IMPORTANT]
> **Research / portfolio project.** The model was trained on 6 physical PCB boards and evaluated on a held-out test split of **2 physical boards** (which was also used to compare earlier model versions during development). At the default `0.25` confidence threshold, the **Short** class produces many background false positives (`43.38%` test precision). See [Known limitations](#known-limitations).

- **Live demo (Vercel frontend):** https://pcb-ai-inspector.vercel.app/
- **Deployed API (Render backend):** https://pcb-ai-inspector.onrender.com (`/health` returns `{"status":"healthy","model_loaded":true}`)

*(Note: Free-tier Render instances may experience cold starts or transient connection resets, and require a persistent disk for SQLite/image durability across redeploys. See [Deployment](#deployment).)*

## Contents

- [Overview](#overview)
- [Key features](#key-features)
- [Application preview](#application-preview)
- [System architecture](#system-architecture)
- [Technology stack](#technology-stack)
- [Supported defect classes](#supported-defect-classes)
- [Dataset and board-level split](#dataset-and-board-level-split)
- [Model performance and reproducible evaluation](#model-performance-and-reproducible-evaluation)
- [Short-class error analysis and threshold calibration](#short-class-error-analysis-and-threshold-calibration)
- [ONNX export and parity verification](#onnx-export-and-parity-verification)
- [Installation and local setup](#installation-and-local-setup)
- [Environment variables](#environment-variables)
- [API endpoints](#api-endpoints)
- [Deployment](#deployment)
- [Known limitations](#known-limitations)
- [Future improvements](#future-improvements)

## Overview

PCB-AI-Inspector detects six PCB manufacturing defect types in a single image. On startup, the FastAPI backend loads `models/best.onnx` once into an `onnxruntime.InferenceSession` (no PyTorch or Ultralytics required at runtime), validates each upload by file signature, applies custom letterbox preprocessing and class-aware NumPy NMS, draws annotated bounding boxes, persists the inspection in SQLite, and builds an A4 ReportLab PDF report on demand.

The detector is an assistive decision-support tool: *"No Visible Defect Detected"* never proves a board is defect-free, and all findings should be verified by manual inspection.

## Key features

- **Image input:** drag-and-drop or file picker (JPG, JPEG, PNG, WEBP; up to 10 MB), or device camera capture (browser requires `https://` or `localhost`).
- **Defense-in-depth validation:** checks magic-byte file signature, 10 MB size limit, 12 MP pixel limit (`PCB_MAX_IMAGE_PIXELS`, default `12,000,000`), minimum `16 x 16` dimensions, and full pixel decode with EXIF orientation normalization.
- **Six-class defect detection:** detections at `conf >= 0.25` are reported with bounding boxes and confidence scores; weaker candidates (`0.10 <= conf < 0.25`) trigger an *Inconclusive* status when no strong detections are found.
- **Three-state conclusion:** *Potential Defect Detected*, *Inconclusive* (weak candidates only or shorter side `< 320 px`), or *No Visible Defect Detected*.
- **Results viewer:** side-by-side, original-only, or annotated-only views, 1x–4x zoom, per-detection highlighting, and annotated JPEG download.
- **SQLite history & PDF reports:** browse, reopen, or delete past inspections, and download cached A4 ReportLab PDF reports.

## Application preview

![PCB-AI-Inspector upload and recent inspection history](docs/assets/inspect_history.png)

## System architecture

```mermaid
flowchart LR
    User["User Upload / Camera"] --> FE["React 19 + Vite Frontend"]
    FE -->|"POST /inspect (multipart)"| API["FastAPI Backend"]
    API --> VAL["Image Validation (Pillow)"]
    VAL --> PRE["Letterbox Preprocessing (640, stride 32, pad 114)"]
    PRE --> ORT["ONNX Runtime (models/best.onnx)"]
    ORT --> NMS["YOLO11n Output + Class-Aware NumPy NMS"]
    NMS --> ANN["Annotated JPEG & Thumbnail (Pillow)"]
    ANN --> DB[("SQLite History & Storage")]
    DB -->|"JSON & Image URLs"| FE
    DB -->|"GET /inspections/{id}/report"| PDF["PDF Report (ReportLab)"]
    PDF --> FE
```

## Technology stack

| Layer | Technology | Notes |
|---|---|---|
| **Frontend** | React 19, Vite 8, Tailwind CSS 4, `lucide-react` | SPA with client-side routing (`frontend/vercel.json`) |
| **Backend** | Python 3.12, FastAPI `0.162.5`, Uvicorn `0.54.0` | Pinned in `backend/requirements.txt` |
| **Inference** | ONNX Runtime `1.31.1`, NumPy `2.5.4`, OpenCV Headless `5.0.0.93` | PyTorch-free runtime (`models/best.onnx`) |
| **Imaging & PDF** | Pillow `13.0.0`, ReportLab `5.1.0` | EXIF-safe decoding, annotation, A4 PDF generation |
| **Persistence** | SQLite (`sqlite3` stdlib) + local/volume storage | `backend/inspections.db` & `backend/storage/` |
| **Research / Eval** | Ultralytics `8.4.191`, PyTorch `2.14.1+cpu` | Separate `research/requirements.txt` |

## Supported defect classes

| ID | Model / API Name | UI Display Name | Description |
|---:|---|---|---|
| 0 | `mouse_bite` | Mouse bite | Small, irregular notches bitten out of the board edge or a copper trace. |
| 1 | `spur` | Spur | Unwanted copper spikes protruding from a trace. |
| 2 | `missing_hole` | Missing hole | A drilled hole that should be present but is absent. |
| 3 | `short` | Short | Unintended copper bridging between two conductors. |
| 4 | `open_circuit` | Open circuit | A break in a trace that interrupts the electrical path. |
| 5 | `spurious_copper` | Spurious copper | Leftover copper residue where none belongs. |

## Dataset and board-level split

The dataset (`datasets/pcb-yolo-final`, git-ignored) is built from `reports/board_split_proposal.csv` using a strict **board-level split** so captures of the same physical board never span multiple splits (an earlier random split had near-identical images across splits, documented in `reports/pair_inspection/pairs.csv`):

| Split | Physical Boards | Images | Defect Instances |
|---|---|---:|---:|
| **Train** | 01, 04, 05, 06, 07, 08 (6 boards) | 6,808 | 12,368 |
| **Validation** | 09, 10 (2 boards) | 1,628 | 3,720 |
| **Test** | 11, 12 (2 boards) | 2,232 | 5,576 |
| **Total** | **10 boards** | **10,668** | **21,664** |

- 2,667 original captures × 4 variants (`light`, `l_light`, `rotation_90_light`, `rotation_270_light`), predominantly `600 × 600` px.
- To prepare the dataset locally from raw files, see `research/copy_final_dataset.py` and `configs/pcb_final.yaml`.

## Model performance and reproducible evaluation

Evaluated on `models/best.pt` (SHA-256 `c8338721a4bfd4b9fe2e8e97ef108704f007d6080d2bf81bf96323cc0274f517`, Exp2 Best YOLO11n trained via `research/train_colab_exp2.py`) using `research/evaluate.py` and `configs/pcb_final.yaml` (`imgsz=640`).

### Held-out test split (Boards 11 & 12 — 2,232 images, 5,576 instances)

| Metric | Previously Reported | Reproduced (`research/evaluate.py`) | Evaluation Protocol |
|---|---:|---:|---|
| **mAP@50** | 94.04% | **95.09%** | Ultralytics `val()` (`conf=0.001`, `iou=0.70`) |
| **mAP@50–95** | 42.44% | **43.00%** | Ultralytics `val()` (`conf=0.001`, `iou=0.70`) |
| **Macro Precision** | 80.00% (README) / 87.56% (UI) | **81.14%** (op) / **88.07%** (`val()`) | Operational `conf>=0.25, IoU>=0.50` greedy match |
| **Macro Recall** | 96.83% | **96.75%** (op) / **94.50%** (`val()`) | Operational `conf>=0.25, IoU>=0.50` greedy match |
| **Macro F1** | — | **87.02%** | Operational `conf>=0.25, IoU>=0.50` |

### Reproduced per-class test results (`conf >= 0.25`, `IoU >= 0.50`)

| Class | Support | TP | FP | FN | Precision | Recall | F1 | Ultralytics AP@50 | Ultralytics AP@50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mouse_bite` | 980 | 945 | 18 | 35 | 98.13% | 96.43% | 97.27% | 98.96% | 50.81% |
| `spur` | 944 | 909 | 243 | 35 | 78.91% | 96.29% | 86.74% | 97.58% | 46.86% |
| `missing_hole` | 1,012 | 975 | 56 | 37 | 94.57% | 96.34% | 95.45% | 92.86% | 33.37% |
| **`short`** | 904 | 862 | **1,125** | 42 | **43.38%** | 95.35% | **59.63%** | 92.07% | 33.64% |
| `open_circuit` | 916 | 898 | 92 | 18 | 90.71% | 98.03% | 94.23% | 98.18% | 48.84% |
| `spurious_copper` | 820 | 804 | 187 | 16 | 81.13% | 98.05% | 88.79% | 90.88% | 44.47% |

Reproduce from the repository root:

```bash
python research/evaluate.py --split test
python research/evaluate.py --split val
```

Outputs are written to `research/results/` (`test_evaluation.json`, `test_per_class_metrics.csv`, `val_evaluation.json`, `val_per_class_metrics.csv`) and documented in `research/results.md`.

## Short-class error analysis and threshold calibration

Full report: `research/short_analysis.md` (script: `research/analyze_short_and_calibrate.py`).

| Short PR Curve (Validation) | Short Confidence Distribution (Validation) |
|---|---|
| ![Short PR Curve on Validation](docs/assets/short_pr_curve_val.png) | ![Short Confidence Distribution on Validation](docs/assets/short_conf_dist_val.png) |

- **Why test precision is 43.38% despite 92.07% AP@50:** `1,088` of `1,125` `short` test FPs (`96.7%`) are background false positives on normal copper traces (predominantly unseen board `12` and rotated variants) with confidences mostly between `0.39` and `0.68`.
- **Validation-only threshold calibration:** Selecting F1-optimal thresholds strictly on the validation split (`short=0.55`) and evaluating once on test reduced `short` test FPs from **1,125 to 691 (-38.6%)**, improving `short` precision from **43.38% to 55.42%** and F1 from **59.63% to 70.01%** with minimal recall change (**95.35% → 95.02%**).
- **Why the uniform `0.25` baseline is preserved in production:** Unconstrained per-class F1 tuning also pushed `spur` to `0.70`, dropping `spur` test recall from **96.29% to 79.34%**, and `short` still had 691 FPs at `0.55`. Fixing this properly requires training on more diverse boards and hard-negative mining.

## ONNX export and parity verification

Verified non-destructively via `research/verify_onnx.py` comparing `models/best.pt` (PyTorch `2.14.1+cpu`) against `models/best.onnx` (`11,011,393` bytes, SHA-256 `f9a9f520b9b9e70793a4fe8c623d3bc9e272cbfe898cd2744c8263e559c0318d`) using `backend/services/model.py` on 60 validation images (`conf=0.25`, `IoU=0.50`):

- **Input / Output tensors:** `images` `["batch", 3, "height", "width"]` (`float32`) → `output0` `["batch", 10, "anchors"]` (`4 + 6` classes).
- **Detection parity:** **145 / 145** PyTorch detections matched by ONNX Runtime (`0` images with differences, `max |conf diff| = 2e-6`, `min matched IoU = 0.999994`).
- **Measured CPU latency (60 images):** ONNX Runtime (`PCB_ORT_THREADS=1`, low-memory arena disabled) averaged **200.77 ms/image** vs **96.68 ms/image** for multi-threaded PyTorch — trading ~2× single-thread CPU latency for a much smaller, PyTorch-free deployment footprint.

## Installation and local setup

### Prerequisites

- Python 3.10+ (tested on `3.12.10`)
- Node.js 20.19+ or 22.13+

### 1. Backend (ONNX Runtime)

```bash
git clone https://github.com/abdus004/PCB-AI-Inspector.git
cd PCB-AI-Inspector

python -m venv .venv-onnx
# Windows PowerShell:
.\.venv-onnx\Scripts\Activate.ps1
# macOS / Linux:
source .venv-onnx/bin/activate

pip install -r backend/requirements.txt
cd backend
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Run `uvicorn` from inside `backend/`. Interactive API docs: http://127.0.0.1:8000/docs

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Run `npm run lint` and `npm run build` to verify production builds.

### 3. Automated tests

```bash
# Backend API + ONNX pipeline tests (from repo root; install httpx2 for TestClient)
.\.venv-onnx\Scripts\python.exe -m unittest discover -s backend/tests -v

# Frontend lint & production build
cd frontend && npm run lint && npm run build
```

## Environment variables

| Variable | Component | Default | Purpose |
|---|---|---|---|
| `CORS_ORIGINS` | Backend | `http://localhost:5173,...` | Comma-separated allowed frontend origins |
| `PCB_MODEL_PATH` | Backend | `<repo>/models/best.onnx` | Path to ONNX model weights |
| `PCB_STORAGE_DIR` | Backend | `backend/storage` | Directory for images & cached PDFs |
| `PCB_DB_PATH` | Backend | `backend/inspections.db` | SQLite database file |
| `PCB_MAX_IMAGE_PIXELS` | Backend | `12000000` (12 MP) | Maximum decoded pixel count |
| `PCB_ORT_THREADS` | Backend | `1` | ONNX Runtime intra-op threads |
| `PCB_NMS_IOU` | Backend | `0.5` | NMS IoU threshold |
| `VITE_API_BASE_URL` | Frontend (build time) | `http://127.0.0.1:8000` | Backend API base URL |

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service status |
| `GET` | `/health` | Health check & `model_loaded` flag |
| `GET` | `/model-info` | Model metadata, classes, thresholds & evaluation summary |
| `POST` | `/inspect` | Validate, run ONNX inference once, annotate, save (`201`) |
| `GET` | `/inspections?limit=&offset=` | Paginated inspection history |
| `GET` | `/inspections/{id}` | Retrieve saved inspection |
| `GET` | `/inspections/{id}/original` | Stored original image |
| `GET` | `/inspections/{id}/annotated` | Stored annotated image |
| `GET` | `/inspections/{id}/thumbnail` | Stored thumbnail |
| `GET` | `/inspections/{id}/report` | Download A4 PDF report (cached after first generation) |
| `DELETE` | `/inspections/{id}` | Delete inspection record and stored files |
| `POST` | `/predict` | Legacy stateless JSON prediction |
| `POST` | `/predict/annotated` | Legacy stateless annotated JPEG |

## Deployment

- **Frontend (Vercel):** `frontend/vercel.json` configures SPA rewrites (`/(.*) -> /index.html`) so direct navigation/reloads on `/inspect` and `/results/<id>` work cleanly. Set `VITE_API_BASE_URL` in Vercel environment variables.
- **Backend (Render):** `render.yaml` defines the Python web service (`rootDir: backend`, `uvicorn main:app --host 0.0.0.0 --port $PORT`, `healthCheckPath: /health`, `PCB_MODEL_PATH=../models/best.onnx`).
- **Storage persistence:** On ephemeral free-tier instances, SQLite and uploaded images reset on redeploy. Mount a persistent disk (e.g. `/var/data`) and set `PCB_STORAGE_DIR` and `PCB_DB_PATH` for durable history.

## Known limitations

- **Small board count:** Training used 6 boards, validation used 2, and test used 2; metrics do not generalize to arbitrary PCB layouts, cameras, or lighting.
- **Test-set reuse:** Boards 11 and 12 were previously used to compare earlier model iterations.
- **Short-class false positives:** `43.38%` test precision (`1,125` FPs) at `conf=0.25` due to background copper trace confusion on unseen board layouts.
- **Unauthenticated API:** No user authentication or rate limiting is built in.

## Future improvements

- Expand training data with more physical PCB layouts and hard-negative crops to reduce `short` false positives.
- Add user authentication and object storage (S3/R2) for multi-tenant public deployments.
- Add GitHub Actions CI to run `backend/tests` and `frontend` lint/build on every PR.
