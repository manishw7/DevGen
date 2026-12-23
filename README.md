# DevGen

**Neuro-Generative Suite for Devanagari Handwritten Text Recognition & Augmentation**

DevGen is a hybrid OCR + generative-augmentation research platform for handwritten Devanagari
documents. A FastAPI backend serves recognition, dataset exploration, evaluation, named-entity
extraction and synthetic handwriting generation; a React dashboard drives all of it.

---

## Table of contents

- [Problem statement](#problem-statement)
- [Main features](#main-features)
- [Technology stack](#technology-stack)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Environment configuration](#environment-configuration)
- [Running the application](#running-the-application)
- [Using the application](#using-the-application)
- [Example workflows](#example-workflows)
- [API documentation](#api-documentation)
- [Testing](#testing)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Problem statement

Handwritten Devanagari is hard to recognise: the *Shirorekha* headline, conjunct glyphs, dependent
vowel signs (*matras*), and large writer-to-writer variation all break traditional
segmentation-first OCR pipelines. Labelled handwriting data is also scarce, which limits
generalisation.

DevGen addresses both sides:

- **Recognition** – route each image to the right model: a lightweight CNN for single characters,
  and a LoRA-fine-tuned TrOCR transformer for words.
- **Augmentation** – generate synthetic handwriting with a StyleGAN-Attention generator (and an
  experimental LDM + ControlNet path) to grow the training set.
- **Downstream extraction** – pull structured fields (dates, citizenship numbers, plot/sheet
  numbers, districts, wards) out of recognised text for administrative documents.

It is aimed at students, researchers and developers working on Indic-script OCR and
low-resource handwriting augmentation.

## Main features

- **Smart image router** – pure OpenCV heuristics (aspect ratio, ink density, connected blobs)
  decide "character" vs "word" in milliseconds, with no ML model.
- **Hybrid recognition** – CNN character classifier (46 Devanagari classes) plus a TrOCR
  encoder-decoder with an optional LoRA adapter, exposed through `/api/v1/recognize`.
- **Recognition + NER in one call** – `/api/v1/recognize/full` returns text, per-token confidence
  and extracted entities.
- **Dataset explorer** – browse the HuggingFace `c3rl/IIIT-INDIC-HW-WORDS-Hindi` splits
  (69,853 train / 12,708 validation / 12,869 test samples) with pagination and random sampling.
- **CER evaluation** – character error rate and edit distance for any prediction/reference pair.
- **Rule-based Nepali NER** – dates (BS/AD), citizenship numbers, land-plot (killa) and sheet
  (paana) numbers, districts, provinces and wards.
- **Generative suite** – StyleGAN-Attention handwriting synthesis and an LDM + ControlNet
  text-to-handwriting path, surfaced in the dashboard.
- **Six-page React dashboard** – Dashboard, OCR Recognition, Dataset Explorer, CER Evaluation,
  NER Extraction, Generative Suite.
- **Deployment scaffolding** – Dockerfiles for backend and frontend plus a `docker-compose.yml`.

## Technology stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| ML | PyTorch, HuggingFace Transformers, PEFT/LoRA, Accelerate |
| Vision / image | OpenCV, Pillow, NumPy |
| Data | HuggingFace Datasets, pandas, PyArrow |
| Generative models | StyleGAN-Attention (custom), Latent Diffusion + ControlNet |
| Frontend | React 19, TypeScript, Vite, React Router, Lucide icons |
| Testing | pytest (23 tests) |
| Packaging | Docker, docker-compose, Nginx |

## Architecture

```
                    ┌─────────────────────────────┐
   handwritten      │  React dashboard (Vite)     │
   image  ─────────►│  /recognize /dataset /ner   │
                    └──────────────┬──────────────┘
                                   │ HTTP (JSON / multipart)
                    ┌──────────────▼──────────────┐
                    │  FastAPI backend            │
                    │                             │
                    │  image_router (OpenCV)      │
                    │      ├── character → CNN    │
                    │      └── word      → TrOCR  │
                    │              (+ LoRA)       │
                    │                             │
                    │  ner_extractor (regex)      │
                    │  dataset_loader (HF)        │
                    │  GAN / LDM generators       │
                    └─────────────────────────────┘
```

The router and the recognition models live in `backend/`; the frontend only talks to the API.

## Project structure

```
DevGen/
├── backend/                 FastAPI app and ML modules
│   ├── main.py              API entry point and all routes
│   ├── trocr_engine.py      TrOCR + LoRA engine, CER metric, model discovery
│   ├── cnn_model.py         Devanagari character classifier
│   ├── image_router.py      character-vs-word routing (OpenCV only)
│   ├── preprocessing.py     denoise / deskew / binarize / normalize
│   ├── ner_extractor.py     Nepali administrative-document NER
│   ├── dataset_loader.py    HuggingFace dataset browsing
│   ├── ldm_engine.py        LDM + ControlNet inference
│   ├── train_*.py           training scripts (CNN, TrOCR-LoRA, GAN)
│   └── requirements.txt
├── frontend/                React + TypeScript dashboard
│   └── src/pages/           Dashboard, Recognize, DatasetExplorer, Evaluate, NERPage, GenerativeSuite
├── tests/                   pytest suite
├── docs/research_paper.md   methodology write-up
├── report.md                full academic project report
├── test_images/             sample handwritten images
├── trocr-devanagari-lora-hf/ LoRA adapter config and standalone inference app
├── DevGen_StyleGAN_Attn.ipynb, DevGen_LDM_ControlNet.ipynb, Kaggle_TrOCR_Training.ipynb
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```

## Prerequisites

| Software | Version used in this audit |
|---|---|
| Python | 3.12 (the Docker image uses 3.11) |
| [uv](https://docs.astral.sh/uv/) | for the virtualenv used here (any standard venv works) |
| Node.js | 20+ (verified on 26) |
| npm | ships with Node |
| Docker (optional) | 29, for `docker-compose.yml` |

An Apple Silicon Mac, an NVIDIA GPU or plain CPU all work; the code picks MPS, CUDA or CPU
automatically.

## Installation

```bash
# 1. Clone
git clone https://github.com/manishw7/DevGen.git
cd DevGen

# 2. Backend environment (Python 3.11/3.12)
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# 3. Frontend
cd frontend
npm ci
cd ..
```

## Environment configuration

The backend reads optional environment variables (all have sensible defaults):

| Variable | Default | Purpose |
|---|---|---|
| `TROCR_BASE_MODEL` | `paudelanil/trocr-devanagari-2` | HuggingFace base model |
| `TROCR_ADAPTER_PATH` | – | Explicit LoRA adapter directory |
| `TROCR_ADAPTER_ROOT` | `trocr-devanagari-lora-hf` | Where adapters/checkpoints are searched |
| `TROCR_DEVICE` | auto (`mps`/`cuda`/`cpu`) | Force a device |
| `TROCR_MAX_LENGTH` | `128` | Decoder max length |
| `DEVGEN_PROJECT_ROOT` | repository root | Where model artifacts are looked up |

The frontend reads `frontend/.env` (copy `frontend/.env.example`):

```
VITE_API_BASE_URL=http://localhost:8000
```

## Running the application

Run the backend **from the repository root** (the package is imported as `backend.main`):

```bash
source .venv/bin/activate
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then in a second terminal:

```bash
cd frontend
npm run dev
```

Open **http://localhost:5173**. The API docs are at **http://localhost:8000/docs**.
Stop both with `Ctrl+C`.

> If port 8000 is taken by another project, run the API on another port (e.g. `--port 8010`) and
> set `VITE_API_BASE_URL=http://127.0.0.1:8010` in `frontend/.env`.

Docker alternative (scaffolding provided; images were not built in this audit):

```bash
docker compose up --build   # frontend on http://localhost, backend on :8000
```

## Using the application

- **Dashboard** – live backend health, model/adapter status and dataset summary.
- **OCR Recognition** – upload a handwritten image; the router classifies it, the right model
  recognises it and confidence scores are shown per token.
- **Dataset Explorer** – page through the IIIT-INDIC handwriting dataset (first request downloads it).
- **CER Evaluation** – compare a prediction against a reference and get CER/edit distance.
- **NER Extraction** – paste Nepali administrative text and extract dates, IDs, districts, wards…
- **Generative Suite** – sample synthetic handwriting from the GAN or the LDM ControlNet path.

## Example workflows

```bash
# Health
curl http://localhost:8000/

# Recognise a word image (multipart)
curl -X POST -F "file=@test_images/IMG_4475.jpg" http://localhost:8000/api/v1/recognize

# Extract entities from administrative text
curl -X POST http://localhost:8000/api/v1/ner \
  -H "Content-Type: application/json" \
  --data-binary '{"text":"काठमाडौं जिल्ला, प्रदेश ३, वडा नं १०, मिति २०७८/०३/१५, नागरिकता 12-34-56-78901"}'

# Character error rate
curl -X POST http://localhost:8000/api/v1/evaluate \
  -H "Content-Type: application/json" \
  --data-binary '{"prediction":"नमस्तो","reference":"नमस्ते"}'
```

A verified recognition response (base model, no LoRA adapter):

```json
{"text":"गति","tokens":["गत","ि"],"confidence_scores":[0.9403,1.0],
 "average_confidence":0.9702,"inference_ms":2129.07,
 "routing":{"type":"word","confidence":0.9,"reason":"wide_with_multiple_blobs"},
 "model_info":{"base_model_name":"paudelanil/trocr-devanagari-2","using_adapter":false,"device":"mps"}}
```

## API documentation

Interactive docs: `/docs` (Swagger) and `/redoc` (OpenAPI JSON at `/openapi.json`, 15 paths).

| Method | Path | Description |
|---|---|---|
| GET | `/` | Health and model summary |
| GET | `/api/v1/model/info` | Base model, adapter discovery, device |
| GET | `/api/v1/dataset/info` | Splits, sizes and columns |
| GET | `/api/v1/dataset/sample` | One sample by split and index |
| GET | `/api/v1/dataset/random` | N random samples |
| GET | `/api/v1/dataset/browse` | Paginated browsing |
| POST | `/api/v1/preprocess` | Denoise/deskew/normalize an upload |
| POST | `/api/v1/recognize` | OCR a handwritten image |
| POST | `/api/v1/recognize/full` | OCR + NER |
| POST | `/api/v1/evaluate` | CER and edit distance |
| POST | `/api/v1/ner` | Entity extraction from text |
| POST | `/api/v1/generate` | GAN handwriting generation |
| GET | `/api/v1/generate/info` | GAN availability and architecture |
| POST | `/api/v1/generate/ldm` | LDM ControlNet generation |
| GET | `/api/v1/generate/ldm/info` | LDM checkpoint info |

## Testing

```bash
source .venv/bin/activate
uv pip install -r requirements-dev.txt
python -m pytest -q      # 23 passed
```

The suite covers NER extraction (including a Devanagari word-boundary regression), the image
router, preprocessing geometry, the CER metric and the LoRA-adapter detection rule.

Frontend:

```bash
cd frontend
npm run build    # tsc + vite build
npm run lint     # eslint (known `any` warnings remain)
```

## Known limitations

- **Model weights are not in the repository.** `.gitignore` excludes `*.pt`, `*.pth`,
  `*.safetensors` and `trocr-devanagari-lora/`. Recognition therefore runs with the base TrOCR
  model unless you add the LoRA adapter and the CNN classifier checkpoint
  (`devanagari-cnn-classifier.pt`) yourself.
- **First recognition request downloads the base model** from HuggingFace and is slow; later ones
  are fast (≈2 s on Apple-Silicon MPS in this audit).
- **Dataset endpoints download the HuggingFace dataset** on first use.
- **GAN/LDM generation needs checkpoints** that are not committed; the endpoints report their
  availability instead of failing silently.
- **Reported metrics** (TrOCR CER 0.1380, CNN accuracy 98.2%) come from the project's research
  documentation; they were not re-measured in this audit.
- **No authentication and CORS is fully open** – this is a local research/demo app, not a
  hardened public service.
- **No screenshots in the README yet** (they could not be captured in the audit environment).
- The frontend lint still reports `no-explicit-any` errors in a few pages.

## Roadmap

- Ship the LoRA adapter and CNN checkpoint with a download script.
- Merge the remaining `any` types so `npm run lint` is clean.
- Add API-level tests with `fastapi.testclient`.
- Add a licence and screenshots.
- Replace the Python flood-fill blob counter in the router with `cv2.connectedComponents` for large images.

## Contributing

Issues and pull requests are welcome. Please run `python -m pytest` and `npm run build` before
opening a pull request, and keep changes focused.

## License

No licence file is included in this repository, so all rights are reserved by the author. If you
intend it to be open source, add one (for example MIT or Apache-2.0).
