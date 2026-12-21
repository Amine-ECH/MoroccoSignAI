# MoroccoSign AI 🇲🇦

**Intelligent Moroccan Traffic Sign Recognition and Bilingual (Arabic & French) Interpretation System**

MoroccoSign AI is an end-to-end academic computer vision and full-stack web application built to recognize **Moroccan traffic signs**, display their official *Code de la Route* category and meaning in **Arabic and French**, report prediction confidence, and safely reject uncertain or unknown signs.

---

## Key Experimental Results (Actual Verified Metrics)

- **Primary Dataset:** [`afyfbadreddine77/moroccan-traffic-signs`](https://huggingface.co/datasets/afyfbadreddine77/moroccan-traffic-signs) (`CC BY-NC-SA 4.0`, 13,440 annotated boxes across 71 classes)
  - Cleaned & standardized to **9,104 crops** across **36 well-represented classes** (`train`: 7,288 | `val`: 914 | `test`: 902), strictly preserving original split boundaries with zero `image_id` or hash leakage.
  - All 35 excluded classes (`Guide_Sign` directional boards + rare classes `< 75` clean samples) are documented in [`reports/excluded_classes_report.md`](reports/excluded_classes_report.md).
- **Primary Model (Deployed Winner):** `MoroccoSignCNN` (`src/model.py`), a custom 4-block CNN trained strictly **from scratch** on CPU (`506,948` trainable parameters, `64×64` RGB input, BatchNorm, Dropout2d/Dropout, AdamW, `ReduceLROnPlateau`, Early Stopping, domain-safe augmentations without horizontal flipping).
- **3-Model Fair Comparison & Automated Selection (`src/compare_models.py`, `models/active_model.json`):**

| Model | Family | Test Acc | Macro-F1 | Selective Acc | MRSC-V Dashcam | CPU Latency | Score | Deployed |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **MoroccoSignCNN (Scratch)** | Custom 4-Block CNN | **98.89%** | **98.18%** | **99.66%** | **98.28%** | **11.1 ms** | **0.9852** | Yes |
| **MobileNetV3-Small** | Pretrained Transfer CNN | 97.34% | 95.95% | 99.18% | 96.31% | 24.5 ms | 0.9665 | No |
| **HOG + HSV + RBF SVM** | Classical CV + PCA-256 | 92.35% | 89.78% | 95.33% | 86.95% | 75.8 ms | 0.9037 | No |

- **Winning Model Held-Out Test Performance (`MoroccoSignCNN`, `n = 902`):**
  - **Accuracy:** **98.89%** (**99.89%** Top-3 Accuracy)
  - **Macro Precision / Recall / F1:** **98.31%** / **98.22%** / **98.18%**
  - **Weighted F1:** **98.90%**
  - **Selective Accuracy (Uncertainty Gate `conf >= 0.80`, `norm_entropy <= 0.35`):** **99.66%** at **96.45%** coverage
- **External Pure-Moroccan Dashcam Benchmark (`MRSC-V v2.0`, Zenodo `24592672`, Tangier & Rabat):**
  - **Zero-Shot Accuracy (`n = 406` matching crops):** **98.28%** overall / **99.20%** selective accuracy (`91.87%` coverage)
  - **OOD / Unknown Rejection (`n = 24` unseen classes & `9999_other_sign`):** **45.83%** rejected safely (+ **100%** on blank/low-detail inputs)

---

## Project Structure

```text
MoroccoSignAI/
├── data/                    # Raw, interim, and processed data + data/README.md
├── notebooks/               # Executed EDA, preprocessing, and CNN training notebooks
├── src/                     # Core pipeline (download, preprocessing, dataset, model, train, evaluate, predict)
├── models/                  # Trained checkpoint (moroccosign_cnn_best.pt), class_mapping.json, uncertainty_config.json
├── backend/                 # FastAPI inference server (app.py) + bilingual AR/FR sign_catalog.json
├── frontend/                # React + Vite + Tailwind CSS responsive web application
├── reports/                 # Academic PDF report, dataset_research.md, excluded_classes_report.md, figures/
├── presentation/            # PowerPoint presentation (.pptx), defense_speech.md, jury_qa.md
├── tests/                   # Pytest unit & integration tests
├── PROJECT_PROGRESS.md
├── README.md
└── requirements.txt
```

---

## Setup & Reproduction

### 1. Python Environment (`moroccosign`)

```bash
conda create -y -n moroccosign python=3.11 pip
conda activate moroccosign
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Dataset Acquisition, Preprocessing, Training & Evaluation

```bash
# 1. Download MRSC-V public dashcams & extract Hugging Face bounding-box crops
python -m src.download_data

# 2. Clean, filter blur/corruption/duplicates, preserve splits, and generate EDA plots
python -m src.preprocessing

# 3. Train MoroccoSignCNN from scratch
python -m src.train --epochs 24 --batch-size 64 --lr 0.002 --patience 6 --img-size 64

# 4. Evaluate custom CNN on held-out test split + MRSC-V dashcams
python -m src.evaluate

# 5. Train MobileNetV3-Small & HOG+HSV+RBF SVM, compare all 3 models, and deploy winner
python -m src.train_hog_svm
python -m src.train_mobilenet --epochs 14 --batch-size 64 --lr 0.001 --patience 4 --img-size 64
python -m src.compare_models
```

### 3. Run the Web Application (Backend + Frontend)

**Terminal 1 — FastAPI Backend (port 8000):**
```bash
conda activate moroccosign
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Vite Frontend (port 5173, proxies `/api` to `127.0.0.1:8000`):**
```bash
cd frontend
npm install
npm run dev
```
*(Or serve the production build directly from FastAPI at `http://127.0.0.1:8000/` after running `npm run build` in `frontend/`.)*

### 4. Run Tests

```bash
conda activate moroccosign
pytest -v
```
