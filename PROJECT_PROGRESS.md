# MoroccoSign AI — Project Progress Tracker

**Last Updated:** 2026-12-21  
**Current Phase:** PHASE 10 — Multi-Model Benchmarking, Automated Deployment & Final Validation (COMPLETE)

---

## Phase Checklist

- [x] **PHASE 1 — Dataset research and feasibility**
- [x] **PHASE 2 — Dataset acquisition and inspection**
- [x] **PHASE 3 — Data preprocessing and visualization**
- [x] **PHASE 4 — CNN architecture and implementation**
- [x] **PHASE 5 — Training and evaluation**
- [x] **PHASE 6 — Backend development**
- [x] **PHASE 7 — Frontend development**
- [x] **PHASE 8 — Integration and testing**
- [x] **PHASE 9 — Academic report and presentation**
- [x] **PHASE 10 — Final validation and defense preparation**

---

## Final Verified Experimental Summary

- **Primary Dataset:** `afyfbadreddine77/moroccan-traffic-signs` (19/19 shards extracted: **13,440** raw boxes across **71** classes).
- **Cleaned Dataset:** **9,104** clean crops across **36** classes (`train`: 7,288 | `val`: 914 | `test`: 902), original splits preserved with zero `image_id` or hash leakage; **35** excluded classes documented in `reports/excluded_classes_report.md`.
- **Main Model:** `MoroccoSignCNN` trained strictly from scratch (`506,948` parameters, `64×64` RGB, BatchNorm, Dropout, AdamW, `ReduceLROnPlateau`, Early Stopping, train-only domain-safe augmentations without horizontal flip).
- **Best Checkpoint:** Epoch 22 (`val_acc = 99.45%`, `val_macro_f1 = 99.27%`) saved at `models/moroccosign_cnn_best.pt`.
- **Held-Out Test Metrics (`n = 902`):**
  - Accuracy: **98.89%** | Top-3 Accuracy: **99.89%**
  - Macro Precision: **98.31%** | Macro Recall: **98.22%** | Macro F1: **98.18%** | Weighted F1: **98.90%**
  - Selective Accuracy (uncertainty gate `conf >= 0.80`, `norm_entropy <= 0.35`): **99.66%** (`96.45%` coverage)
- **External Pure-Moroccan Dashcam Benchmark (`MRSC-V v2.0`, Tangier & Rabat):**
  - Zero-shot accuracy (`n = 406` matched crops): **98.28%** overall | **99.20%** selective (`91.87%` coverage)
  - OOD rejection (`n = 24` unseen classes & `9999_other_sign`): **45.83%** rejected safely (+ **100%** on blank/low-detail inputs)
- **Deliverables Generated:**
  - Multi-Model Comparison Report & Charts: `reports/model_comparison.md`, `reports/model_comparison.json`, `reports/figures/11_model_comparison_metrics.png`, `reports/figures/12_model_comparison_tradeoff.png`, `models/active_model.json` (`MoroccoSignCNN` selected automatically at score `0.9852` over `MobileNetV3-Small` at `0.9665` and `HOG + HSV + RBF SVM` at `0.9037`).
  - Academic PDF Report: `reports/MoroccoSignAI_Academic_Report.pdf`
  - PowerPoint Presentation: `presentation/MoroccoSignAI_Presentation.pptx`
  - Defense Speech & Jury Q&A: `presentation/defense_speech.md`, `presentation/jury_qa.md`
  - Executed Notebooks: `notebooks/01_dataset_exploration.ipynb`, `02_data_preprocessing.ipynb`, `03_model_training.ipynb`
  - Full-Stack Web App: FastAPI (`backend/app.py` with active-model auto-loading, `/api/health`, `/api/model-stats`, `/api/dataset-preview`, `/api/figures/{filename}`) + redesigned editorial React/Vite/Tailwind UI (`frontend/dist/`, `frontend/src/App.jsx`) with **Statistiques & Dataset** tab, 3-model comparison table, evaluation diagrams, Train/Val/Test split bar, and 5/10-row dataset preview table.
  - Tests: `pytest` + live `uvicorn` E2E verification.
