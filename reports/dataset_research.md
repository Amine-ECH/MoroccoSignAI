# MoroccoSign AI — Dataset Research & Feasibility Report

**Date:** 2026-12-12  
**Phase:** PHASE 1 — Dataset Research & Feasibility  
**Status:** Complete (Awaiting User Approval for Dataset Selection & Download)

---

## 1. Objective & Task Requirements

MoroccoSign AI requires an **image classification** pipeline capable of recognizing specific **Moroccan traffic signs**, identifying their exact sign name and regulatory category, explaining their meaning in **Arabic and French**, reporting prediction confidence, and safely rejecting unknown or uncertain inputs.

Because this is an academic project using **one main custom Convolutional Neural Network (CNN) trained from scratch** on limited local hardware (CPU-only, no NVIDIA GPU), the selected dataset must satisfy five strict criteria:

1. **Moroccan Relevance:** Reflects signs actually deployed on Moroccan roads (aligned with the Moroccan Highway Code / *Code de la Route*, NARSA standards, and Vienna Convention layouts).
2. **Fine-Grained Class Labels:** Labels must identify *individual sign types* (e.g., `stop`, `yield`, `maximum-speed-limit-60`, `no-entry`, `pedestrians-crossing`), not merely coarse super-categories (`regulatory`, `warning`).
3. **Classification Suitability & Leakage Prevention:** Supports clean cropped sign images (either natively cropped or deterministically croppable from bounding boxes) with strict split separation by source image/drive to prevent data leakage.
4. **Sufficient Sample Volume & Quality:** Enough unoccluded, non-ambiguous samples per class to train a custom CNN from scratch with generalization.
5. **Open License & Accessibility:** Freely downloadable and usable for academic research without unresolved paywalls or missing links.

---

## 2. Investigated Dataset Candidates

All metadata, file trees, class definitions, and URLs below were directly inspected during Phase 1.

| Candidate Dataset | Platform | Images / Crops | Classes | Annotation Format | Label Granularity | Primary Task | Status / License |
|---|---|---:|---:|---|---|---|---|
| **Moroccan Traffic Sign Detection** (`afyfbadreddine77/moroccan-traffic-signs`) | Hugging Face | **9,351** scenes (**13,440** sign boxes) | **71** | Parquet + COCO bbox `[x,y,w,h]` + quality flags | **Individual sign classes** | Detection (croppable for Classification) | **Active & Open** (`CC BY-NC-SA 4.0`) |
| **ASAYAR** (`makallouch/ASAYAR`) | GitHub / VCAR | **1,800+** highway scenes (~14k–20k boxes across sub-tasks) | **13–16** total (only **3** sign categories) | PASCAL VOC XML | **Coarse categories only** (`Guide sign`, `Regulatory sign`, `Warning sign`) | Highway Text & Sign Detection | **Active** (Academic non-commercial; no redistribution) |
| **MRSC-V v2.0/v2.2** (`Zenodo 24592672` open / `24593515` restricted) | Zenodo / GitHub | **2,538** crops (open zip has **dashcam drives** only) | **70** + `other_sign` | Cropped PNGs + CSV metadata | **Individual sign classes** | Pure Moroccan Classification | **Partial Open** (`CC BY 4.0` for dashcams; YouTube crops restricted) |
| **Moroccan Traffic Sign Dataset (YOLO)** (`afyfbadr/moroccan-traffic-sign-dataset` & `afyfbadreddine77/...-dataset`) | Hugging Face | ~2,040–12,869 files (10.5–35.8 GB) | ~40–71 | YOLO `.txt` + images | Individual sign classes | Detection | **Avoid** (Pre-augmented `_aug0/_aug1/_aug2` files present in `test/`) |
| **Moroccan Traffic Sign Recognition Benchmark (MTSRB)** | Roboflow Universe | ~7,200+ (varies by export) | **10** (model snapshot) | YOLO / COCO / VOC | Coarse / limited subset | Detection | **Gated** (Cloudflare web challenge + API key required) |
| **MTS-18** (`ayyoublms/mts-18-the-moroccan-traffic-signs-dataset`) & Kaggle `4240363` | Kaggle | Reported 5,385 | 18 | Unknown | Unknown | Classification / Detection | **Unavailable** (HTTP 404 / 403 on Kaggle) |

---

## 3. Detailed Analysis of Key Candidates

### 3.1 ASAYAR (`makallouch/ASAYAR`) — *Not Suitable as Primary Classifier Dataset*
- **Reference:** M. Akallouch et al., *"ASAYAR: A Dataset for Arabic-Latin Scene Text Localization in Highway Traffic Panels"*, IEEE Transactions on Intelligent Transportation Systems, 2020 (`doi:10.1109/TITS.2020.3029451`).
- **Structure Inspection:** Verified via `README.md`, `Tools/convert2txt.py`, and `Tools/Visualize_data.ipynb`. Annotations are PASCAL VOC XML split into `Traffic signs/`, `Text/Word Level/`, `Text/Line Level/`, and `Directional Symbols/`.
- **Why It Fails Project Requirements:**
  1. **Insufficient Label Granularity:** `ASAYAR_SIGN` only annotates broad sign super-categories (`Regulatory sign`, `Warning sign`, `Guide sign`) alongside text boxes (`Arabic box`, `Latin box`, `Number`) and arrows. A model trained on ASAYAR cannot tell whether a regulatory sign is `Stop`, `Speed Limit 60`, or `No Entry`, making specific Arabic/French rule explanation impossible.
  2. **Highway-Only Domain Bias:** Images were captured exclusively on Moroccan highways (Oujda–Rabat, Tangier–Casablanca) and focus heavily on large bilingual directional gantries rather than urban/rural regulatory and danger signs.
- **Potential Secondary Role:** May be cited in the Academic Report's Related Work and optionally sampled only to inspect Moroccan highway directional panels or unknown-class rejection tests.

### 3.2 `afyfbadreddine77/moroccan-traffic-signs` (Hugging Face) — *Primary Recommended Dataset*
- **Origin & Authorship:** Created in 2025 for a Bachelor's AI capstone at FS Ben M'Sik, Hassan II University of Casablanca (`badrafyf77/moroccan-traffic-sign-detection`), combining:
  - Mapillary Traffic Sign Dataset images filtered strictly to sign classes used in Morocco;
  - Public Kaggle, Roboflow, and GitHub traffic-sign datasets harmonized to a single schema;
  - Frames extracted at 2 fps from public Moroccan YouTube driving videos;
  - Authors' own phone photos taken on Moroccan roads (e.g., Casablanca).
- **Scale & Structure (Verified via Hugging Face API & Dataset Card):**
  - **9,351** unaugmented full-resolution street images: `train` (7,481), `validation` (935), `test` (935) — 80% / 10% / 10% split.
  - **13,440** annotated sign bounding boxes across **71 classes**.
  - **Size on disk:** 19 Parquet shards totaling **8.99 GB** (`8,990,728,392` bytes).
  - **Rich Quality Flags:** Each object includes COCO `bbox` `[x, y, width, height]`, `area`, and boolean flags (`is_occluded`, `is_out_of_frame`, `is_ambiguous`, `is_dummy`, `is_highway`, `is_exterior`, etc.).
- **Suitability for Custom CNN Classification:**
  - Although stored in object-detection format, each bounding box yields a clean, standalone traffic-sign crop (sampled boxes inspected in `train` showed resolutions ranging from ~57×57 px up to ~455×455 px, well suited for resizing to `64×64` or `96×96` RGB).
  - **Zero Data Leakage:** Cropping boxes while preserving the dataset's existing `train` / `validation` / `test` `image_id` partition guarantees that multiple signs from the same street photograph never leak across splits.
  - **Class Imbalance & Filtering Plan:** Some of the 71 classes are rare (e.g., `end-of-buses-only`: 10 boxes, `airport`: 17 boxes) or structurally non-uniform (`Guide_Sign`: 1,534 boxes of diverse text panels). By filtering out `Guide_Sign`, occluded/out-of-frame/ambiguous/dummy boxes, tiny boxes (`< 32 px` min side), and classes below a minimum clean sample threshold (e.g., targeting **25–40 well-represented Moroccan sign classes**, aligned with the dataset authors' 40-class subset), we obtain a balanced, high-signal classification dataset.
- **Important Academic Caveat (Documented Honestly):** Because a substantial portion of base images comes from Mapillary (filtered to Moroccan sign classes) rather than 100% Morocco-captured photos, cross-domain evaluation on real Moroccan road footage is essential.

### 3.3 `MRSC-V v2.0` (`Zenodo 24592672`) — *Recommended Pure-Moroccan Complementary Evaluation Benchmark*
- **Reference:** B. Ait Messaad & S. Motahhir, LSATI Laboratory, Sidi Mohamed Ben Abdellah University, Fez (2026); code at `badraitmessaad-ing/tinyml-moroccan-signs`.
- **Verified Structure:**
  - Full dataset spans 2,538 crops across 12 Moroccan drives (70 Moroccan classes + `other_sign`), dual-annotated with **98.7% agreement (Cohen's κ = 0.987)**.
  - **Open Zip (`MRSC-V_v2.0_public.zip`, 14.96 MB, `CC BY 4.0`):** Contains all annotation CSVs and the **cropped images of the 3 held-out Moroccan dashcam drives** (Tangier dry, Rabat rain, Tangier rain). The YouTube training crops reside in restricted Zenodo record `24593515` (requires manual email request).
- **Why Include It:**
  1. Only **14.96 MB** (CC BY 4.0, immediate open download).
  2. Provides **100% authentic Moroccan road dashcam crops** (including rain and glare) to measure genuine real-world Moroccan generalization of our trained CNN!
  3. Includes real `other_sign` samples to empirically test our **Unknown / Uncertain sign rejection mechanism**.

### 3.4 Datasets Explicitly Rejected
- **`afyfbadr/moroccan-traffic-sign-dataset` & `afyfbadreddine77/moroccan-traffic-sign-dataset`:** Inspection of the Hugging Face file list revealed `_aug0`, `_aug1`, `_aug2` augmented files inside the `test/labels/` folder, introducing severe data-leakage risk and unnecessary 10.5–35.8 GB storage overhead.
- **Kaggle `ayyoublms/mts-18-the-moroccan-traffic-signs-dataset` & `datasets/4240363`:** Both returned HTTP 404 / inaccessible responses during direct verification.
- **Roboflow MTSRB:** Only 10 classes in the visible snapshot and gated behind Cloudflare/API authentication.

---

## 4. Hardware & Computing Environment Audit

Verified directly on the local Windows workstation:

| Resource | Measured Specification | Impact on Project Design |
|---|---|---|
| **CPU** | Intel64 Family 6 Model 142 Stepping 12 (8 logical threads) | Supports PyTorch CPU training for compact custom CNNs at 64×64 or 96×96 resolution. |
| **GPU** | **Intel(R) UHD Graphics 620** (integrated only — **no CUDA GPU**) | Cannot run heavy detectors or large pretrained vision transformers locally; favors a lightweight custom CNN (~0.5M–1.5M params). |
| **System RAM** | **15.75 GB** | Sufficient for streaming/loading cropped sign datasets into memory or PyTorch `DataLoader` (num_workers=0/2). |
| **Free Disk Space** | **66.94 GB** free on `C:` | Can accommodate the 8.99 GB Parquet download temporarily, or better: stream/process shards incrementally and keep only cropped PNGs (~100–200 MB). |
| **Python Runtime** | Anaconda (`C:\Users\amine\anaconda3`, base Python 3.14.6) | Base lacks `torch`, `cv2`, `datasets`, `fastapi`; we will create a dedicated `moroccosign` conda env (Python 3.11/3.12) for PyTorch CPU wheel compatibility. |
| **Node.js** | **v26.13.0** installed | Ready for Vite + React + Tailwind CSS frontend build. |

---

## 5. Recommended Technical Strategy & Feasibility

### Recommended Dataset Selection
1. **Primary Training / Validation / Test Source:** **`afyfbadreddine77/moroccan-traffic-signs`** (CC BY-NC-SA 4.0) converted into a clean, leakage-free cropped image classification dataset:
   - Filter out `is_occluded`, `is_out_of_frame`, `is_ambiguous`, `is_dummy`, boxes `< 32×32 px`, and heterogeneous `Guide_Sign` panels.
   - Select the top well-represented Moroccan sign classes (targeting **~30–40 classes** with sufficient clean instances per class, e.g., ≥ 50–60 clean boxes; exact cutoff determined empirically after Phase 2 inspection).
   - Preserve original `train` / `validation` / `test` splits at the `image_id` level (no cross-split leakage).
   - Stream/download efficiently so disk usage stays minimal.
2. **Pure-Moroccan Cross-Domain Held-Out Benchmark:** **`MRSC-V_v2.0_public.zip`** (14.96 MB, CC BY 4.0) from Zenodo `24592672`:
   - Used strictly as an **external Moroccan dashcam test set** (Tangier & Rabat, dry & rain) and **unknown-sign (`other_sign`) OOD test set** — never used for training.

### Expected Computing Requirements & Feasibility
- **Input Resolution:** `64×64` or `96×96` RGB crops (preserves speed-limit digits and fine arrow symbols while keeping FLOPs low).
- **Custom CNN Architecture (1 Main Model from Scratch):** Compact 4-block VGG/ResNet-style CNN (`Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d` + `AdaptiveAvgPool2d` + `Dropout` + `Linear`) with ~0.5M–1.5M parameters.
- **Estimated CPU Training Time:** On 8 Intel CPU threads, ~6,000–8,000 cropped images at `64×64`–`96×96` with `batch_size=64` require roughly **20–45 seconds per epoch** (~10–25 minutes for 30 epochs with `ReduceLROnPlateau` + Early Stopping). We will also provide a reproducible Colab/Kaggle notebook (`notebooks/03_model_training.ipynb`) as an optional GPU fallback.
- **Uncertainty & Unknown Sign Handling:** Softmax max-probability threshold + prediction entropy (and/or temperature scaling / OOD validation on `MRSC-V` `other_sign` crops + non-sign images) so uncertain uploads return `"Unknown / Uncertain Sign"` rather than false confident labels.
- **Bilingual Knowledge Base (Arabic & French):** Curated JSON mapping from each trained class ID to its official Moroccan Highway Code name, regulatory category (Danger / Prohibition / Mandatory / Priority / Indication), French explanation, and Arabic explanation.

---

## 6. Approval Request Before Phase 2

Before initiating dataset downloads (~9 GB Parquet stream/download for `afyfbadreddine77/moroccan-traffic-signs` + 14.96 MB for `MRSC-V_v2.0_public.zip`) or creating the Python environment, please confirm approval of:
1. Using **`afyfbadreddine77/moroccan-traffic-signs`** (cropped to clean individual sign images, ~30–40 Moroccan classes) as the **primary training/val/test dataset**.
2. Using **`MRSC-V_v2.0_public.zip`** (14.96 MB) as the **pure-Moroccan dashcam & unknown-sign external evaluation set**.
3. Proceeding with **CPU-optimized custom CNN training from scratch** locally (with an optional Colab GPU notebook).
