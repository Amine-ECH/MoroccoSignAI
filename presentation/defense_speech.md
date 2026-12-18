# MoroccoSign AI — Academic Defense Speech (8–10 Minutes)

**Slide 1 — Title & Motivation**
Good morning, honorable members of the jury. Today I am pleased to present **MoroccoSign AI**, an intelligent system for Moroccan traffic sign recognition and bilingual interpretation in **Arabic and French**.

**Slide 2 — Problem Statement & Objectives**
Road safety on Moroccan highways and urban arteries relies heavily on clear understanding of the *Code de la Route Marocain*. Most open traffic-sign projects rely on German (GTSRB) or generic European benchmarks without bilingual guidance or Moroccan road validation. Our objective was to build a complete, academically rigorous deep-learning system that takes an uploaded or camera-captured sign image, identifies the Moroccan traffic sign, displays its name, regulatory category, and explanation in both **French and Arabic**, reports prediction confidence, and safely flags uncertain or unknown signs.

**Slide 3 — Moroccan Dataset Research & Selection**
In Phase 1, we evaluated multiple Moroccan traffic-sign sources directly rather than assuming suitability. For example, **ASAYAR** (`makallouch/ASAYAR`, IEEE TITS 2020) is an important Moroccan highway benchmark, but inspecting its PASCAL VOC XML annotations revealed that `ASAYAR_SIGN` uses only three broad super-categories (*Guide sign*, *Regulatory sign*, *Warning sign*), making specific rule explanations impossible. We also excluded earlier YOLO exports containing pre-augmented `_aug0/_aug1` files inside test folders to avoid data leakage, as well as unavailable Kaggle links.

We therefore selected **`afyfbadreddine77/moroccan-traffic-signs`** (`CC BY-NC-SA 4.0`, 9,351 unaugmented scenes, 13,440 annotated sign boxes across 71 classes) as our primary training/validation/test source, and **`MRSC-V v2.0`** (`Zenodo 24592672`, `CC BY 4.0`)—comprising authentic Moroccan dashcam crops from Tangier and Rabat plus `other_sign` samples—strictly as an external zero-shot Moroccan road benchmark.

**Slide 4 & 5 — Data Preprocessing, Leakage Prevention & EDA**
Starting from 13,440 extracted crops (with 10% context border padding), we:
1. Excluded 1,534 heterogeneous `Guide_Sign` directional text boards.
2. Removed 1,292 occluded, out-of-frame, ambiguous, or dummy boxes, plus 46 tiny (`< 32 px`) or extreme aspect-ratio (`> 3.0`) slivers.
3. Verified file integrity (0 corrupted) and removed 265 blurry or low-contrast crops (Laplacian variance `< 20.0`).
4. Removed 3 perceptual dHash duplicates while strictly **preserving the original `train`, `validation`, and `test` splits** with zero cross-split `image_id` overlap.
5. Retained **36 well-represented Moroccan sign classes** (`>= 75` clean samples with valid train/val/test support), documenting all **35 excluded classes** and reasons in `reports/excluded_classes_report.md`. This yielded **9,104 standardized crops** (`7,288` train, `914` val, `902` test), normalized strictly using training-split channel statistics.

**Slide 6 & 7 — Custom CNN Architecture & Training**
Respecting our academic constraint to build **one main custom CNN from scratch without pretrained weights** on CPU-only hardware (Intel UHD 620, 8 CPU threads, 16 GB RAM), we designed **`MoroccoSignCNN`** (506,948 trainable parameters): four convolutional blocks (`32 -> 64 -> 128 -> 192` channels) with Batch Normalization, ReLU, MaxPooling, Spatial `Dropout2d`, Global Adaptive Average Pooling, and a regularized classifier head (`Dropout 0.35`).

We trained with smoothed inverse-square-root class weights, `CrossEntropyLoss` (`label_smoothing=0.05`), `AdamW` (`lr=2e-3`), `ReduceLROnPlateau`, and Early Stopping. Crucially, we applied domain-safe data augmentation on the training split **only**, intentionally **excluding horizontal flips** so directional signs (`curve-left`, `one-way-left`, `no-right-turn`) retain their true legal semantics. Best validation performance occurred at **Epoch 22** with **99.45% validation accuracy** and **0.9927 macro-F1**.

**Slide 8, 9 & 10 — Evaluation, Error Analysis & Moroccan Dashcam Transfer**
On the unseen **held-out test split (`n = 902`)**, `MoroccoSignCNN` achieved:
- **98.89% Test Accuracy** (**99.89% Top-3 Accuracy**)
- **98.31% Macro Precision**, **98.22% Macro Recall**, **98.18% Macro-F1**, and **98.90% Weighted-F1**.

Only 10 of 902 test crops were misclassified—primarily dark night speed-limit crops, heavy shadows, or a mislabeled source box. Using thresholds calibrated strictly on the validation set (`confidence >= 0.80` and `normalized_entropy <= 0.35`), **selective test accuracy rises to 99.66%** at **96.45% coverage**.

Furthermore, on the external **`MRSC-V v2.0` Moroccan dashcam benchmark** (`n = 406` matching Tangier/Rabat crops never seen during training), the model achieved **98.28% overall accuracy** and **99.20% selective accuracy**, while rejecting **45.83%** of unseen/OOD Moroccan signs (`9999_other_sign`, `50 km/h`, `Bus Stop`) and **100%** of blank/low-detail inputs.

**Slide 11 & 12 — Full-Stack Web App, Limitations & Conclusion**
Finally, we deployed the trained checkpoint inside a **FastAPI** backend paired with a bilingual Moroccan-inspired **React + Vite + Tailwind CSS** web interface supporting drag-and-drop upload, live camera capture, Arabic RTL and French explanations, confidence/entropy telemetry, and a searchable Moroccan sign catalog.

We transparently note current limitations: the CNN classifies sign crops rather than detecting tiny signs in wide-angle street panoramas, covers 36 well-represented classes, and can still show high softmax confidence on unseen signs sharing circular red geometry—motivating future two-stage detection + open-set energy scoring.

Thank you for your attention. I am ready to answer your questions.
