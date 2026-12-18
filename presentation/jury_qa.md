# MoroccoSign AI — Potential Jury Questions & Answers

### 1. Why did you not use ASAYAR as your main dataset since it is the most famous Moroccan traffic dataset?
**Answer:** We directly inspected ASAYAR's GitHub repository (`makallouch/ASAYAR`), PASCAL VOC XML format, and visualization scripts in Phase 1. While ASAYAR has 1,800+ Moroccan highway scenes, its `ASAYAR_SIGN` subset only labels three broad super-categories (`Guide sign`, `Regulatory sign`, `Warning sign`) alongside text and arrow boxes. It cannot distinguish a `STOP` sign from a `60 km/h` speed limit or `No Entry`, making specific Arabic/French Code de la Route explanation impossible.

### 2. Why did you exclude `Guide_Sign` and 34 other classes?
**Answer:** `Guide_Sign` (1,534 boxes) consists of large rectangular highway directional boards whose Arabic/French city names, route numbers, and arrow layouts vary on every single sign—that is a scene-text OCR problem, not symbolic sign classification. For the 34 rare classes (e.g., `end-of-buses-only`: 10 boxes, `airport`: 17 boxes), retaining classes with fewer than 75 clean crops or fewer than 4 validation/test samples would cause severe overfitting and statistically meaningless per-class metrics. All 35 excluded classes and exact counts are documented in `reports/excluded_classes_report.md`.

### 3. Does `afyfbadreddine77/moroccan-traffic-signs` contain only Moroccan photos? How did you verify Moroccan road generalization?
**Answer:** No—and we document this transparently. The Hugging Face dataset blends Mapillary Traffic Sign Dataset images (filtered strictly to sign classes used in Morocco) with Moroccan YouTube driving frames, phone photos, and public datasets. To verify real-world Moroccan road generalization without leakage, we evaluated our trained model zero-shot on **406 authentic Moroccan dashcam crops from `MRSC-V v2.0`** (Tangier dry, Rabat rain, Tangier rain), achieving **98.28% overall accuracy** and **99.20% selective accuracy**.

### 4. How did you prevent data leakage between training, validation, and testing?
**Answer:** Three layers of protection:
1. We preserved the original dataset's `train / val / test` split boundaries and verified **0 overlapping `image_id`s** across splits (multiple signs cropped from the same street photo always stay in the same split).
2. We ran SHA-256 and perceptual `dHash` deduplication prioritizing `test > val > train`, removing 3 near-duplicates.
3. Channel normalization (`mean`, `std`), class weights, and uncertainty threshold calibration were computed strictly on `train` and `val`—never on `test`.

### 5. Why did you train a custom CNN from scratch instead of fine-tuning ResNet50 or EfficientNet?
**Answer:** Academic requirements explicitly required **one main custom CNN trained from scratch without pretrained weights**, demonstrating mastery of convolutional feature extraction, Batch Normalization, Dropout, regularization, LR scheduling, and Early Stopping. Moreover, our 506,948-parameter `MoroccoSignCNN` runs fast on our CPU-only workstation (~78s/epoch during training, millisecond inference in FastAPI) without overfitting 7,288 training crops.

### 6. Why did you exclude horizontal flipping from your data augmentation pipeline?
**Answer:** Horizontal mirroring changes the legal meaning of directional and curve signs—for example, `curve-left` becomes `curve-right`, `keep-left` becomes `keep-right`, and `no-left-turn` becomes `no-right-turn`. Including horizontal flips would corrupt label semantics. Instead, we used small rotations (`±12°`), affine shift/scale, mild perspective warp, and color/brightness jitter.

### 7. How did you handle class imbalance without artificially duplicating samples?
**Answer:** In accordance with academic constraints, we did **not** oversample or duplicate images on disk. Instead, we used smoothed inverse-square-root class weights computed on the training split inside `CrossEntropyLoss` (with mild `label_smoothing=0.05`) and tracked **Macro-F1** alongside overall accuracy (`98.18%` Macro-F1 on test).

### 8. Why did you choose `64×64` input resolution instead of `32×32` or `224×224`?
**Answer:** On our CPU-only hardware (Intel UHD 620, no CUDA GPU), micro-benchmarking showed `96×96` took ~258s/epoch (>100 min for 24 epochs), whereas `64×64` with 506K parameters and RAM preloading took ~78s/epoch (~34 min total) while retaining double the resolution of GTSRB (`32×32`) to distinguish speed-limit digits (`20`, `30`, `40`, `60`, `80`).

### 9. How does your uncertainty / unknown-sign mechanism work, and what are its limits?
**Answer:** Every prediction computes max softmax probability (`confidence`) and normalized Shannon entropy (`norm_entropy`). Thresholds (`confidence >= 0.80` and `norm_entropy <= 0.35`, plus low-variance blank image checks) were calibrated on the validation split (`100%` val selective accuracy at `95.3%` coverage). On test, selective accuracy improves from `98.89%` to `99.66%`, rejecting 7 of 10 test errors and 45.83% of unseen `MRSC-V` signs. As a limitation, closed-set softmax can still be confident on unseen signs with identical outer geometry (e.g., `50 km/h` speed limit), which could be improved in future work using energy-based OOD scoring or an explicit `other-sign` class.

### 10. What happens if a user uploads a full wide-angle street photo with a tiny distant sign?
**Answer:** Because `MoroccoSignCNN` is an image classifier trained on cropped signs (`>= 32 px` with 10% border context), wide street scenes with tiny signs will likely yield low confidence and trigger the uncertainty warning. A natural future extension is a two-stage pipeline: an object detector (e.g., YOLO) to localize sign bounding boxes, followed by `MoroccoSignCNN` + bilingual Code de la Route interpretation.
