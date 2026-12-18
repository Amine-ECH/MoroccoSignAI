# MoroccoSign AI — Dataset Documentation & Download Instructions

This directory stores raw, interim, and processed datasets for **MoroccoSign AI**. Large dataset binaries and image directories are excluded from version control (`.gitignore`) and can be reproduced deterministically using the scripts in `src/`.

---

## 1. Selected Dataset Sources

### Primary Dataset: `afyfbadreddine77/moroccan-traffic-signs` (Hugging Face)
- **Source:** [Hugging Face — Moroccan Traffic Sign Detection](https://huggingface.co/datasets/afyfbadreddine77/moroccan-traffic-signs)
- **License:** `CC BY-NC-SA 4.0` (Non-Commercial, ShareAlike)
- **Original Composition:** 9,351 street-level images (`train`: 7,481, `validation`: 935, `test`: 935) with 13,440 annotated sign bounding boxes across 71 sign classes used on Moroccan roads, compiled from:
  - Mapillary Traffic Sign Dataset filtered to Moroccan road sign classes,
  - Public Kaggle/Roboflow/GitHub datasets,
  - Frames extracted from Moroccan YouTube driving videos,
  - Authors' phone photos in Morocco.
- **How MoroccoSign AI Uses It:** Each valid, unoccluded, non-ambiguous, non-dummy sign bounding box (`min_side >= 32 px`, excluding heterogeneous `Guide_Sign` boards) is cropped into an individual classification sample while strictly preserving the original `image_id` and `train/validation/test` partition to guarantee **zero data leakage**.

### External Pure-Moroccan Evaluation Benchmark: `MRSC-V v2.0` (Zenodo 24592672)
- **Source:** [Zenodo Record 24592672](https://zenodo.org/records/24592672) (`MRSC-V_v2.0_public.zip`, 14.96 MB)
- **Reference:** B. Ait Messaad & S. Motahhir (2026), LSATI Lab, USMBA Fez (`badraitmessaad-ing/tinyml-moroccan-signs`).
- **License:** `CC BY 4.0` (for labels, boxes, statistics, and the 3 held-out dashcam drives).
- **How MoroccoSign AI Uses It:** Strictly for **external cross-domain evaluation** on 100% authentic Moroccan dashcam crops (Tangier dry, Rabat rain, Tangier rain) and **unknown-sign rejection testing** using `9999_other_sign` samples. Never used in training.

---

## 2. Reproducing Data Acquisition & Preprocessing

From the activated `moroccosign` environment:

```bash
# 1. Download & extract datasets into data/raw/ and data/interim/
python src/download_data.py

# 2. Clean, deduplicate, filter classes, split, and generate visualizations
python src/preprocessing.py
```

---

## 3. Citations

```bibtex
@inproceedings{ertler2020mapillary,
  title     = {The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale},
  author    = {Ertler, Christian and Mislej, Jerneja and Ollmann, Tobias and Porzi, Lorenzo and Neuhold, Gerhard and Kuang, Yubin},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2020}
}
```
