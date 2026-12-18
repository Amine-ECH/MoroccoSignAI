# MRSC-V: Moroccan Road-Sign Crops from driving Videos (v2.0)

Crops of traffic signs cut from driving videos filmed on Moroccan roads (public YouTube drives and three dashcam drives), labelled with the 70 Morocco-relevant TS-1M classes (plus `9999_other_sign` for signs outside these classes). Made for the paper *Microcontroller traffic-sign classification for Moroccan roads under cross-country domain shift* (B. Ait Messaad, S. Motahhir, LSATI, USMBA Fez). Version 2.0 adds three held-out dashcam drives (two in rain), physical-sign identifiers and a second, independent label for every test crop.

This package contains labels, boxes, statistics and the crop images of the three **dashcam drives** (open, CC BY 4.0); the YouTube crops are in the restricted package.

## Splits

| Split | Role | Crops | In scope | Out of scope | Classes (in scope) |
|---|---|---|---|---|---|
| `train` | training (3 drives) | 868 | 775 | 93 | 44 |
| `dev` | development / model selection (4 drives) | 766 | 696 | 70 | 36 |
| `final_test` | final test, labelled blind, evaluated once (2 drives) | 447 | 423 | 24 | 38 |
| `heldout_tangier` | held-out, own dashcam (dry), labelled blind, evaluated once | 210 | 210 | 0 | 23 |
| `heldout_rain_rabat` | held-out, private dashcam (rain), labelled blind, evaluated once | 105 | 98 | 7 | 13 |
| `heldout_rain_tanger` | held-out, private dashcam (rain), labelled blind, evaluated once | 142 | 142 | 0 | 17 |

Total: 2538 crops from 12 drives. The splits come from **different drives** (no drive is shared between splits).

## Drives

| Split | Drive | Screenshots | In scope | Out of scope |
|---|---|---|---|---|
| dev | fes_1 | 84 | 110 | 4 |
| dev | fes_2 | 161 | 197 | 8 |
| dev | fes_rabat_motorway | 164 | 158 | 20 |
| dev | rabat | 260 | 231 | 37 |
| dev | unknown | 1 | 0 | 1 |
| final_test | fes_ifrane | 136 | 157 | 3 |
| final_test | marrakech | 240 | 266 | 21 |
| heldout_rain_rabat | rabat_rain_dashcam | 84 | 98 | 7 |
| heldout_rain_tanger | tangier_rain_dashcam | 92 | 142 | 0 |
| heldout_tangier | tangier_dashcam | 151 | 210 | 0 |
| train | casa_marrakech_motorway | 144 | 187 | 22 |
| train | casablanca | 60 | 89 | 13 |
| train | midelt_fes | 542 | 499 | 58 |

Video links, channels and conditions: `videos.csv`. Per-class counts: `stats/class_counts.csv`.

## How the crops were made

1. The videos were played in a browser and screenshots were taken by hand whenever a sign was readable; for the final test every visible sign was taken, without selection.
2. Each sign was boxed by hand in `crop_tool.py`, which adds a 10% margin and saves the crop at its real size (no enlarging).
3. Training and development crops were labelled with the model's top-3 guesses shown; the **final test** was labelled in blind mode (no model guess shown) and scored once with frozen models.
4. Labels were checked by the first author; road bump / uneven road (0218 / 0221) are treated as one answer in the paper.
5. The three held-out dashcam drives were captured without selection and labelled blind, like the final test.
6. A second annotator labelled every test crop (1,670) blind to our labels and to model outputs (agreement 98.7%, Cohen's kappa 0.987): column `annotator2_label`. The 21 disagreements were re-inspected and resolved to the label both annotators agreed on: column `corrected_label`. The paper's main results use `class_folder` (labels fixed before scoring) and report `corrected_label` as a sensitivity analysis.

## Files

| File | Content |
|---|---|
| `annotations/all.csv`, `annotations/<split>.csv` | one line per crop (columns below) |
| `classes.csv` | the classes present in the crops (TS-1M id and name) |
| `kaggle_class_map.csv` | Kaggle Moroccan set classes mapped to these classes |
| `videos.csv` | the 12 drives: source (YouTube id and link, or dashcam), reference, split, conditions |
| `stats/class_counts.csv`, `stats/drive_counts.csv` | counts |
| `SHA256SUMS.txt` | hash of every image (checks a received copy) |

Columns of the annotation files:

| Column | Meaning |
|---|---|
| `file` | path of the image in the full package |
| `split` | train / dev / final_test / heldout_tangier / heldout_rain_rabat / heldout_rain_tanger |
| `class_id`, `class_name`, `class_folder` | TS-1M class (9999 = sign outside the 70 classes) |
| `in_scope` | 1 if the sign is one of the 70 classes |
| `speed_limit` | 1 for the 7 speed-limit classes |
| `drive`, `source`, `youtube_id` | source drive; youtube, own_dashcam or private_dashcam |
| `sign_id` | physical-sign identifier (test crops; same drive and class, <= 10 s apart, <= 2 per sign) |
| `annotator2_label` | label given by the second annotator (test crops; cannot_tell if unsure) |
| `corrected_label` | label after re-inspection of the disagreements (test crops) |
| `screenshot_file` | screenshot name (contains the capture date and time) |
| `x0, y0, x1, y1` | box of the sign in the screenshot, in pixels |
| `crop_w`, `crop_h` | size of the saved crop |
| `near_dup_of_eval` | 1 if a training crop is a near-duplicate (dHash, <= 6 bits) of a development crop; these 22 crops were removed before training. Training also compared the crops with the Kaggle test images, which gives the 23 removals reported in the paper (training log). v1.0 of this README wrongly counted final-test near-duplicates here too |
| `near_dup_of_heldout` | 1 if a training crop is within 6 dHash bits of a final-test or held-out dashcam crop (67 crops). These sets were collected after training, so nothing was removed; the close pairs checked by eye are different photos of similar sign designs |
| `original_name`, `sha256` | file name in the original folders, hash of the image |

## Recommended use

- Train on `train` (drop `near_dup_of_eval = 1`), select models on `dev`, and report `final_test` and the three `heldout_*` drives once, per drive.
- Report accuracy on in-scope crops; use out-of-scope crops for unknown-sign rejection.
- Several crops can show the same physical sign (successive screenshots of one drive). For confidence intervals, resample physical signs (`sign_id`), not single crops.

## Limitations

- Daytime only; one development drive and two held-out drives in rain; no night images; temporary roadwork signs only in the development motorway drive.
- Crops are tight boxes drawn by a person, not detector outputs.
- Some classes have very few crops (see `stats/class_counts.csv`).
- Boxes refer to the hand-taken screenshots, not to video frames, so the crops cannot be re-cut automatically from the videos.

## Licence and terms

Labels, boxes, class lists, statistics and the dashcam crop images: CC BY 4.0. The dashcam drives were recorded by the first author and by two private individuals, who gave permission; only sign crops are released, no full frames. The YouTube crops are not included; they are available on reasonable request for research use (restricted record of this dataset). The videos are the property of their authors (`videos.csv`).

## Citation

B. Ait Messaad, S. Motahhir, Microcontroller traffic-sign classification for Moroccan roads under cross-country domain shift, Intelligent Computing (under revision), 2026.

## Contact

Badr Ait Messaad, LSATI Laboratory, Sidi Mohamed Ben Abdellah University, Fez, Morocco, badr.aitmessaad@usmba.ac.ma
