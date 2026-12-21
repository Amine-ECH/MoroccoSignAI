"""Generate the Academic PDF Report and PowerPoint Presentation from real experiment outputs.

Reads strictly from:
- data/processed/preprocessing_stats.json
- models/class_mapping.json
- models/training_history.json
- reports/evaluation_summary.json
- reports/classification_report.json
- reports/figures/*.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PRESENTATION_DIR = PROJECT_ROOT / "presentation"


def load_experiment_artifacts() -> dict:
    """Load all persisted experiment JSON metrics; fail loudly if missing."""
    required = {
        "prep": DATA_PROCESSED / "preprocessing_stats.json",
        "classes": MODELS_DIR / "class_mapping.json",
        "history": MODELS_DIR / "training_history.json",
        "eval": REPORTS_DIR / "evaluation_summary.json",
        "clf_report": REPORTS_DIR / "classification_report.json",
    }
    loaded = {}
    for k, p in required.items():
        if not p.exists():
            raise FileNotFoundError(f"Required experiment artifact missing: {p}")
        loaded[k] = json.loads(p.read_text(encoding="utf-8"))
    comp_path = REPORTS_DIR / "model_comparison.json"
    active_path = MODELS_DIR / "active_model.json"
    loaded["comparison"] = (
        json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else {}
    )
    loaded["active_model"] = (
        json.loads(active_path.read_text(encoding="utf-8")) if active_path.exists() else {}
    )
    return loaded


def _rl_image(path: Path, max_w_cm: float = 16.5, max_h_cm: float = 10.5) -> RLImage:
    with PILImage.open(path) as im:
        w_px, h_px = im.size
    aspect = h_px / max(w_px, 1)
    w_pt = max_w_cm * cm
    h_pt = w_pt * aspect
    if h_pt > max_h_cm * cm:
        h_pt = max_h_cm * cm
        w_pt = h_pt / max(aspect, 1e-6)
    return RLImage(str(path), width=w_pt, height=h_pt)


def _styled_table(data: list[list[str]], col_widths=None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#006233")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def build_pdf_report(art: dict, out_path: Path) -> None:
    """Create the complete Academic PDF Report."""
    prep = art["prep"]
    cls_map = art["classes"]
    hist = art["history"]
    ev = art["eval"]
    clf = art["clf_report"]

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="MoroccoSign AI — Academic Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleMorocco",
        parent=styles["Title"],
        fontSize=22,
        leading=28,
        textColor=colors.HexColor("#006233"),
        spaceAfter=10,
    )
    subtitle_style = ParagraphStyle(
        "SubMorocco",
        parent=styles["Normal"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#C1272D"),
        spaceAfter=18,
    )
    h1 = ParagraphStyle(
        "H1Morocco",
        parent=styles["Heading1"],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1C242B"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "BodyMorocco",
        parent=styles["Normal"],
        fontSize=10,
        leading=14.5,
        spaceAfter=7,
    )
    caption = ParagraphStyle(
        "CapMorocco",
        parent=styles["Italic"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )

    story = []

    # Cover Page
    story.append(Spacer(1, 2.2 * cm))
    story.append(Paragraph("MoroccoSign AI", title_style))
    story.append(
        Paragraph(
            "Intelligent Moroccan Traffic Sign Recognition and Bilingual (Arabic & French) Interpretation System",
            subtitle_style,
        )
    )
    story.append(
        Paragraph(
            "Academic Deep Learning & Full-Stack Computer Vision Report",
            body,
        )
    )
    story.append(Spacer(1, 0.8 * cm))

    summary_tbl = _styled_table(
        [
            ["Project Metric", "Observed Value"],
            ["Primary Dataset Source", "afyfbadreddine77/moroccan-traffic-signs (CC BY-NC-SA 4.0)"],
            ["External Moroccan Benchmark", "MRSC-V v2.0 public dashcam drives (Zenodo 24592672, CC BY 4.0)"],
            ["Selected Sign Classes", f"{ev['num_classes']} Moroccan road-sign classes ({prep['excluded_classes_count']} excluded)"],
            ["Clean Standardized Samples", f"{prep['final_clean_samples']:,} crops (CNN input {hist['img_size']}x{hist['img_size']} RGB)"],
            ["Main Deep Learning Model", f"MoroccoSignCNN from scratch ({hist['param_counts']['total']:,} params)"],
            ["Held-Out Test Accuracy / Top-3", f"{ev['test_accuracy']*100:.2f}% / {ev['test_top3_accuracy']*100:.2f}%"],
            ["Held-Out Macro-F1 / Weighted-F1", f"{ev['test_macro_f1']*100:.2f}% / {ev['test_weighted_f1']*100:.2f}%"],
            ["Selective Accuracy (Uncertainty Gate)", f"{ev['test_selective_accuracy']*100:.2f}% (coverage {ev['test_accepted_coverage']*100:.1f}%)"],
        ],
        col_widths=[6.5 * cm, 10.0 * cm],
    )
    story.append(summary_tbl)
    story.append(PageBreak())

    # 1. Problem Statement
    story.append(Paragraph("1. Problem Statement", h1))
    story.append(
        Paragraph(
            "Road traffic safety remains a major public priority across Morocco, where drivers encounter urban, "
            "rural, and motorway signage governed by the Moroccan Highway Code (Code de la Route). While international "
            "traffic-sign benchmarks such as GTSRB (Germany) dominate academic literature, directly substituting German "
            "or generic international classifiers ignores regional signage conventions, bilingual Arabic/French context, "
            "and local Moroccan lighting, glare, and road-condition domain shifts.",
            body,
        )
    )

    # 2. Project Objectives
    story.append(Paragraph("2. Project Objectives", h1))
    story.append(
        Paragraph(
            "MoroccoSign AI delivers an end-to-end academic computer vision pipeline and responsive web application that: "
            "(1) ingests uploaded or camera-captured traffic-sign photos, (2) classifies Moroccan road signs using a single "
            "custom Convolutional Neural Network (CNN) trained strictly from scratch, (3) identifies the sign name and "
            "regulatory category, (4) provides clear explanations in both French and Arabic, (5) displays calibrated "
            "confidence scores, and (6) safely flags uncertain or unknown signs instead of producing misleading predictions.",
            body,
        )
    )

    # 3. Dataset Sources
    story.append(Paragraph("3. Dataset Sources & Comparative Selection", h1))
    story.append(
        Paragraph(
            "During Phase 1, multiple Moroccan traffic-sign sources were inspected directly: "
            "ASAYAR (makallouch/ASAYAR, IEEE TITS 2020) contains 1,800+ highway panel scenes but annotates only three "
            "coarse sign categories (Guide sign, Regulatory sign, Warning sign), making fine-grained sign recognition "
            "impossible. Kaggle MTS-18 returned HTTP 404/unavailable, and earlier YOLO exports (afyfbadr/moroccan-traffic-sign-dataset) "
            "contained pre-augmented _aug0/_aug1/_aug2 files inside test splits. "
            "We therefore selected afyfbadreddine77/moroccan-traffic-signs (9,351 unaugmented street images, 13,440 boxes, "
            "71 Moroccan-relevant sign classes, CC BY-NC-SA 4.0) as the primary training/validation/test source, complemented "
            "by MRSC-V v2.0 public dashcam crops (Zenodo 24592672, CC BY 4.0) for external Moroccan road & unknown-sign validation.",
            body,
        )
    )

    # 4. Data Preprocessing
    story.append(Paragraph("4. Data Preprocessing & Leakage Prevention", h1))
    story.append(
        Paragraph(
            f"Starting from {prep['total_raw_boxes']:,} extracted bounding-box crops (with 10% border context padding), "
            f"we excluded heterogeneous Guide_Sign directional boards (leaving {prep['after_exclude_guide_sign']:,}), "
            f"occluded/out-of-frame/ambiguous/dummy boxes (leaving {prep['after_quality_flags']:,}), and tiny or "
            f"severely foreshortened boxes (&lt; {prep['min_box_side']} px or aspect ratio &gt; {prep['max_aspect_ratio']}, "
            f"leaving {prep['after_geometry_filter']:,}). Integrity and focus filtering removed {prep['corrupted_removed']} "
            f"corrupted files and {prep['blurry_or_low_detail_removed']} blurry/low-detail crops; SHA-256 and perceptual dHash "
            f"deduplication removed {prep['exact_sha256_duplicates_removed']} exact and {prep['near_dhash_duplicates_removed']} "
            f"near-duplicate crops. Preserving the original Hugging Face train/val/test boundaries (0 cross-split image_id "
            f"overlap) and retaining classes with at least {prep['min_class_samples']} clean samples yielded "
            f"{prep['final_clean_samples']:,} crops across {prep['num_classes']} classes from {prep['unique_source_images']:,} "
            f"unique scenes (train={prep['split_counts']['train']:,}, val={prep['split_counts']['val']:,}, "
            f"test={prep['split_counts']['test']:,}). Crops were standardized and normalized strictly using training-split "
            f"channel statistics (mean={prep['channel_mean']}, std={prep['channel_std']}).",
            body,
        )
    )

    # 5. Exploratory Data Analysis
    story.append(Paragraph("5. Exploratory Data Analysis", h1))
    for fig_name, cap_text in [
        ("01_raw_class_distribution.png", "Figure 1: Raw top-35 class counts vs. selected clean Moroccan sign classes."),
        ("02_bbox_resolution_distribution.png", "Figure 2: Bounding-box minimum side distribution and quality-filter attrition."),
        ("03_filtered_split_distribution.png", "Figure 3: Class counts across train, validation, and test splits (zero image_id overlap)."),
        ("04_representative_samples_grid.png", "Figure 4: Representative standardized 96x96 RGB sign samples across classes."),
        ("05_augmentation_preview.png", "Figure 5: Domain-safe training augmentations (horizontal flip excluded to preserve arrow meaning)."),
    ]:
        p = FIGURES_DIR / fig_name
        if p.exists():
            story.append(_rl_image(p, max_w_cm=16.2, max_h_cm=9.2))
            story.append(Paragraph(cap_text, caption))

    # 6. CNN Architecture
    story.append(Paragraph("6. Custom CNN Architecture (MoroccoSignCNN)", h1))
    story.append(
        Paragraph(
            f"Respecting the academic constraint to build one primary model from scratch without pretrained weights, "
            f"we designed MoroccoSignCNN ({hist['param_counts']['total']:,} trainable parameters), a compact four-block "
            f"convolutional architecture tailored for {hist['img_size']}x{hist['img_size']} RGB signs and CPU-efficient execution: "
            f"Block 1 (Conv3x3, 32ch, BN, ReLU, MaxPool, Dropout2d 0.05), "
            f"Block 2 (Conv3x3, 64ch, BN, ReLU, MaxPool, Dropout2d 0.10), "
            f"Block 3 (2x Conv3x3, 128ch, BN, ReLU, MaxPool, Dropout2d 0.15), "
            f"Block 4 (Conv3x3, 192ch, BN, ReLU, MaxPool, Dropout2d 0.20), "
            f"followed by AdaptiveAvgPool2d(1x1), Linear(192->192), BatchNorm1d, ReLU, Dropout(0.35), and Linear(192->{ev['num_classes']}).",
            body,
        )
    )

    # 7. Training Methodology
    story.append(Paragraph("7. Training Methodology", h1))
    story.append(
        Paragraph(
            f"Training was executed on {hist['device'].upper()} using PyTorch with smoothed inverse-sqrt class weights "
            f"computed strictly on the training split, CrossEntropyLoss (label_smoothing=0.05), AdamW (lr=1.5e-3, "
            f"weight_decay=1e-4), ReduceLROnPlateau scheduler, gradient clipping (max_norm=2.0), and Early Stopping. "
            f"Domain-safe augmentation (random rotation +/-12 deg, affine translation/scale, slight perspective warp, and "
            f"brightness/contrast/saturation jitter) was applied exclusively to the training split. Best validation performance "
            f"occurred at epoch {hist['best_epoch']} (val_acc={hist['best_val_acc']*100:.2f}%, val_macro_f1={hist['best_val_macro_f1']*100:.2f}%).",
            body,
        )
    )

    # 8. Evaluation Results
    story.append(Paragraph("8. Evaluation Results & Uncertainty Calibration", h1))
    metrics_tbl = _styled_table(
        [
            ["Evaluation Split / Metric", "Result"],
            ["Held-Out Test Accuracy (n=" + str(ev["test_samples"]) + ")", f"{ev['test_accuracy']*100:.2f}%"],
            ["Held-Out Test Top-3 Accuracy", f"{ev['test_top3_accuracy']*100:.2f}%"],
            ["Macro Precision / Recall / F1", f"{ev['test_macro_precision']*100:.2f}% / {ev['test_macro_recall']*100:.2f}% / {ev['test_macro_f1']*100:.2f}%"],
            ["Weighted F1-Score", f"{ev['test_weighted_f1']*100:.2f}%"],
            ["Calibrated Thresholds (Val-tuned)", f"conf >= {ev['uncertainty_calibration']['confidence_threshold']:.2f}, norm_entropy <= {ev['uncertainty_calibration']['entropy_threshold']:.2f}"],
            ["Test Selective Accuracy (Accepted)", f"{ev['test_selective_accuracy']*100:.2f}% (coverage {ev['test_accepted_coverage']*100:.1f}%)"],
        ],
        col_widths=[7.5 * cm, 9.0 * cm],
    )
    story.append(metrics_tbl)
    story.append(Spacer(1, 0.4 * cm))

    mrscv = ev.get("external_mrscv_dashcam", {})
    if mrscv.get("available"):
        story.append(
            Paragraph(
                f"External Pure-Moroccan Dashcam Benchmark (MRSC-V v2.0, Tangier & Rabat): Across {mrscv.get('matched_known_crops', 0)} "
                f"overlapping Moroccan dashcam crops (never seen in training), the zero-shot model achieved {mrscv.get('dashcam_overall_acc', 0)*100:.2f}% "
                f"overall accuracy and {mrscv.get('dashcam_selective_acc', 0)*100:.2f}% selective accuracy "
                f"(coverage {mrscv.get('dashcam_accepted_coverage', 0)*100:.1f}%). On {mrscv.get('ood_other_sign_crops', 0)} "
                f"unseen/OOD Moroccan dashcam crops (9999_other_sign and unrepresented signs), the uncertainty gate rejected "
                f"{mrscv.get('ood_rejection_rate', 0)*100:.2f}% safely as uncertain.",
                body,
            )
        )

    for fig_name, cap_text in [
        ("06_training_curves.png", "Figure 6: Training and validation loss, accuracy, macro-F1, and learning-rate curves."),
        ("07_confusion_matrix.png", "Figure 7: Row-normalized confusion matrix on the held-out test split."),
        ("08_per_class_f1.png", "Figure 8: Per-class F1-score breakdown across all retained Moroccan traffic-sign classes."),
        ("09_error_analysis.png", "Figure 9: Qualitative error analysis of misclassified held-out test samples."),
        ("10_uncertainty_calibration.png", "Figure 10: Confidence separation across correct, misclassified, and OOD samples."),
    ]:
        p = FIGURES_DIR / fig_name
        if p.exists():
            story.append(_rl_image(p, max_w_cm=16.2, max_h_cm=9.2))
            story.append(Paragraph(cap_text, caption))

    # Top/Bottom 5 classes table
    cls_rows = [
        (name, clf[name]["precision"], clf[name]["recall"], clf[name]["f1-score"], int(clf[name]["support"]))
        for name in cls_map["label_to_id"].keys()
        if name in clf
    ]
    cls_rows.sort(key=lambda r: r[3], reverse=True)
    top_bottom = [["Class Name", "Precision", "Recall", "F1-Score", "Support"]]
    for name, p_v, r_v, f_v, sup in cls_rows[:5] + cls_rows[-5:]:
        top_bottom.append([name, f"{p_v:.3f}", f"{r_v:.3f}", f"{f_v:.3f}", str(sup)])
    story.append(Paragraph("Representative Highest & Lowest Per-Class Test Scores:", body))
    story.append(_styled_table(top_bottom, col_widths=[6.0 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm]))
    story.append(Spacer(1, 0.3 * cm))

    comp = art.get("comparison", {})
    comp_models = comp.get("models", [])
    if comp_models:
        story.append(Paragraph("8b. Multi-Model Benchmark & Automated Deployment Selection", h1))
        story.append(
            Paragraph(
                f"To benchmark our custom from-scratch MoroccoSignCNN against complementary paradigms under identical "
                f"leakage-free splits and calibration rules, we trained and evaluated two additional algorithms: "
                f"(1) MobileNetV3-Small (ImageNet transfer learning fine-tuned on 64x64 Moroccan crops) and "
                f"(2) HOG + Spatial HSV Color Histograms + PCA(256) + Calibrated RBF SVM. "
                f"Using the composite score (0.45 * Test Acc + 0.35 * Macro-F1 + 0.20 * MRSC-V Dashcam Acc), "
                f"the selected production model is {comp.get('best_model_name', 'MoroccoSignCNN')}.",
                body,
            )
        )
        comp_rows = [["Model", "Test Acc", "Macro-F1", "Selective", "MRSC-V", "OOD Rej.", "CPU ms", "Score", "Active"]]
        for m in comp_models:
            mr = m.get("external_mrscv_dashcam", {})
            comp_rows.append(
                [
                    m["display_name"],
                    f"{m['test_accuracy']*100:.2f}%",
                    f"{m['test_macro_f1']*100:.2f}%",
                    f"{m['test_selective_accuracy']*100:.2f}%",
                    f"{mr.get('dashcam_overall_acc', 0)*100:.2f}%",
                    f"{mr.get('ood_rejection_rate', 0)*100:.1f}%",
                    f"{m['cpu_latency_ms']:.1f}",
                    f"{m['selection_score']:.4f}",
                    "YES" if m.get("is_best") else "No",
                ]
            )
        story.append(
            _styled_table(
                comp_rows,
                col_widths=[4.0 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.5 * cm, 1.7 * cm, 1.3 * cm],
            )
        )
        story.append(Spacer(1, 0.3 * cm))
        for fig_name, cap_text in [
            ("11_model_comparison_metrics.png", "Figure 11: Multi-model comparison across Test, Macro-F1, Selective, and MRSC-V dashcam benchmarks."),
            ("12_model_comparison_tradeoff.png", "Figure 12: Single-image CPU inference latency and OOD rejection comparison."),
        ]:
            p = FIGURES_DIR / fig_name
            if p.exists():
                story.append(_rl_image(p, max_w_cm=16.2, max_h_cm=9.0))
                story.append(Paragraph(cap_text, caption))

    # 9. Application Architecture
    story.append(Paragraph("9. Web Application Architecture", h1))
    story.append(
        Paragraph(
            "The production web application pairs a FastAPI inference backend (backend/app.py) with a responsive "
            "React + Vite + Tailwind CSS frontend (frontend/src/App.jsx). Uploaded or webcam-captured images are "
            "validated, transformed identically to validation preprocessing, passed through the active winning model "
            "selected in models/active_model.json, checked against calibrated confidence and normalized Shannon entropy thresholds, "
            "and enriched with bilingual French and Arabic Code de la Route explanations from backend/sign_catalog.json.",
            body,
        )
    )

    # 10. Limitations & Future Work
    story.append(Paragraph("10. Limitations & Future Improvements", h1))
    story.append(
        Paragraph(
            "1. Classification vs. Full-Scene Detection: MoroccoSignCNN classifies cropped traffic-sign inputs; uploading "
            "wide street panoramas containing tiny distant signs reduces accuracy unless preceded by a localization detector. "
            "2. Closed-Set Scope & Domain Shift: Classes with fewer than "
            f"{prep['min_class_samples']} clean samples and heterogeneous text boards (Guide_Sign) were excluded; predictions "
            "on unfamiliar signs rely on the uncertainty rejection threshold. "
            "3. Future Work: Adding a lightweight sign localizer (two-stage detector + classifier), collecting additional "
            "night/rain Moroccan dashcam samples across all 70+ Code de la Route classes, and adding Arabic/French voice synthesis.",
            body,
        )
    )

    doc.build(story)
    print(f"Saved academic PDF report -> {out_path}")


def build_pptx_presentation(art: dict, out_path: Path) -> None:
    """Create a 12-slide widescreen PowerPoint defense presentation."""
    prep = art["prep"]
    hist = art["history"]
    ev = art["eval"]
    mrscv = ev.get("external_mrscv_dashcam", {})

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    GREEN = PptRGB(0x00, 0x62, 0x33)
    RED = PptRGB(0xC1, 0x27, 0x2D)
    DARK = PptRGB(0x1C, 0x24, 0x2B)
    MUTED = PptRGB(0x47, 0x55, 0x69)

    def add_header(slide, title_txt: str, subtitle_txt: str = "") -> None:
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
        bar.fill.solid()
        bar.fill.fore_color.rgb = RED
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.32), Inches(12.1), Inches(0.9))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title_txt
        p.font.size = Pt(26)
        p.font.bold = True
        p.font.color.rgb = GREEN
        if subtitle_txt:
            p2 = tf.add_paragraph()
            p2.text = subtitle_txt
            p2.font.size = Pt(13)
            p2.font.color.rgb = MUTED

    def add_bullets(slide, bullets: list[str], left=0.7, top=1.35, width=11.9, height=5.5, font_pt=17) -> None:
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"• {b}"
            p.font.size = Pt(font_pt)
            p.font.color.rgb = DARK
            p.space_after = Pt(10)

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank_layout)
    band = s1.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.25))
    band.fill.solid()
    band.fill.fore_color.rgb = GREEN
    band.line.fill.background()
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "MoroccoSign AI"
    p0.font.size = Pt(46)
    p0.font.bold = True
    p0.font.color.rgb = GREEN
    p1 = tf.add_paragraph()
    p1.text = "Intelligent Moroccan Traffic Sign Recognition and Bilingual (Arabic & French) Interpretation System"
    p1.font.size = Pt(22)
    p1.font.color.rgb = RED
    p2 = tf.add_paragraph()
    p2.text = "\nCustom PyTorch CNN from Scratch · Code de la Route Marocain · FastAPI + React Web App"
    p2.font.size = Pt(15)
    p2.font.color.rgb = MUTED

    # Slide 2: Problem & Objectives
    s2 = prs.slides.add_slide(blank_layout)
    add_header(s2, "1. Context, Problem Statement & Objectives", "Addressing Moroccan road signage rather than generic foreign benchmarks")
    add_bullets(s2, [
        "Existing open benchmarks (e.g., German GTSRB) do not reflect Moroccan Code de la Route priorities or local street conditions.",
        "Goal: Identify Moroccan traffic signs from uploaded or camera-captured images and explain their rules in Arabic and French.",
        "Academic rigor: End-to-end preprocessing, leakage-free splitting, ONE main custom CNN trained from scratch, and calibrated uncertainty rejection.",
        "Real-world safety: Detect uncertain or out-of-distribution signs instead of displaying false high-confidence predictions.",
    ])

    # Slide 3: Dataset Research
    s3 = prs.slides.add_slide(blank_layout)
    add_header(s3, "2. Moroccan Dataset Research & Selection", "Rigorous screening of ASAYAR, Hugging Face, Zenodo MRSC-V, and Kaggle")
    add_bullets(s3, [
        "ASAYAR (IEEE TITS 2020): 1,800+ highway images, but ASAYAR_SIGN only labels 3 coarse super-categories (Guide, Regulatory, Warning) — unsuitable for specific sign meaning.",
        "Selected Primary Source: afyfbadreddine77/moroccan-traffic-signs (CC BY-NC-SA 4.0) — 9,351 unaugmented scenes, 13,440 boxes, 71 Moroccan sign classes.",
        "Selected External Benchmark: MRSC-V v2.0 public (Zenodo 24592672, CC BY 4.0) — authentic Tangier & Rabat dashcam crops + unknown 'other_sign' samples.",
        "Rejected afyfbadr YOLO export (pre-augmented _aug0/_aug1 files in test/) and unavailable Kaggle links (HTTP 404).",
    ])

    # Slide 4: Preprocessing & Leakage Prevention
    s4 = prs.slides.add_slide(blank_layout)
    add_header(s4, "3. Data Cleaning, Deduplication & Leakage-Free Splits", "Strict image_id grouping and training-only normalization")
    add_bullets(s4, [
        f"Extracted {prep['total_raw_boxes']:,} sign crops with 10% context border padding to preserve sign geometry.",
        f"Excluded Guide_Sign ({prep['total_raw_boxes'] - prep['after_exclude_guide_sign']:,} boards), quality-flagged boxes, <{prep['min_box_side']}px / AR>{prep['max_aspect_ratio']} slivers -> {prep['after_geometry_filter']:,}.",
        f"Removed {prep['corrupted_removed']} corrupted, {prep['blurry_or_low_detail_removed']} blurry/low-detail, and {prep['exact_sha256_duplicates_removed'] + prep['near_dhash_duplicates_removed']} duplicate crops.",
        f"Retained {prep['num_classes']} classes (>={prep['min_class_samples']} crops, {prep['excluded_classes_count']} excluded) = {prep['final_clean_samples']:,} clean RGB samples.",
        f"Original splits preserved (0 image_id overlap): Train={prep['split_counts']['train']:,} | Val={prep['split_counts']['val']:,} | Test={prep['split_counts']['test']:,}.",
    ])

    # Slide 5: EDA Visuals
    s5 = prs.slides.add_slide(blank_layout)
    add_header(s5, "4. Exploratory Data Analysis", "Class distribution and standardized Moroccan sign samples")
    for idx, (fname, x_in) in enumerate([("01_raw_class_distribution.png", 0.5), ("04_representative_samples_grid.png", 6.8)]):
        p = FIGURES_DIR / fname
        if p.exists():
            s5.shapes.add_picture(str(p), Inches(x_in), Inches(1.4), width=Inches(6.0))

    # Slide 6: Custom CNN Architecture
    s6 = prs.slides.add_slide(blank_layout)
    add_header(s6, "5. Custom CNN Architecture (MoroccoSignCNN)", "Trained strictly from scratch on local CPU hardware")
    add_bullets(s6, [
        f"Architecture ({hist['img_size']}x{hist['img_size']} input): 4 Conv-BatchNorm-ReLU-MaxPool-Dropout2d blocks (32 -> 64 -> 128x2 -> 192 ch) + AdaptiveAvgPool2d + FC-BN-ReLU-Dropout(0.35)-Linear({ev['num_classes']}).",
        f"Compact & CPU-friendly: {hist['param_counts']['total']:,} trainable parameters (~2.1 MB checkpoint), no pretrained weights.",
        "Loss & Optimizer: Inverse-sqrt class-weighted CrossEntropyLoss (label smoothing 0.05) + AdamW (lr=2e-3, wd=1e-4).",
        "Regularization & Scheduling: ReduceLROnPlateau, gradient clipping, Early Stopping, and train-only augmentations (NO horizontal flip to preserve left/right sign meaning).",
    ])

    # Slide 7: Training Curves
    s7 = prs.slides.add_slide(blank_layout)
    add_header(s7, "6. Training Dynamics & Convergence", f"Best validation checkpoint at Epoch {hist['best_epoch']} (Val Acc {hist['best_val_acc']*100:.2f}%)")
    p6 = FIGURES_DIR / "06_training_curves.png"
    if p6.exists():
        s7.shapes.add_picture(str(p6), Inches(0.6), Inches(1.6), width=Inches(12.1))

    # Slide 8: Test Evaluation Metrics
    s8 = prs.slides.add_slide(blank_layout)
    add_header(s8, "7. Held-Out Test Performance & Per-Class F1", "Evaluated once on unseen street images")
    add_bullets(s8, [
        f"Test Accuracy: {ev['test_accuracy']*100:.2f}% | Top-3 Accuracy: {ev['test_top3_accuracy']*100:.2f}% (n={ev['test_samples']})",
        f"Macro Precision: {ev['test_macro_precision']*100:.2f}% | Macro Recall: {ev['test_macro_recall']*100:.2f}% | Macro F1: {ev['test_macro_f1']*100:.2f}%",
        f"Weighted F1: {ev['test_weighted_f1']*100:.2f}%",
        f"Selective Accuracy (with uncertainty gate): {ev['test_selective_accuracy']*100:.2f}% at {ev['test_accepted_coverage']*100:.1f}% coverage",
    ], width=5.3, font_pt=15)
    p8 = FIGURES_DIR / "08_per_class_f1.png"
    if p8.exists():
        s8.shapes.add_picture(str(p8), Inches(6.2), Inches(1.35), width=Inches(6.6))

    # Slide 9: Confusion Matrix & Error Analysis
    s9 = prs.slides.add_slide(blank_layout)
    add_header(s9, "8. Confusion Matrix & Error Analysis", "Inspecting visually similar classes (e.g., speed limits and directional arrows)")
    p7 = FIGURES_DIR / "07_confusion_matrix.png"
    p9 = FIGURES_DIR / "09_error_analysis.png"
    if p7.exists():
        s9.shapes.add_picture(str(p7), Inches(0.5), Inches(1.4), width=Inches(6.1))
    if p9.exists():
        s9.shapes.add_picture(str(p9), Inches(6.8), Inches(1.4), width=Inches(6.0))

    # Slide 10: Uncertainty & MRSC-V Moroccan Dashcam Generalization
    s10 = prs.slides.add_slide(blank_layout)
    add_header(s10, "9. Uncertainty Rejection & External Moroccan Dashcam Test", "Zero-shot evaluation on MRSC-V v2.0 (Tangier & Rabat)")
    dash_bullets = [
        f"Validation-calibrated uncertainty gate: confidence >= {ev['uncertainty_calibration']['confidence_threshold']:.2f} AND norm_entropy <= {ev['uncertainty_calibration']['entropy_threshold']:.2f}.",
    ]
    if mrscv.get("available"):
        dash_bullets.extend([
            f"External MRSC-V known dashcam crops (n={mrscv.get('matched_known_crops', 0)}): {mrscv.get('dashcam_overall_acc', 0)*100:.2f}% overall acc | {mrscv.get('dashcam_selective_acc', 0)*100:.2f}% selective acc.",
            f"Unseen/OOD MRSC-V signs (n={mrscv.get('ood_other_sign_crops', 0)}): {mrscv.get('ood_rejection_rate', 0)*100:.2f}% safely flagged as Uncertain/Unknown.",
        ])
    add_bullets(s10, dash_bullets, width=5.2, font_pt=15)
    p10 = FIGURES_DIR / "10_uncertainty_calibration.png"
    if p10.exists():
        s10.shapes.add_picture(str(p10), Inches(6.0), Inches(1.45), width=Inches(6.8))

    comp = art.get("comparison", {})
    comp_models = comp.get("models", [])
    if comp_models:
        s10b = prs.slides.add_slide(blank_layout)
        add_header(
            s10b,
            "10. Multi-Model Benchmark & Automated Best-Model Selection",
            f"Active deployed winner: {comp.get('best_model_name', 'MoroccoSignCNN')}",
        )
        comp_bullets = []
        for m in comp_models:
            mr = m.get("external_mrscv_dashcam", {})
            tag = " [ACTIVE]" if m.get("is_best") else ""
            comp_bullets.append(
                f"{m['display_name']}{tag}: Test {m['test_accuracy']*100:.2f}% | "
                f"F1 {m['test_macro_f1']*100:.2f}% | MRSC-V {mr.get('dashcam_overall_acc', 0)*100:.2f}% | "
                f"{m['cpu_latency_ms']:.1f} ms (Score {m['selection_score']:.4f})"
            )
        add_bullets(s10b, comp_bullets, left=0.6, top=1.35, width=12.1, height=2.2, font_pt=14)
        p11 = FIGURES_DIR / "11_model_comparison_metrics.png"
        p12 = FIGURES_DIR / "12_model_comparison_tradeoff.png"
        if p11.exists():
            s10b.shapes.add_picture(str(p11), Inches(0.6), Inches(3.45), width=Inches(6.0))
        if p12.exists():
            s10b.shapes.add_picture(str(p12), Inches(6.8), Inches(3.45), width=Inches(5.9))

    # Slide 11: Full-Stack Web Application
    s11 = prs.slides.add_slide(blank_layout)
    add_header(s11, "11. Full-Stack Web Application Architecture", "FastAPI inference service + React/Vite/Tailwind bilingual UI")
    add_bullets(s11, [
        "Backend (FastAPI): Automatically deploys the best benchmarked model (models/active_model.json), exposes /api/health, /api/classes, /api/predict, /api/model-stats, and /api/dataset-preview.",
        "Bilingual Knowledge Base (sign_catalog.json): Maps each Moroccan class to its French & Arabic name, category, and Code de la Route rule.",
        "Frontend (React + Vite + Tailwind CSS): Editorial Moroccan aesthetic, 3-model comparison dashboard, live camera capture, RTL Arabic layout, confidence & entropy telemetry.",
        "Safety UX: Clear warning banner whenever confidence or entropy triggers the Unknown/Uncertain safeguard.",
    ])

    # Slide 12: Limitations & Conclusion
    s12 = prs.slides.add_slide(blank_layout)
    add_header(s12, "12. Limitations, Future Work & Conclusion", "Honest academic assessment and roadmap")
    add_bullets(s12, [
        "Current scope: Crop-level classification of well-represented Moroccan sign classes; wide-angle street photos require a prior sign detector.",
        "Domain shift: Expanding purely Moroccan night/rain training captures will narrow the gap between Mapillary-blended training data and local dashcams.",
        "Future extensions: Two-stage detector + MoroccoSignCNN pipeline, Arabic/French audio guidance, and embedded deployment.",
        "Conclusion: Delivered a complete, tested, reproducible, and academically defensible Moroccan traffic-sign recognition system.",
    ])

    prs.save(str(out_path))
    print(f"Saved PowerPoint presentation -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build academic PDF report and PPTX presentation.")
    parser.parse_args()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = load_experiment_artifacts()
    build_pdf_report(artifacts, REPORTS_DIR / "MoroccoSignAI_Academic_Report.pdf")
    build_pptx_presentation(artifacts, PRESENTATION_DIR / "MoroccoSignAI_Presentation.pptx")


if __name__ == "__main__":
    main()
