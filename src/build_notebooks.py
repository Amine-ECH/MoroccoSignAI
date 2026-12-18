"""Generate clean academic Jupyter notebooks for exploration, preprocessing, and training."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def make_notebook(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text)
        for kind, text in cells
    ]
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (moroccosign)",
        "language": "python",
        "name": "python3",
    }
    return nb


def build_all_notebooks() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    nb1 = make_notebook(
        [
            ("md", "# 01 — MoroccoSign AI: Dataset Exploration\n\nExploratory data analysis of the cropped Moroccan traffic-sign dataset (`afyfbadreddine77/moroccan-traffic-signs`) and external pure-Moroccan dashcam benchmark (`MRSC-V v2.0`)."),
            ("code", "import json\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom PIL import Image\n\nROOT = Path('..').resolve()\nraw_meta = pd.read_csv(ROOT / 'data/interim/hf_crops_metadata.csv')\nprint(f'Total raw bounding-box crops: {len(raw_meta):,}')\nprint(f'Unique source images: {raw_meta[\"image_id\"].nunique():,}')\nprint(f'Unique raw classes: {raw_meta[\"category_name\"].nunique()}')\nraw_meta.head()"),
            ("code", "quality_summary = {\n    'is_occluded': int(raw_meta['is_occluded'].sum()),\n    'is_out_of_frame': int(raw_meta['is_out_of_frame'].sum()),\n    'is_ambiguous': int(raw_meta['is_ambiguous'].sum()),\n    'is_dummy': int(raw_meta['is_dummy'].sum()),\n    'Guide_Sign': int((raw_meta['category_name'] == 'Guide_Sign').sum()),\n}\nprint('Quality flag counts:', quality_summary)\n\ntop20 = raw_meta['category_name'].value_counts().head(20)\ntop20.plot(kind='barh', figsize=(9, 6), title='Top 20 Raw Sign Classes')\nplt.gca().invert_yaxis()\nplt.tight_layout()\nplt.show()"),
            ("code", "fig_path = ROOT / 'reports/figures/02_bbox_resolution_distribution.png'\nif fig_path.exists():\n    display(Image.open(fig_path))"),
        ]
    )
    nbf.write(nb1, NOTEBOOKS_DIR / "01_dataset_exploration.ipynb")

    nb2 = make_notebook(
        [
            ("md", "# 02 — MoroccoSign AI: Data Preprocessing & Standardization\n\nDocuments quality filtering, SHA-256 + dHash deduplication, `image_id` group-stratified splitting (zero leakage), standardization to `96x96` RGB, training-split channel normalization, and EDA visualizations."),
            ("code", "import json\nfrom pathlib import Path\nimport pandas as pd\nfrom PIL import Image\n\nROOT = Path('..').resolve()\nstats = json.loads((ROOT / 'data/processed/preprocessing_stats.json').read_text(encoding='utf-8'))\nprint(json.dumps(stats, indent=2))\n\nmeta = pd.read_csv(ROOT / 'data/processed/metadata.csv')\nprint('Processed shape:', meta.shape)\nprint('Split counts:', meta['split'].value_counts().to_dict())"),
            ("code", "train_ids = set(meta[meta['split'] == 'train']['image_id'])\nval_ids = set(meta[meta['split'] == 'val']['image_id'])\ntest_ids = set(meta[meta['split'] == 'test']['image_id'])\nassert train_ids.isdisjoint(val_ids)\nassert train_ids.isdisjoint(test_ids)\nassert val_ids.isdisjoint(test_ids)\nprint('Leakage check PASSED: zero image_id overlap across train/val/test.')"),
            ("code", "for name in ['03_filtered_split_distribution.png', '04_representative_samples_grid.png', '05_augmentation_preview.png']:\n    p = ROOT / 'reports/figures' / name\n    if p.exists():\n        print(name)\n        display(Image.open(p))"),
        ]
    )
    nbf.write(nb2, NOTEBOOKS_DIR / "02_data_preprocessing.ipynb")

    nb3 = make_notebook(
        [
            ("md", "# 03 — MoroccoSign AI: Custom CNN Training & Evaluation (CPU / Colab Compatible)\n\nTrains the single main custom CNN (`MoroccoSignCNN`) strictly from scratch using PyTorch, Batch Normalization, Dropout, domain-safe data augmentation, AdamW, LR scheduling, and Early Stopping."),
            ("code", "import json, sys\nfrom pathlib import Path\n\nROOT = Path('..').resolve()\nif str(ROOT) not in sys.path:\n    sys.path.insert(0, str(ROOT))\n\nimport torch\nfrom src.model import MoroccoSignCNN, count_parameters\n\nclass_map = json.loads((ROOT / 'models/class_mapping.json').read_text(encoding='utf-8'))\nmodel = MoroccoSignCNN(num_classes=class_map['num_classes'])\nprint(model)\nprint('Parameter count:', count_parameters(model))"),
            ("code", "# To re-run training from scratch (locally on CPU or on Google Colab T4 GPU):\n# from src.train import train_model\n# history = train_model(epochs=35, batch_size=64)\n\nhist = json.loads((ROOT / 'models/training_history.json').read_text(encoding='utf-8'))\nprint(f\"Best epoch: {hist['best_epoch']} | val_acc: {hist['best_val_acc']} | val_macro_f1: {hist['best_val_macro_f1']}\")"),
            ("code", "from PIL import Image\n\neval_summary = json.loads((ROOT / 'reports/evaluation_summary.json').read_text(encoding='utf-8'))\nprint(json.dumps(eval_summary, indent=2))\n\nfor fig_name in ['06_training_curves.png', '07_confusion_matrix.png', '08_per_class_f1.png', '09_error_analysis.png', '10_uncertainty_calibration.png']:\n    p = ROOT / 'reports/figures' / fig_name\n    if p.exists():\n        print(fig_name)\n        display(Image.open(p))"),
        ]
    )
    nbf.write(nb3, NOTEBOOKS_DIR / "03_model_training.ipynb")
    print("Generated 3 notebooks in notebooks/.")


if __name__ == "__main__":
    build_all_notebooks()
