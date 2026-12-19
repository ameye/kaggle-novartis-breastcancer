"""Generate the standalone Kaggle script kernel from the v3 notebook's code cells.

Keeps the script kernel (kaggle_kernel/novartis_blend.py) in sync with the verified notebook.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KDIR = ROOT / "kaggle_kernel"
KDIR.mkdir(parents=True, exist_ok=True)

nb = json.loads((ROOT / "notebooks" / "novartis_breastcancer_v3.ipynb").read_text())
code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
header = ("# Novartis - Breast Cancer Progression Prediction — Day-99 landmark survival model (v3)\n"
          "# Generated from notebooks/novartis_breastcancer_v3.ipynb: EDA + v3 features + focused model search.\n\n")
(KDIR / "novartis_blend.py").write_text(header + "\n\n".join(code_cells))

meta = {
    "id": "sanyaoluameye/novartis-breast-cancer-eda-survival-blend",
    "title": "Novartis Breast Cancer — EDA + survival blend",
    "code_file": "novartis_blend.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["novartis-breastcancer"],
    "kernel_sources": [],
    "model_sources": [],
}
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", KDIR)
