"""Rebuild synthetic_three_way_deep_analysis.ipynb from source fragments.

Run from repo:  python phase0_data_prep/notebooks/_rebuild_three_way_notebook.py
"""
import uuid
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent
NB_PATH = ROOT / "synthetic_three_way_deep_analysis.ipynb"

INTRO = """# UrbanSyn · RealDriveSim · Synscapes — research comparison

**Empirical table:** full **UrbanSyn** cohort (3-class filter + optional day/clear in cell 1) and **full** RealDriveSim / Synscapes **COCO** caches — no downsizing UrbanSyn to match COCO.

**Weather:** no dataset ships real weather labels in these exports; the notebook logs **pixel-weather buckets** (global mean HSV per image) for all three, plus UrbanSyn before/after the optional rgb filter.

**Still differs by renderer:** resolution, S/M/L, FID, etc.

**Outputs:** `../results/synthetic_three_way_master_table.csv` · `../figures/synthetic_three_way_master_table.png` · `../results/synthetic_three_way_weather_counts.csv` · `../results/synthetic_three_way_weather_pct.csv`
"""

METHOD = """## Methods

- **Classes:** `normalize_cat` — car, person/pedestrian → ped, truck.
- **UrbanSyn:** bbox JSONs with ≥1 3-class object; optional day/clear filter on `rgb/*.png` (cell 1).
- **COCO:** full `train_coco.json` statistics (same 3-class rules).
- **Weather splits:** coarse buckets from mean HSV (`very_dark`, `low_light`, `day_clear`, …); COCO subsampled to `WEATHER_LOG_MAX_IMAGES` if the split pass would be too large.

**Runtime:** scanning all UrbanSyn `rgb/` for day/clear + weather table can take several minutes.
"""

IMPORTS = r"""from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy.spatial.distance import jensenshannon

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path("../..").resolve()
FIGURES_DIR = Path("../figures")
RESULTS_DIR = Path("../results")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

URBAN_ROOT = PROJECT_ROOT / "Datasets" / "synthetic" / "UrbanSyn"
BBOX_DIR = URBAN_ROOT / "bbox2d"
URBAN_RGB_DIR = URBAN_ROOT / "rgb"
IMG_ROOTS = {
    "RealDriveSim": PROJECT_ROOT / "Datasets/synthetic/RealDriveSim",
    "Synscapes": PROJECT_ROOT / "Datasets/synthetic/Synscapes",
}
LIGHTING_SAMPLE_MAX = 200
# Max COCO images to classify into pixel-weather buckets (all images if fewer).
WEATHER_LOG_MAX_IMAGES = 8000

# UrbanSyn: day/clear heuristic on rgb/*.png (cell 1). Full COCO caches for RDS/Syn.
URBANSYN_DAY_CLEAR_FILTER = True
URBANSYN_CLEAR_V_MIN = 0.36
URBANSYN_CLEAR_V_MAX = 0.90
URBANSYN_CLEAR_S_MIN = 0.08

CACHE_COCO = {
    "RealDriveSim": PROJECT_ROOT / "Datasets/cache/realdrivesim_train_coco.json",
    "Synscapes": PROJECT_ROOT / "Datasets/cache/synscapes_train_coco.json",
}

DATASETS_ORDER = ["UrbanSyn", "RealDriveSim", "Synscapes"]

SMALL_THRESH = 32 * 32
MEDIUM_THRESH = 96 * 96

plt.rcParams.update({"figure.dpi": 120, "figure.facecolor": "white"})
print("PROJECT_ROOT:", PROJECT_ROOT)
"""

MAIN = (ROOT / "three_way_notebook_main.py").read_text(encoding="utf-8")
for prefix in (
    "# Notebook cell 3 — full-cohort empirical stats + pixel-weather splits (see three_way_notebook_fid for FID/JSD).\n\n",
):
    if MAIN.startswith(prefix):
        MAIN = MAIN[len(prefix) :]

FID = (ROOT / "three_way_notebook_fid.py").read_text(encoding="utf-8")
if FID.startswith("# Notebook cell: FID + JSD + master CSV/PNG (run after main cell)\n\n"):
    FID = FID[len("# Notebook cell: FID + JSD + master CSV/PNG (run after main cell)\n\n") :]


def _id() -> str:
    return uuid.uuid4().hex[:8]


cells = [
    new_markdown_cell(INTRO),
    new_code_cell(IMPORTS),
    new_markdown_cell(METHOD),
    new_code_cell(MAIN),
    new_code_cell(FID),
]
for c in cells:
    c["id"] = _id()

nb = new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
)

nbformat.write(nb, NB_PATH)
print("Wrote", NB_PATH, "—", len(nb["cells"]), "cells")
