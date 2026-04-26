"""
export_qualitative_assets.py
----------------------------
Generates publication-ready, axis-free 300-DPI PNGs for the IEEE Transactions
manuscript.  Three tasks are handled in a single pass:

  Task A — Silent Bus (L3):  orange = COCO truck, red = unlabeled bus, no text
  Task B — L1 / L2 / L3 hierarchy (L3: truck+silent only; L1/L2: 3-cl + text)
  Task C — Preprocessing Physics (UrbanSyn rgb_5862):  2 crops

Run from repo root:
  python phase1_model_training/scripts/export_qualitative_assets.py

Outputs land in:
  phase1_model_training/results/plots/stage1_training/
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

matplotlib.use("Agg")

# ── paths ────────────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "phase1_model_training" / "train"))
from dataset import _drago_tonemap, _linear_exposure  # noqa: E402

OUT = REPO / "phase1_model_training" / "results" / "plots" / "stage1_training"
OUT.mkdir(parents=True, exist_ok=True)

COCO_L1 = REPO / "Datasets/cache/btl/phase0_final/synscapes/train_coco.json"
COCO_L2 = REPO / "Datasets/cache/btl/phase0_final/urbansyn/train_coco.json"
COCO_L3 = REPO / "Datasets/cache/btl/phase0_final/realdrivesim/train_coco.json"
LIDAR_V = REPO / "Datasets/cache/btl/phase0_final/L3/verified_annotations.json"
SILENT  = REPO / "phase0_data_prep/results/silent_bus_anomaly.json"
IMG_L2C = REPO / "Datasets/synthetic/UrbanSyn/rgb/rgb_5862.png"  # Task C source

for p in (COCO_L1, COCO_L2, COCO_L3, LIDAR_V, SILENT):
    if not p.is_file():
        raise FileNotFoundError(p)

# ── constants ─────────────────────────────────────────────────────────────────
PALETTE = {1: "#1f77b4", 2: "#2ca02c", 3: "#ff7f0e"}  # Cat IDs: Car=1, Ped=2, Truck=3
CAT_NAME = {1: "Car", 2: "Ped", 3: "Truck"}
AREA_GATE = 200        # px² — drop sliver boxes
LINE_W    = 2.5        # hollow box linewidth (pts)
FONT_SZ   = 9          # label font size

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": FONT_SZ,
})

N_CANDS = 5   # candidates per category
# L3 box semantics (truck / bus, 3-cl. COCO): unambiguous colors
L3_LABELED   = "#ff7f0e"   # orange = in train_coco (class 3)
L3_UNLABELED = "#d62728"   # red   = in silent_bus JSON, not in 3-cl. COCO
L3_IOU_DEDUP = 0.5         # drop red if same object as an orange COCO box

# ── helpers ──────────────────────────────────────────────────────────────────

def _load_img(rel_or_abs: str | Path) -> np.ndarray:
    """Load image as RGB uint8 ndarray; raise FileNotFoundError if absent."""
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = REPO / p
    if not p.is_file():
        raise FileNotFoundError(p)
    return np.array(Image.open(p).convert("RGB"))


def _save_axless(img: np.ndarray, path: Path, *, dpi: int = 300) -> None:
    """Export a raw image array as a 300-DPI PNG with no axes / padding."""
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(w / dpi, h / dpi), dpi=dpi)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.imshow(img)
    ax.axis("off")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print("  saved", path.name)


def _bbox_iou_xywh(
    a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]
) -> float:
    ax_, ay, aw, ah = (float(t) for t in a)
    bx_, by, bw, bh = (float(t) for t in b)
    x0 = max(ax_, bx_)
    y0 = max(ay, by)
    x1 = min(ax_ + aw, bx_ + bw)
    y1 = min(ay + ah, by + bh)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    ua = aw * ah + bw * bh - inter
    return inter / ua if ua > 0.0 else 0.0


def _silent_frame_match(coco_fn: str, scene: str, frame_ts: str) -> bool:
    """
    True iff *scene* is an exact path segment and *frame_ts* appears in the
    file stem.  Using `scene in path_str` is wrong (e.g. scene_00002 ⊂ scene_000020).
    """
    p = Path(coco_fn)
    if not scene or scene not in p.parts:
        return False
    if not frame_ts or frame_ts not in p.name:
        return False
    return True


def _silent_instances_for_coco_fn(silent_data: dict, coco_fn: str) -> list[dict]:
    """All silent-bus rows for this exact COCO *file_name* (no path substring false positives)."""
    return [
        inst
        for inst in silent_data["instances"]
        if _silent_frame_match(coco_fn, inst.get("scene") or "", inst.get("frame_ts") or "")
    ]


def _save_l3_truck_silent(
    img: np.ndarray,
    path: Path,
    *,
    coco_truck_anns: list[dict],
    silent_boxes: list[list[float] | tuple[float, ...]],
    trk_coco_label: bool = False,
    dpi: int = 300,
) -> None:
    """
    L3 only: boxes; optional *trk_coco_label* = small "Trk" on orange COCO trucks.
    Orange (solid) = COCO class-3 label present.
    Red (dashed)  = unlabeled in 3-cl. COCO (silent bus from anomaly JSON).
    """
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(w / dpi, h / dpi), dpi=dpi)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.imshow(img)
    ax.axis("off")

    labeled_xywh: list[tuple[float, float, float, float]] = []
    for a in coco_truck_anns:
        if float(a["area"]) < AREA_GATE:
            continue
        if a["category_id"] != 3:
            continue
        x, y, bw, bh = (float(v) for v in a["bbox"])
        labeled_xywh.append((x, y, bw, bh))
        ax.add_patch(
            Rectangle(
                (x, y), bw, bh,
                linewidth=1.2, edgecolor=L3_LABELED, facecolor="none", zorder=2,
                linestyle="-",
            )
        )
        if trk_coco_label:
            t = ax.text(
                x, max(2.0, y - 2), "Trk",
                color=L3_LABELED, fontsize=6.0, fontweight="bold", zorder=3,
            )
            t.set_path_effects([pe.withStroke(linewidth=1.0, foreground="white")])

    im_h, im_w = img.shape[0], img.shape[1]
    for box in silent_boxes:
        bx, by, bw, bh = (float(v) for v in box)
        if bw < 1 or bh < 1:
            continue
        # drop boxes fully outside the frame (stale/alias rows)
        if (
            bx + bw < 0
            or by + bh < 0
            or bx > im_w
            or by > im_h
        ):
            continue
        if any(_bbox_iou_xywh((bx, by, bw, bh), t) > L3_IOU_DEDUP for t in labeled_xywh):
            continue
        # Long dash in *points*; default -- can look like a solid at high DPI
        ax.add_patch(
            Rectangle(
                (bx, by), bw, bh,
                linewidth=1.6, edgecolor=L3_UNLABELED, facecolor="none", zorder=4,
                linestyle=(0, (6, 3)),
            )
        )

    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print("  saved", path.name)


def _save_annotated(img: np.ndarray, anns: list[dict], path: Path,
                    *,
                    cat_filter: set[int] | None = None,
                    dpi: int = 300) -> None:
    """Draw hollow COCO boxes onto *img* (L1 / L2 Task B) with class text."""
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(w / dpi, h / dpi), dpi=dpi)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.imshow(img)
    ax.axis("off")

    for a in anns:
        if float(a["area"]) < AREA_GATE:
            continue
        cat = a["category_id"]
        if cat_filter is not None and cat not in cat_filter:
            continue
        x, y, bw, bh = (float(v) for v in a["bbox"])
        color = PALETTE.get(cat, "#888888")
        ax.add_patch(Rectangle(
            (x, y), bw, bh,
            linewidth=1.2, edgecolor=color, facecolor="none", zorder=2,
        ))
        t = ax.text(
            x, max(2.0, y - 3), CAT_NAME.get(cat, str(cat)),
            color=color, fontsize=6.0, fontweight="bold", zorder=3,
        )
        t.set_path_effects([pe.withStroke(linewidth=1.0, foreground="white")])

    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print("  saved", path.name)


def _build_coco_index(coco: dict) -> tuple[dict, dict, dict]:
    """Returns (id2fn, id2anns, id2img)."""
    id2fn  = {i["id"]: i["file_name"] for i in coco["images"]}
    id2img = {i["id"]: i for i in coco["images"]}
    id2anns: dict[int, list] = defaultdict(list)
    for a in coco["annotations"]:
        id2anns[a["image_id"]].append(a)
    return id2fn, dict(id2anns), id2img


def _rich_image_ids(id2anns: dict, n: int, filter_fn=None, min_cats: int = 2) -> list[int]:
    """Return top-n image IDs ranked by annotation count, multi-class preferred."""
    rows = [
        (iid, anns)
        for iid, anns in id2anns.items()
        if (filter_fn is None or filter_fn(iid))
        and sum(1 for a in anns if float(a["area"]) > AREA_GATE) >= 3
        and len({a["category_id"] for a in anns if float(a["area"]) > AREA_GATE}) >= min_cats
    ]
    rows.sort(key=lambda r: -sum(1 for a in r[1] if float(a["area"]) > AREA_GATE))
    return [r[0] for r in rows[:n]]


# ═══════════════════════════════════════════════════════════════════════════════
# Load all COCO/JSON data once
# ═══════════════════════════════════════════════════════════════════════════════

print("Loading COCO manifests …")
coco_l1 = json.loads(COCO_L1.read_text())
coco_l2 = json.loads(COCO_L2.read_text())
coco_l3 = json.loads(COCO_L3.read_text())
lidar_v = json.loads(LIDAR_V.read_text())
silent  = json.loads(SILENT.read_text())

l1_id2fn, l1_id2anns, _  = _build_coco_index(coco_l1)
l2_id2fn, l2_id2anns, _  = _build_coco_index(coco_l2)
l3_id2fn, l3_id2anns, _  = _build_coco_index(coco_l3)

# Verified L3 annotation IDs: m1_verified AND n_lidar_pts >= 5
verified_coco_ids: set[int] = {
    a["coco_ann_id"]
    for a in lidar_v["annotations"]
    if a.get("m1_verified") and int(a.get("n_lidar_pts", 0)) >= 5
}
print(f"  LiDAR-verified COCO ann IDs (T≥5): {len(verified_coco_ids):,}")

# ═══════════════════════════════════════════════════════════════════════════════
# TASK A — Silent Bus Anomaly (L3 forensic)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n─── Task A: Silent Bus Anomaly ───────────────────────────────────────────")

def _is_edge_clipped(flags: dict, max_edges: int = 2) -> bool:
    return sum(flags.values()) > max_edges


# Collect adverse-weather silent-bus instances with a matching COCO file
l3_fn_to_id = {fn: iid for iid, fn in l3_id2fn.items()}

adv_cands: list[tuple[dict, str, int]] = []  # (inst, coco_fn, coco_image_id)
for inst in silent["instances"]:
    if "adverse" not in inst.get("split", ""):
        continue
    if _is_edge_clipped(inst["edge_flags"]):
        continue
    if inst["area_px2"] < 1000:
        continue
    for fn, iid in l3_fn_to_id.items():
        if not _silent_frame_match(fn, inst.get("scene") or "", inst.get("frame_ts") or ""):
            continue
        p = REPO / fn
        if p.is_file():
            adv_cands.append((inst, fn, iid))
            break


def _l3_has_unlabeled_silent_drawing(
    fn: str, iid: int, id2anns: dict, silent_data: dict
) -> bool:
    """
    True iff at least one silent-bus *box* would stay red after IoU dedup
    against COCO class-3 trucks (i.e. truly absent from 3-cl. labels, not
    the same object as a drawn orange box).
    """
    sboxes = [
        i["box_xywh"]
        for i in _silent_instances_for_coco_fn(silent_data, fn)
        if i.get("area_px2", 0) >= 1000.0
    ]
    if not sboxes:
        return False
    orange: list[tuple[float, float, float, float]] = []
    for a in id2anns.get(iid, []):
        if float(a["area"]) < AREA_GATE or a["category_id"] != 3:
            continue
        x, y, w, h = (float(v) for v in a["bbox"])
        orange.append((x, y, w, h))
    for s in sboxes:
        b = (float(s[0]), float(s[1]), float(s[2]), float(s[3]))
        m = max(
            (_bbox_iou_xywh(b, t) for t in orange), default=0.0
        ) if orange else 0.0
        if m <= L3_IOU_DEDUP:
            return True
    return False


# sort by descending bus area; only keep frames where a red (unlabeled) box
# is actually visible after dedup
seen_iids: set[int] = set()
top_adv: list[tuple[dict, str, int]] = []
for inst, fn, iid in sorted(adv_cands, key=lambda r: -r[0]["area_px2"]):
    if iid in seen_iids:
        continue
    if not _l3_has_unlabeled_silent_drawing(fn, iid, l3_id2anns, silent):
        continue
    seen_iids.add(iid)
    top_adv.append((inst, fn, iid))
    if len(top_adv) == N_CANDS:
        break

if len(top_adv) == 0:
    raise RuntimeError("No adverse-weather silent-bus candidates in COCO/disk, or all dup COCO truck.")
if len(top_adv) < N_CANDS:
    raise RuntimeError(
        f"Need {N_CANDS} Task A frames with a visible red (unlabeled) bus after COCO "
        f"IoU dedup; only {len(top_adv)} found. Loosen L3_IOU_DEDUP or check silent_bus json."
    )
print(f"  Found {len(top_adv)} candidate frames (unlabeled red guaranteed).")

for k, (_inst, fn, iid) in enumerate(top_adv):
    img = _load_img(fn)
    coco_anns = l3_id2anns.get(iid, [])
    sboxes = [
        inst["box_xywh"]
        for inst in _silent_instances_for_coco_fn(silent, fn)
        if inst.get("area_px2", 0) >= 1000.0
    ]
    out_path = OUT / f"taskA_silent_bus_candidate_{k:02d}.png"
    _save_l3_truck_silent(
        img, out_path, coco_truck_anns=coco_anns, silent_boxes=sboxes, trk_coco_label=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# TASK B — Experimental Hierarchy: L1 / L2 / L3 (5 per tier)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n─── Task B: Experimental Hierarchy ──────────────────────────────────────")

# ── B1: L1 Synscapes ─────────────────────────────────────────────────────────
print("  L1 Synscapes …")
l1_ids = _rich_image_ids(l1_id2anns, N_CANDS)
if len(l1_ids) < N_CANDS:
    raise RuntimeError(f"Only {len(l1_ids)} L1 candidates found; need {N_CANDS}.")

for k, iid in enumerate(l1_ids):
    fn = l1_id2fn[iid]
    img = _load_img(fn)
    anns = [a for a in l1_id2anns.get(iid, []) if float(a["area"]) > AREA_GATE]
    _save_annotated(img, anns, OUT / f"taskB_L1_synscapes_candidate_{k:02d}.png")

# ── B2: L2 UrbanSyn (Drago processed) ────────────────────────────────────────
print("  L2 UrbanSyn (Drago processed) …")
l2_ids = _rich_image_ids(l2_id2anns, N_CANDS)
if len(l2_ids) < N_CANDS:
    raise RuntimeError(f"Only {len(l2_ids)} L2 candidates found; need {N_CANDS}.")

for k, iid in enumerate(l2_ids):
    fn = l2_id2fn[iid]
    img_raw = _load_img(fn).astype(np.float32) / 255.0
    img_proc = (_drago_tonemap(img_raw) * 255).round().astype(np.uint8)
    anns = [a for a in l2_id2anns.get(iid, []) if float(a["area"]) > AREA_GATE]
    _save_annotated(img_proc, anns, OUT / f"taskB_L2_urbansyn_drago_candidate_{k:02d}.png")

# ── B3: L3 RealDriveSim adverse — only truck (orange) + silent bus (red), no text
print("  L3 RealDriveSim (truck / silent-bus, LiDAR-verified trucks) …")

b3_rows: list[tuple[int, int, int, str]] = []  # iid, score, n_trk, fn
for iid, fn in l3_id2fn.items():
    if "adverse" not in fn:
        continue
    trk = [
        a
        for a in l3_id2anns.get(iid, [])
        if a["id"] in verified_coco_ids
        and a["category_id"] == 3
        and float(a["area"]) > AREA_GATE
    ]
    sboxes = [
        inst["box_xywh"]
        for inst in _silent_instances_for_coco_fn(silent, fn)
        if inst.get("area_px2", 0) >= 1000.0
    ]
    n_total = len(trk) + len(sboxes)
    if n_total < 1:
        continue
    b3_rows.append((iid, n_total, len(sboxes), fn))

b3_rows.sort(key=lambda r: -r[1])
l3_b3_ids = [r[0] for r in b3_rows[:N_CANDS]]
if len(l3_b3_ids) < N_CANDS:
    raise RuntimeError(f"Only {len(l3_b3_ids)} L3 adverse truck/silent candidates; need {N_CANDS}.")

for k, iid in enumerate(l3_b3_ids):
    fn = l3_id2fn[iid]
    img = _load_img(fn)
    anns = [
        a
        for a in l3_id2anns.get(iid, [])
        if a["id"] in verified_coco_ids
        and a["category_id"] == 3
        and float(a["area"]) > AREA_GATE
    ]
    sboxes = [
        inst["box_xywh"]
        for inst in _silent_instances_for_coco_fn(silent, fn)
        if inst.get("area_px2", 0) >= 1000.0
    ]
    # *anns* is already LiDAR-verified + class-3
    _save_l3_truck_silent(
        img, OUT / f"taskB_L3_rds_verified_candidate_{k:02d}.png",
        coco_truck_anns=anns, silent_boxes=sboxes,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# TASK C — Preprocessing Physics Before vs. After (rgb_5862)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n─── Task C: Preprocessing Physics ───────────────────────────────────────")

if not IMG_L2C.is_file():
    raise FileNotFoundError(IMG_L2C)

img_raw = np.array(Image.open(IMG_L2C).convert("RGB"))
img_f32 = img_raw.astype(np.float32) / 255.0

# "Before" — L1-equivalent linear exposure on an L2 frame (what it looks like without Drago)
img_before = (_linear_exposure(img_f32) * 255).round().astype(np.uint8)
# "After"  — Drago tonemapped (what the model actually receives)
img_after  = (_drago_tonemap(img_f32, bias=0.85) * 255).round().astype(np.uint8)

_save_axless(img_before, OUT / "taskC_rgb5862_raw_before_drago.png")
_save_axless(img_after,  OUT / "taskC_rgb5862_drago_after.png")

print("\nDone. All outputs in:", OUT)
