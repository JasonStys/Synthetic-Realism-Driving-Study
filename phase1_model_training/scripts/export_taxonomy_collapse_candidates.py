"""
export_taxonomy_collapse_candidates.py

Exports 5 L3 adverse-weather frames documenting the Silent Bus Anomaly
(Taxonomy Collapse).

Each frame contains:
  - Orange boxes (#ff7f0e): COCO class-3 annotations whose underlying
    raw-sim vehicle is a genuine truck variant.
  - Red boxes (#d62728):    COCO class-3 annotations whose underlying
    raw-sim vehicle is a bus (vtype mapped from class_ids 4 / 47).

Identity signal:  cross-reference COCO bbox geometry against
                  silent_bus_anomaly.json (IoU >= IOU_GATE validates match).

Outputs
-------
results/plots/stage3_qualitative/taxonomy_collapse/
    taxonomy_collapse_candidate_{00-04}.png   (300 DPI, 3.5-inch column width)
    metadata_updated.csv
"""

import csv
import json
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

# ── repo root & paths ──────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parents[2]

COCO_L3  = REPO / "Datasets/cache/btl/phase0_final/realdrivesim/train_coco.json"
SILENT   = REPO / "phase0_data_prep/results/silent_bus_anomaly.json"
OUT_DIR  = REPO / "phase1_model_training/results/plots/stage3_qualitative/taxonomy_collapse"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── figure constants ───────────────────────────────────────────────────────────
IEEE_1COL  = 3.5                          # inches
OUT_DPI    = 300
EXPORT_W   = round(IEEE_1COL * OUT_DPI)   # 1050 px
ASPECT     = 2048 / 1024                  # RealDriveSim native
EXPORT_H   = round(EXPORT_W / ASPECT)     # 525 px
N_CANDS    = 5

IOU_GATE   = 0.99   # IoU threshold to confirm taxonomy collapse (expect 1.000)
AREA_GATE  = 200    # px² minimum COCO annotation area to consider
LINE_PX    = 2      # box border in pixels at export resolution

COLOR_TRUCK = "#ff7f0e"
COLOR_BUS   = "#d62728"

SPLIT_TO_PATH: dict[str, str] = {
    "adverse_weather_batch_1": "images__adverse_weather_batch_1",
    "adverse_weather_batch_2": "images__adverse_weather_batch_2",
    "normal_weather_sampled":  "images__normal_weather",
}

# ── matplotlib aesthetics ──────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
})

# ── helpers ────────────────────────────────────────────────────────────────────

def _bbox_iou(a: tuple, b: tuple) -> float:
    """IoU of two (x, y, w, h) tuples."""
    ax, ay, aw, ah = map(float, a)
    bx, by, bw, bh = map(float, b)
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    return inter / (aw * ah + bw * bh - inter)


def _frame_match(coco_fn: str, inst: dict) -> bool:
    """
    True iff coco_fn is the exact COCO path that produced this silent-bus inst.
    Checks batch path segment, scene path segment, and frame_ts in filename.
    """
    split_key = SPLIT_TO_PATH.get(inst.get("split") or "", "")
    if not split_key or split_key not in coco_fn:
        return False
    p = Path(coco_fn)
    return (inst.get("scene", "") in p.parts
            and inst.get("frame_ts", "") in p.name)


def _scale_box(box: list, src_w: int, src_h: int) -> tuple:
    """Scale [x, y, w, h] from native resolution to export resolution."""
    sx = EXPORT_W / src_w
    sy = EXPORT_H / src_h
    x, y, w, h = box
    return float(x) * sx, float(y) * sy, float(w) * sx, float(h) * sy


def _export_frame(
    img_path: Path,
    orange_boxes: list[tuple],   # (x, y, w, h) in export coords
    red_boxes:    list[tuple],   # (x, y, w, h) in export coords
    out_path:     Path,
    src_w: int,
    src_h: int,
) -> None:
    """Render and save a single annotated frame."""
    img = Image.open(img_path).convert("RGB")
    img = img.resize((EXPORT_W, EXPORT_H), Image.LANCZOS)

    line_w_pts = LINE_PX * (72 / OUT_DPI)   # convert px to points

    fig, ax = plt.subplots(
        1, 1,
        figsize=(EXPORT_W / OUT_DPI, EXPORT_H / OUT_DPI),
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.imshow(np.array(img), aspect="auto")
    ax.set_xlim(0, EXPORT_W)
    ax.set_ylim(EXPORT_H, 0)

    for (x, y, w, h) in orange_boxes:
        ax.add_patch(mpatches.Rectangle(
            (x, y), w, h,
            linewidth=line_w_pts, edgecolor=COLOR_TRUCK,
            facecolor="none", linestyle="solid",
        ))

    for (x, y, w, h) in red_boxes:
        ax.add_patch(mpatches.Rectangle(
            (x, y), w, h,
            linewidth=line_w_pts, edgecolor=COLOR_BUS,
            facecolor="none", linestyle="solid",
        ))

    ax.axis("off")
    fig.savefig(out_path, dpi=OUT_DPI, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


# ── load data ──────────────────────────────────────────────────────────────────
print("Loading COCO …")
coco   = json.loads(COCO_L3.read_text())
silent = json.loads(SILENT.read_text())

fn2img  = {img["file_name"]: img for img in coco["images"]}
id2anns: dict[int, list] = defaultdict(list)
for ann in coco["annotations"]:
    id2anns[ann["image_id"]].append(ann)

# Build per-image bus-box lookup keyed by coco_fn:
#   bus_map[coco_fn] = [ {"bbox": (x,y,w,h), "vtype": str, "class_id": int}, ... ]
print("Building taxonomy-collapse map …")
bus_map: dict[str, list] = defaultdict(list)
for inst in silent["instances"]:
    if "adverse" not in inst.get("split", ""):
        continue
    for fn in fn2img:
        if not _frame_match(fn, inst):
            continue
        bus_map[fn].append({
            "bbox":     tuple(map(float, inst["box_xywh"])),
            "vtype":    inst.get("vtype", ""),
            "class_id": inst.get("class_id", -1),
        })
        break   # one COCO file per silent inst

# ── candidate selection ────────────────────────────────────────────────────────
# For each COCO image, classify its class-3 annotations as orange/red:
#   - red:    IoU >= IOU_GATE against a silent-bus box (taxonomy collapse confirmed)
#   - orange: remaining class-3 boxes (genuine truck)
# Select frames with >= 1 orange AND >= 1 red.

print("Selecting candidates …")
records = []
for fn, img_meta in fn2img.items():
    if "adverse" not in fn:
        continue
    disk_path = REPO / fn
    if not disk_path.is_file():
        continue

    iid    = img_meta["id"]
    src_w  = img_meta.get("width",  2048)
    src_h  = img_meta.get("height", 1024)
    trucks = [a for a in id2anns[iid]
              if int(a["category_id"]) == 3
              and float(a["area"]) > AREA_GATE]
    if not trucks:
        continue

    buses_for_fn = bus_map.get(fn, [])
    if not buses_for_fn:
        continue

    red_boxes    = []
    orange_boxes = []
    red_vtypes   = []

    for ann in trucks:
        coco_bbox = tuple(map(float, ann["bbox"]))
        matched   = False
        for bus in buses_for_fn:
            iou = _bbox_iou(coco_bbox, bus["bbox"])
            if iou >= IOU_GATE:
                red_boxes.append(coco_bbox)
                red_vtypes.append(bus["vtype"])
                matched = True
                break
        if not matched:
            orange_boxes.append(coco_bbox)

    if not red_boxes or not orange_boxes:
        continue

    # rank by total area of red (bus) boxes — largest buses first
    bus_area = sum(b[2] * b[3] for b in red_boxes)
    records.append(dict(
        fn          = fn,
        iid         = iid,
        disk_path   = disk_path,
        src_w       = src_w,
        src_h       = src_h,
        orange_raw  = orange_boxes,
        red_raw     = red_boxes,
        red_vtypes  = red_vtypes,
        bus_area    = bus_area,
    ))

records.sort(key=lambda r: -r["bus_area"])

# deduplicate by image scene to avoid near-duplicate frames
seen_scenes: set[str] = set()
candidates = []
for rec in records:
    # extract scene from path, e.g. "scene_000086"
    parts = Path(rec["fn"]).parts
    scene = next((p for p in parts if p.startswith("scene_")), rec["fn"])
    if scene in seen_scenes:
        continue
    seen_scenes.add(scene)
    candidates.append(rec)
    if len(candidates) == N_CANDS:
        break

if len(candidates) < N_CANDS:
    raise RuntimeError(
        f"Only {len(candidates)} valid frames found (need {N_CANDS}). "
        "Loosen AREA_GATE or IOU_GATE."
    )

print(f"Selected {len(candidates)} candidates:")
for i, c in enumerate(candidates):
    print(f"  [{i:02d}] bus_area={c['bus_area']:,.0f}  "
          f"n_orange={len(c['orange_raw'])}  n_red={len(c['red_raw'])}  "
          f"vtypes={c['red_vtypes']}  {c['fn'][-55:]}")

# ── export ─────────────────────────────────────────────────────────────────────
print("\nExporting PNGs …")
meta_rows = []

for k, rec in enumerate(candidates):
    orange_scaled = [_scale_box(list(b), rec["src_w"], rec["src_h"])
                     for b in rec["orange_raw"]]
    red_scaled    = [_scale_box(list(b), rec["src_w"], rec["src_h"])
                     for b in rec["red_raw"]]

    out_path = OUT_DIR / f"taxonomy_collapse_candidate_{k:02d}.png"
    _export_frame(
        rec["disk_path"],
        orange_scaled,
        red_scaled,
        out_path,
        rec["src_w"],
        rec["src_h"],
    )
    print(f"  Saved: {out_path.name}")

    # ── validation: confirm every red box has IoU >= IOU_GATE against a COCO box
    for i, (rb, rv) in enumerate(zip(rec["red_raw"], rec["red_vtypes"])):
        truck_bboxes = [tuple(map(float, a["bbox"])) for a in id2anns[rec["iid"]]
                        if int(a["category_id"]) == 3 and float(a["area"]) > AREA_GATE]
        max_iou = max((_bbox_iou(rb, t) for t in truck_bboxes), default=0.0)
        if max_iou < IOU_GATE:
            raise RuntimeError(
                f"[FAIL] candidate {k:02d} red box {i} IoU={max_iou:.4f} "
                f"< {IOU_GATE} — not a valid COCO annotation match."
            )

    meta_rows.append({
        "candidate_idx":  k,
        "image_id":       rec["iid"],
        "file_name":      rec["fn"],
        "n_orange_trucks": len(rec["orange_raw"]),
        "n_red_buses":    len(rec["red_raw"]),
        "bus_vtypes":     "|".join(rec["red_vtypes"]),
        "bus_area_px2":   int(rec["bus_area"]),
        "output_png":     str(out_path),
    })

# ── metadata CSV ───────────────────────────────────────────────────────────────
csv_path = OUT_DIR / "metadata_updated.csv"
with open(csv_path, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(meta_rows[0].keys()))
    writer.writeheader()
    writer.writerows(meta_rows)

print(f"\nAudit trail: {csv_path}")
print("Done.")
