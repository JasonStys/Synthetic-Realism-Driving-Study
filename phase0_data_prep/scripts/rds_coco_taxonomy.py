"""
Mine Cosmos / RealDriveSim 2D ``class_id`` → BTL COCO ``category_id`` (1,2,3)
from the existing ``realdrivesim_train_coco.json`` + parallel ``labels_2d`` zips.

Also provides heuristics for class_ids absent from the legacy 20k export.
"""
from __future__ import annotations

import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def _bbox_xywh_to_xyxy(b: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = b
    return x, y, x + w, y + h


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    u = aa + ba - inter + 1e-9
    return inter / u


def _label_key_from_image_file_name(file_name: str) -> tuple[str, str] | None:
    """Return (bounding_box_2d/.../CS_FRONT, timestamp_stem) for zip lookup."""
    rel = Path(str(file_name).replace("\\", "/"))
    parts = rel.parts
    if len(parts) < 2:
        return None
    sub = "/".join(parts[2:]) if len(parts) > 2 else str(rel)
    psub = Path(sub)
    parts = sub.split("/")
    try:
        idx = next(i for i, p in enumerate(parts) if p.startswith("scene_"))
    except StopIteration:
        return None
    bbox_rel = "bounding_box_2d/" + "/".join(parts[idx:])
    stem = psub.stem
    parent = str(Path(bbox_rel).parent).replace("\\", "/")
    return parent, stem


def mine_class_id_to_category(
    coco_path: Path,
    label_zip: Path,
    max_anns: int = 25_000,
) -> tuple[dict[int, int], Counter[tuple[int, int]]]:
    """
    Return (majority_vote class_id -> category_id 1|2|3, raw pair counts).
    category_id in COCO must be 1=car, 2=ped, 3=truck (0 ignored).
    """
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    img_by_id = {im["id"]: im for im in data["images"]}

    zf = zipfile.ZipFile(label_zip, "r")
    # Index json members by (parent_dir, timestamp_prefix)
    by_key: dict[tuple[str, str], str] = {}
    for name in zf.namelist():
        if not name.endswith(".json") or "__MACOSX" in name:
            continue
        name = name.replace("\\", "/")
        p = Path(name)
        parent = str(p.parent).replace("\\", "/")
        stem_full = p.stem
        if "_" not in stem_full:
            continue
        ts = stem_full.split("_", 1)[0]
        by_key[(parent, ts)] = name

    raw_cache: dict[int, dict] = {}

    def _raw_for_image(im: dict) -> dict | None:
        iid = im["id"]
        if iid in raw_cache:
            return raw_cache[iid]
        key = _label_key_from_image_file_name(im.get("file_name", ""))
        if not key:
            return None
        parent, ts = key
        jname = by_key.get((parent, ts))
        if not jname:
            return None
        raw_cache[iid] = json.loads(zf.read(jname))
        return raw_cache[iid]

    votes: dict[int, list[int]] = defaultdict(list)
    counts: Counter[tuple[int, int]] = Counter()
    n_done = 0
    for ann in data["annotations"]:
        if max_anns and n_done >= max_anns:
            break
        cat = int(ann["category_id"])
        if cat not in (1, 2, 3):
            continue
        im = img_by_id.get(ann["image_id"])
        if not im:
            continue
        raw = _raw_for_image(im)
        if not raw:
            continue
        coco_bb = [float(v) for v in ann["bbox"]]
        coco_xyxy = _bbox_xywh_to_xyxy(coco_bb)
        best_iou = 0.0
        best_cid: int | None = None
        for ra in raw.get("annotations", []):
            b = ra.get("box") or {}
            rx, ry = float(b.get("x", 0)), float(b.get("y", 0))
            rw, rh = float(b.get("w", 0)), float(b.get("h", 0))
            raw_xyxy = (rx, ry, rx + rw, ry + rh)
            iou = _iou_xyxy(coco_xyxy, raw_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_cid = int(ra["class_id"])
        if best_cid is not None and best_iou >= 0.3:
            votes[best_cid].append(cat)
            counts[(best_cid, cat)] += 1
            n_done += 1

    out: dict[int, int] = {}
    for cid, lst in votes.items():
        c = Counter(lst)
        out[cid] = int(c.most_common(1)[0][0])
    return out, counts


def default_heuristic_class_id_map() -> dict[int, int]:
    """
    Fallback for ids not mined from legacy COCO — conservative 3-class mapping.
    Expanded from mined overlap + Cosmos-style semantics (vehicles / VRU / static).
    """
    # Populated by running mine on full COCO; keep minimal static fallbacks here.
    # Unknown dynamic objects → car; static infrastructure → skip at conversion time
    return {
        # mined examples (will be overwritten by mine output file when present)
        5: 1,
        8: 1,
        10: 1,
        13: 1,
        14: 1,
        22: 2,
        30: 1,
        33: 1,
        34: 1,
        36: 1,
        38: 3,  # often poles / static in sample — miner will override
        53: 3,
        63: 1,
        70: 1,
    }


def merge_maps(
    mined: dict[int, int],
    heuristic: dict[int, int],
) -> dict[int, int]:
    m = dict(heuristic)
    m.update(mined)
    return m
