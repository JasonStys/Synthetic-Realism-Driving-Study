"""Shared YOLO label lines + COCO path helpers for BTL export scripts."""
from __future__ import annotations

from pathlib import Path
from typing import Optional


def bbox_xyxy_to_yolo_line(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    img_w: int,
    img_h: int,
    class_id: int,
) -> Optional[str]:
    w = max(0.0, x_max - x_min)
    h = max(0.0, y_max - y_min)
    if w <= 1 or h <= 1:
        return None
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    cx_n = cx / max(img_w, 1)
    cy_n = cy / max(img_h, 1)
    w_n = w / max(img_w, 1)
    h_n = h / max(img_h, 1)
    if not (0 <= cx_n <= 1 and 0 <= cy_n <= 1 and w_n > 0 and h_n > 0):
        return None
    return f"{class_id} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f}"


def bbox_coco_xywh_to_yolo_line(
    x: float,
    y: float,
    bw: float,
    bh: float,
    img_w: int,
    img_h: int,
    class_id: int,
) -> Optional[str]:
    """COCO bbox is top-left x,y and width,height (usually absolute pixels)."""
    if bw <= 1 or bh <= 1:
        return None
    # Heuristic: if all coords are in [0,1], treat as normalized COCO (rare)
    if max(abs(x), abs(y), abs(bw), abs(bh)) <= 1.0:
        x1, y1 = x * img_w, y * img_h
        x2, y2 = (x + bw) * img_w, (y + bh) * img_h
    else:
        x1, y1 = x, y
        x2, y2 = x + bw, y + bh
    return bbox_xyxy_to_yolo_line(x1, y1, x2, y2, img_w, img_h, class_id)


def resolve_coco_image_path(img_root: Path, file_name: str) -> Path:
    """Match tarConvert / three_way_notebook_main resolution."""
    rel = Path(str(file_name).replace("\\", "/"))
    if len(rel.parts) > 2:
        rel = Path(*rel.parts[2:])
    return img_root / rel


def write_dataset_yaml(out_dir: Path, names: tuple[str, str, str] = ("Car", "Pedestrian", "Truck")) -> None:
    yaml_text = f"""# BTL 3-class YOLO dataset (generated)
path: {out_dir.resolve().as_posix()}
train: images/train
val: images/val

names:
  0: {names[0]}
  1: {names[1]}
  2: {names[2]}
nc: 3
"""
    (out_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
