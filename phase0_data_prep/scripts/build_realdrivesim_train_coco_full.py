#!/usr/bin/env python3
"""
Build a **full** COCO train JSON for RealDriveSim from native ``bounding_box_2d`` JSON
using ``attributes.vehicle_type`` → BTL 3-class (see ``rds_label_to_unified.py``).

Usage (repo root):

  python phase0_data_prep/scripts/build_realdrivesim_train_coco_full.py --workspace . --count-only

  python phase0_data_prep/scripts/build_realdrivesim_train_coco_full.py --workspace . \\
      --out-json Datasets/cache/realdrivesim_train_coco_full.json
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import zipfile
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parent
if str(_SCRIPT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT))

from rds_label_to_unified import raw_annotation_to_unified  # noqa: E402

_PM = Path(__file__).resolve().parents[2] / "phase1_model_training"
if str(_PM) not in sys.path:
    sys.path.insert(0, str(_PM))


def _png_size(path: Path) -> tuple[int, int] | None:
    try:
        with open(path, "rb") as f:
            sig = f.read(8)
            if sig != b"\x89PNG\r\n\x1a\n":
                return None
            length = struct.unpack(">I", f.read(4))[0]
            ctype = f.read(4)
            if ctype != b"IHDR":
                return None
            data = f.read(length)
            w, h = struct.unpack(">II", data[:8])
            return int(w), int(h)
    except OSError:
        return None


def _png_size_zip(zf: zipfile.ZipFile, member: str) -> tuple[int, int] | None:
    try:
        data = zf.read(member)
        if len(data) < 32 or data[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        pos = 8
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        pos += 4
        if data[pos : pos + 4] != b"IHDR":
            return None
        pos += 4
        w, h = struct.unpack(">II", data[pos : pos + 8])
        return int(w), int(h)
    except Exception:
        return None


def _label_key_from_path(label_path: str) -> tuple[str, str] | None:
    p = Path(str(label_path).replace("\\", "/"))
    parts = p.parts
    try:
        i = parts.index("bounding_box_2d")
    except ValueError:
        return None
    sub = parts[i + 1 : -1]
    scene_cs = "/".join(sub)
    stem = p.stem
    if "_" not in stem:
        return None
    ts = stem.split("_", 1)[0]
    return scene_cs, ts


def _coco_file_name(split_key: str, scene_cs: str, ts: str) -> str:
    if split_key == "normal_weather_sampled":
        rel = f"images__normal_weather_sampled/{scene_cs}/{ts}.png"
    elif split_key == "adverse_weather_batch_1":
        rel = f"images__adverse_weather_batch_1/rgb/{scene_cs}/{ts}.png"
    elif split_key == "adverse_weather_batch_2":
        rel = f"images__adverse_weather_batch_2/rgb/{scene_cs}/{ts}.png"
    else:
        raise ValueError(split_key)
    return f"Datasets/RealDriveSim/{rel}"


def _open_image_zips(rds: Path) -> dict[str, zipfile.ZipFile | None]:
    out: dict[str, zipfile.ZipFile | None] = {}
    for key, zp in (
        ("n", rds / "images__normal_weather_sampled.zip"),
        ("b1", rds / "images__adverse_weather_batch_1.zip"),
        ("b2", rds / "images__adverse_weather_batch_2.zip"),
    ):
        out[key] = zipfile.ZipFile(zp, "r") if zp.is_file() else None
    return out


def _resolve_wh(
    rds: Path,
    split_key: str,
    scene_cs: str,
    ts: str,
    image_zips: dict[str, zipfile.ZipFile | None],
) -> tuple[int, int]:
    if split_key == "normal_weather_sampled":
        disk = rds / "images__normal_weather_sampled" / scene_cs / f"{ts}.png"
        if disk.is_file():
            wh = _png_size(disk)
            if wh:
                return wh
        z = image_zips.get("n")
        member = f"images__normal_weather_sampled/{scene_cs}/{ts}.png".replace("\\", "/")
        if z and member in z.namelist():
            wh = _png_size_zip(z, member)
            if wh:
                return wh
    elif split_key == "adverse_weather_batch_1":
        disk = rds / "images__adverse_weather_batch_1" / "rgb" / scene_cs / f"{ts}.png"
        if disk.is_file():
            wh = _png_size(disk)
            if wh:
                return wh
        z = image_zips.get("b1")
        member = f"rgb/{scene_cs}/{ts}.png".replace("\\", "/")
        if z and member in z.namelist():
            wh = _png_size_zip(z, member)
            if wh:
                return wh
    elif split_key == "adverse_weather_batch_2":
        disk = rds / "images__adverse_weather_batch_2" / "rgb" / scene_cs / f"{ts}.png"
        if disk.is_file():
            wh = _png_size(disk)
            if wh:
                return wh
        z = image_zips.get("b2")
        for member in (
            f"rgb/{scene_cs}/{ts}.png".replace("\\", "/"),
            f"images__adverse_weather_batch_2/rgb/{scene_cs}/{ts}.png".replace("\\", "/"),
        ):
            if z and member in z.namelist():
                wh = _png_size_zip(z, member)
                if wh:
                    return wh
    return 2048, 1024


def main() -> int:
    ap = argparse.ArgumentParser(description="Build full RealDriveSim COCO from 2D JSON labels")
    ap.add_argument("--workspace", type=Path, default=Path("."))
    ap.add_argument("--out-json", type=Path, default=Path("Datasets/cache/realdrivesim_train_coco_full.json"))
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--max-images", type=int, default=0, help="0 = no limit")
    args = ap.parse_args()

    ws = args.workspace.resolve()
    rds = ws / "Datasets/synthetic/RealDriveSim"
    if not rds.is_dir():
        print(f"ERROR: {rds} not found", file=sys.stderr)
        return 1

    splits = (
        ("normal_weather_sampled", "labels_2d__normal_weather_sampled"),
        ("adverse_weather_batch_1", "labels_2d__adverse_weather_batch_1"),
        ("adverse_weather_batch_2", "labels_2d__adverse_weather_batch_2"),
    )

    image_zips = _open_image_zips(rds)

    categories = [
        {"id": 1, "name": "car", "supercategory": "vehicle"},
        {"id": 2, "name": "pedestrian", "supercategory": "person"},
        {"id": 3, "name": "truck", "supercategory": "vehicle"},
    ]

    images: list[dict] = []
    annotations: list[dict] = []
    image_id = 1
    ann_id = 1
    seen_fn: set[str] = set()
    n_skip_parse = 0
    n_skip_no_box = 0

    for split_key, label_dir_name in splits:
        members: list[str] = []
        root = rds / label_dir_name
        if root.is_dir():
            for p in sorted(root.rglob("*.json")):
                if "bounding_box_2d" not in str(p):
                    continue
                try:
                    rel = p.relative_to(root).as_posix()
                except ValueError:
                    continue
                members.append(rel)
        zp = rds / f"{label_dir_name}.zip"
        if zp.is_file():
            with zipfile.ZipFile(zp, "r") as zf:
                for m in sorted(zf.namelist()):
                    if not m.endswith(".json") or "__MACOSX" in m:
                        continue
                    if "bounding_box_2d" not in m:
                        continue
                    m_norm = m.replace("\\", "/")
                    if m_norm not in members:
                        members.append(m_norm)

        label_zip_path = rds / f"{label_dir_name}.zip"
        zf_labels: zipfile.ZipFile | None = None
        zf_member_set: set[str] = set()
        if label_zip_path.is_file():
            zf_labels = zipfile.ZipFile(label_zip_path, "r")
            zf_member_set = set(zf_labels.namelist())
        try:
            for rel in sorted(set(members)):
                root = rds / label_dir_name
                disk = root / rel
                data = None
                if disk.is_file():
                    try:
                        data = json.loads(disk.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        continue
                elif zf_labels is not None:
                    m = rel.replace("\\", "/")
                    if m not in zf_member_set:
                        continue
                    try:
                        data = json.loads(zf_labels.read(m))
                    except json.JSONDecodeError:
                        continue
                else:
                    continue
                if not data:
                    continue
                parsed = _label_key_from_path(rel)
                if not parsed:
                    n_skip_parse += 1
                    continue
                scene_cs, ts = parsed
                fn = _coco_file_name(split_key, scene_cs, ts)
                if fn in seen_fn:
                    continue

                im_anns: list[dict] = []
                for obj in data.get("annotations", []):
                    u = raw_annotation_to_unified(obj)
                    if u is None:
                        continue
                    uid, _name = u
                    cat_id = int(uid) + 1
                    box = obj.get("box") or {}
                    x, y = float(box.get("x", 0)), float(box.get("y", 0))
                    bw, bh = float(box.get("w", 0)), float(box.get("h", 0))
                    if bw < 2 or bh < 2:
                        continue
                    area = float(obj.get("area", bw * bh))
                    im_anns.append(
                        {
                            "id": ann_id,
                            "image_id": image_id,
                            "category_id": cat_id,
                            "bbox": [x, y, bw, bh],
                            "area": area,
                            "iscrowd": 0,
                        }
                    )
                    ann_id += 1

                if not im_anns:
                    n_skip_no_box += 1
                    continue

                seen_fn.add(fn)
                w, h = _resolve_wh(rds, split_key, scene_cs, ts, image_zips)
                images.append({"id": image_id, "file_name": fn, "width": w, "height": h})
                annotations.extend(im_anns)
                image_id += 1

                if args.max_images and len(images) >= args.max_images:
                    break
        finally:
            if zf_labels is not None:
                zf_labels.close()
        if args.max_images and len(images) >= args.max_images:
            break

    for z in image_zips.values():
        if z:
            z.close()

    print(
        f"images={len(images)} annotations={len(annotations)} "
        f"skip_bad_path={n_skip_parse} skip_no_3cls_box={n_skip_no_box}"
    )

    if args.count_only:
        return 0

    out = {
        "info": {
            "description": "RealDriveSim full train — bounding_box_2d + vehicle_type → BTL 3-class",
            "version": "1.0",
        },
        "licenses": [],
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }
    outp = (ws / args.out_json).resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"Wrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
