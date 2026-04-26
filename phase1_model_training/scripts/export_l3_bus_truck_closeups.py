#!/usr/bin/env python3
"""
Two *raw* L3 close-up PNGs (no COCO car/ped):

1) Silent-bus *anomaly* (adverse weather exemplar): fixed crop from `silent_bus_anomaly`
   ``box_xywh`` around the raw-sim bus (no 3-cl. bus GT in COCO for that region).

2) *No* silent-bus: largest **truck** in COCO on a path **not** in the 454 anomaly paths — crop
   around the **COCO** truck (proper 3-class “Truck” box).

For manuscript use: you only reference **bus (raw, anomaly JSON)** and **truck (COCO)**; cars/ped
intentionally not drawn.

Optional: ``--with-overlay`` adds a 1x2 figure with *only* dashed bus + truck (no car/ped).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import image as mpimg
from PIL import Image

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from export_l3_silent_bus_pair import (  # noqa: E402
    _affected_exemplar_path,
    _affected_paths,
    _clean_exemplar_path,
)


def _inst_for_path(silent: dict, rel: str) -> dict:
    mat: list[dict] = []
    for inst in silent["instances"]:
        p = (
            f"Datasets/synthetic/RealDriveSim/images__{inst['split']}/"
            f"rgb/{inst['scene']}/CS_FRONT/{inst['frame_ts']}.png"
        )
        if p == rel:
            mat.append(inst)
    if not mat:
        raise RuntimeError(f"No silent_bus instance for {rel}")
    return max(mat, key=lambda x: int(x.get("area_px2", 0)))


def _largest_truck_path_not_affected(
    repo: Path, coco: dict, affected: set[str]
) -> tuple[str, list[float]]:
    id2f = {int(i["id"]): i["file_name"] for i in coco["images"]}
    best: tuple[str, list[float], float] | None = None
    for a in coco["annotations"]:
        if int(a["category_id"]) != 3:  # truck
            continue
        fn = id2f.get(int(a["image_id"]))
        if fn is None or fn in affected or not (repo / fn).is_file():
            continue
        x, y, w, h = (float(t) for t in a["bbox"])
        ar = w * h
        if best is None or ar > best[2]:
            best = (fn, a["bbox"], ar)
    if best is None:
        raise RuntimeError("No COCO truck on a path outside silent-bus 454 (unexpected)")
    return best[0], [float(t) for t in best[1]]


def _pad_crop_xy(
    x: float, y: float, w: float, h: float, W: int, H: int, pad_frac: float
) -> tuple[int, int, int, int]:
    pad = pad_frac * max(w, h)
    x0 = max(0, int(x - pad))
    y0 = max(0, int(y - pad))
    x1 = min(W, int(x + w + pad))
    y1 = min(H, int(y + h + pad))
    return x0, y0, x1, y1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--pad-frac", type=float, default=0.1, help="Pad around box for crop (default 0.1)"
    )
    ap.add_argument(
        "--with-overlay",
        action="store_true",
        help="Also write l3_bus_truck_closeups_annotated.png|pdf (bus dashed, truck solid only).",
    )
    args = ap.parse_args()
    repo = args.repo_root
    out = args.out_dir or (repo / "phase1_model_training/results/plots/stage1_training")
    out.mkdir(parents=True, exist_ok=True)

    palette = json.loads(
        (repo / "phase1_model_training/configs/btl_figure_palette.json").read_text()
    )
    truck_edge = palette["classes"]["3"]["edge"]
    bus_edge = palette["silent_bus_anomaly"]["edge"]

    sb_path = repo / "phase0_data_prep/results/silent_bus_anomaly.json"
    coco_path = repo / "Datasets/cache/btl/phase0_final/realdrivesim/train_coco.json"
    silent = json.loads(sb_path.read_text())
    coco = json.loads(coco_path.read_text())
    aff_set = _affected_paths(silent)
    aff_fn = _affected_exemplar_path(silent, coco, repo)
    inst = _inst_for_path(silent, aff_fn)
    bx, by, bw, bh = (float(t) for t in inst["box_xywh"])
    p_anom = out / "l3_closeup_silent_bus_anomaly_RAW.png"
    p_trk = out / "l3_closeup_truck_no_anomaly_RAW.png"

    im_a = Image.open(repo / aff_fn).convert("RGB")
    Wa, Ha = im_a.size
    a0, a1, a2, a3 = _pad_crop_xy(bx, by, bw, bh, Wa, Ha, args.pad_frac)
    c_anom = im_a.crop((a0, a1, a2, a3))
    c_anom.save(p_anom)
    print("WROTE", p_anom, f"crop=({a0},{a1},{a2},{a3})  source={aff_fn}")

    t_fn, t_bbox = _largest_truck_path_not_affected(repo, coco, aff_set)
    im_t = Image.open(repo / t_fn).convert("RGB")
    Wt, Ht = im_t.size
    tx, ty, tw, th = (float(t) for t in t_bbox)
    b0, b1, b2, b3 = _pad_crop_xy(tx, ty, tw, th, Wt, Ht, args.pad_frac)
    c_trk = im_t.crop((b0, b1, b2, b3))
    c_trk.save(p_trk)
    print("WROTE", p_trk, f"crop=({b0},{b1},{b2},{b3})  source={t_fn}")

    if args.with_overlay:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(6.4, 3.0), gridspec_kw={"wspace": 0.05})
        arr0 = np.asarray(c_anom)
        arr1 = np.asarray(c_trk)
        ax0.imshow(arr0)
        ax0.margins(0)
        ax0.set_title("(a) Silent bus (raw sim; no 3-cl. bus)", fontsize=7, loc="left")
        ax0.set_axis_off()
        bx_r, by_r, bw_r, bh_r = bx - a0, by - a1, bw, bh
        r0 = Rectangle(
            (bx_r, by_r), bw_r, bh_r, linewidth=2, edgecolor=bus_edge, facecolor="none",
            linestyle="--", zorder=2,
        )
        ax0.add_patch(r0)
        t0 = ax0.text(
            bx_r + 4, max(2, by_r - 2), "bus (anomaly report)", color=bus_edge, fontsize=6, fontweight="bold",
        )
        t0.set_path_effects([pe.withStroke(linewidth=0.8, foreground="white")])

        ax1.imshow(arr1)
        ax1.margins(0)
        ax1.set_title("(b) COCO Trk (not in 454 bus-anomaly list)", fontsize=7, loc="left")
        ax1.set_axis_off()
        tr_r0, tr_r1 = tx - b0, ty - b1
        r1 = Rectangle(
            (tr_r0, tr_r1), tw, th, linewidth=2, edgecolor=truck_edge, facecolor="none", zorder=2,
        )
        ax1.add_patch(r1)
        t1 = ax1.text(
            tr_r0 + 3, max(2, tr_r1 - 2), "truck (3-cl. COCO)", color=truck_edge, fontsize=6, fontweight="bold",
        )
        t1.set_path_effects([pe.withStroke(linewidth=0.8, foreground="white")])
        leg = [
            Line2D([0], [0], color=bus_edge, ls="--", lw=2, label="raw bus (silent)"),
            Line2D([0], [0], color=truck_edge, lw=2, label="COCO truck"),
        ]
        fig.legend(handles=leg, loc="lower center", ncol=2, fontsize=6, bbox_to_anchor=(0.5, 0.02))
        for ext in ("png", "pdf"):
            kwargs: dict = {"bbox_inches": "tight", "pad_inches": 0.12}
            if ext == "png":
                kwargs["dpi"] = 300
            fig.savefig(out / f"l3_bus_truck_closeups_annotated.{ext}", **kwargs)
        plt.close(fig)
        print("WROTE", out / "l3_bus_truck_closeups_annotated.png|pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
