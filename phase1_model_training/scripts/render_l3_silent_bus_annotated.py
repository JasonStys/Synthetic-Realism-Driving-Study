#!/usr/bin/env python3
"""
1x2 L3 figure: silent-bus exemplar (dashed bus from ``silent_bus_anomaly.json``,
3-class COCO as solid) vs. control (3-class COCO only). Writes PNG + PDF.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from export_l3_silent_bus_pair import (  # noqa: E402
    _affected_exemplar_path,
    _affected_paths,
    _clean_exemplar_path,
)


def _load_palette_full(repo: Path) -> dict:
    return json.loads(
        (repo / "phase1_model_training" / "configs" / "btl_figure_palette.json").read_text()
    )


def _inst_for_path(silent: dict, rel_path: str) -> dict:
    mat: list[dict] = []
    for inst in silent["instances"]:
        p = (
            f"Datasets/synthetic/RealDriveSim/images__{inst['split']}/"
            f"rgb/{inst['scene']}/CS_FRONT/{inst['frame_ts']}.png"
        )
        if p == rel_path:
            mat.append(inst)
    if not mat:
        raise RuntimeError(f"No silent_bus instance for {rel_path}")
    return max(mat, key=lambda x: int(x.get("area_px2", 0)))


def _anns_by_filename(coco: dict, file_name: str) -> list[dict]:
    im = next((i for i in coco["images"] if i["file_name"] == file_name), None)
    if im is None:
        return []
    iid = int(im["id"])
    return [a for a in coco["annotations"] if int(a["image_id"]) == iid]


def _main_clean(
    repo: Path,
    out: Path,
    aff_fn: str,
    cln_fn: str,
    silent: dict,
    coco: dict,
    pal: dict,
    bus_edge: str,
) -> int:
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib import image as mpimg
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    inst = _inst_for_path(silent, aff_fn)
    bx, by, bw, bh = (float(t) for t in inst["box_xywh"])

    img_a = mpimg.imread(str(repo / aff_fn))
    img_c = mpimg.imread(str(repo / cln_fn))
    h_a, w_a = int(img_a.shape[0]), int(img_a.shape[1])
    an_a = _anns_by_filename(coco, aff_fn)
    an_c = _anns_by_filename(coco, cln_fn)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.16, 3.35), gridspec_kw={"wspace": 0.05})

    def cocos(ax, c_ann) -> None:
        for a in c_ann:
            cid = str(int(a["category_id"]))
            x, y, w, h2 = (float(t) for t in a["bbox"])
            e = pal[cid]["edge"]
            lab = pal[cid].get("short", pal[cid].get("label", cid))
            ax.add_patch(Rectangle((x, y), w, h2, linewidth=2.0, edgecolor=e, facecolor="none", zorder=2))
            t = ax.text(
                x,
                max(2, y - 3),
                lab,
                color=e,
                fontsize=6.0,
                fontweight="bold",
                zorder=3,
            )
            t.set_path_effects([pe.withStroke(linewidth=1.0, foreground="white")])

    ax0.imshow(img_a)
    ax0.margins(0)
    ax0.set_title(
        "(a) Silent-bus: solid = 3-class COCO, dashed = raw bus (Phase~0 JSON)",
        fontsize=6.8,
        pad=4,
        loc="left",
    )
    ax0.set_axis_off()
    cocos(ax0, an_a)
    ax0.add_patch(
        Rectangle(
            (bx, by), bw, bh, linewidth=2.4, edgecolor=bus_edge, facecolor="none",
            linestyle="--", zorder=4,
        )
    )
    tbus = ax0.text(
        min(bx + 0.1 * w_a, 0.35 * w_a), min(by + 0.2 * bh, 0.35 * h_a),
        "Unlabeled in 3-cl. (bus)",
        color=bus_edge, fontsize=6, fontweight="bold", zorder=5,
    )
    tbus.set_path_effects([pe.withStroke(linewidth=1.0, foreground="white")])

    ax1.imshow(img_c)
    ax1.margins(0)
    ax1.set_title(
        "(b) Control (not in 454 silent-bus paths) — 3-cl. COCO if present",
        fontsize=6.8,
        pad=4,
        loc="left",
    )
    ax1.set_axis_off()
    cocos(ax1, an_c)

    leg = [
        Line2D([0], [0], color=pal["1"]["edge"], lw=2, label="Car (COCO)"),
        Line2D([0], [0], color=pal["2"]["edge"], lw=2, label="Ped. (COCO)"),
        Line2D([0], [0], color=pal["3"]["edge"], lw=2, label="Truck (COCO)"),
        Line2D([0], [0], color=bus_edge, lw=2, linestyle="--", label="Raw bus (anomaly)"),
    ]
    leg_obj = fig.legend(
        handles=leg, loc="lower center", ncol=2, fontsize=6.5, frameon=True, bbox_to_anchor=(0.5, 0.02)
    )
    fig.subplots_adjust(bottom=0.2, top=0.9)

    stem = "l3_silent_bus_exemplar_annotated"
    for ext in ("png", "pdf"):
        p = out / f"{stem}.{ext}"
        kwargs: dict = {"bbox_inches": "tight", "pad_inches": 0.1}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(p, **kwargs, bbox_extra_artists=(leg_obj,))
        print("Wrote", p)
    plt.close(fig)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    repo = args.repo_root
    out = args.out_dir or (repo / "phase1_model_training/results/plots/stage1_training")
    out.mkdir(parents=True, exist_ok=True)
    full = _load_palette_full(repo)
    pal = full["classes"]
    bus_edge = full["silent_bus_anomaly"]["edge"]
    silent = json.loads((repo / "phase0_data_prep/results/silent_bus_anomaly.json").read_text())
    coco = json.loads((repo / "Datasets/cache/btl/phase0_final/realdrivesim/train_coco.json").read_text())
    aff = _affected_paths(silent)
    aff_fn = _affected_exemplar_path(silent, coco, repo)
    cln_fn = _clean_exemplar_path(aff, coco, repo)
    return _main_clean(repo, out, aff_fn, cln_fn, silent, coco, pal, bus_edge)


if __name__ == "__main__":
    raise SystemExit(main())
