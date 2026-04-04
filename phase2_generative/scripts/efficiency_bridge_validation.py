"""
Efficiency Bridge Validation — Informational ROI Comparison
============================================================
Compares the mAP recovery per real-data image across five foundation variants:

    A  L3 RGB-only            (current baseline)
    B  L3 + LiDAR fusion      (verified boxes, T>=5)
    C  L3 + DSI alignment     (S* applied, no L4 data)
    D  L4 Generative          (SD v1.5 + S* + WordNet, no L3 LiDAR)
    E  L3 + L4 joint          (combined 15 078 images)

Informational ROI:
    ROI(V, r) = ΔmAP(V, r) / ΔImages(r)

Critical Realism Threshold:
    Smallest r where ROI(V, r) < efficiency_bridge_gain_threshold (1% / 100 imgs)

Usage (after Stage 2 runs are complete):
    python phase2_generative/scripts/efficiency_bridge_validation.py \
        --results_dir phase2_generative/outputs/bridge_validation \
        [--plot]

During protocol design (pre-training), run in --mock mode to validate
the comparison framework with simulated mAP curves:
    python phase2_generative/scripts/efficiency_bridge_validation.py --mock [--plot]
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np

WORKSPACE = pathlib.Path(__file__).resolve().parents[2]

# Reference baselines from protocol.yaml
MAP_BASELINE_RGB_ONLY   = 0.443   # L3 RGB-only, r=0  (44.3%)
MAP_TARGET_LIDAR_FUSION = 0.629   # L3 LiDAR-verified target (62.9%)
BRIDGE_GAIN_THRESHOLD   = 0.010   # 1.0% mAP per 100 images
REAL_IMAGES_PER_INCREMENT = 754   # 10% of 7539

INCREMENTS   = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ARCHITECTURES = ["yolov8", "yolov10", "faster_rcnn", "dino"]

VARIANTS = {
    "A": "L3 RGB-only",
    "B": "L3 + LiDAR fusion",
    "C": "L3 + DSI alignment",
    "D": "L4 Generative (SD v1.5)",
    "E": "L3 + L4 joint",
}


# ---------------------------------------------------------------------------
# Mock mAP curve generator (for protocol validation pre-training)
# ---------------------------------------------------------------------------
def _mock_map_curve(
    variant:      str,
    architecture: str,
    seed:         int = 0,
) -> list[float]:
    """
    Simulates a plausible mAP50 curve over INCREMENTS [0.0 … 1.0].
    Anchored at MAP_BASELINE_RGB_ONLY (r=0) with variant-specific saturation.
    NOT a prediction — used only to validate the comparison framework.
    """
    rng   = np.random.default_rng(seed + hash(variant + architecture) % 10000)
    noise = rng.normal(0, 0.008, len(INCREMENTS))

    # Saturation asymptotes (hypothesised — to be replaced with real results)
    sat = {
        "A": MAP_TARGET_LIDAR_FUSION - 0.06,   # 56.9% — limited by no LiDAR
        "B": MAP_TARGET_LIDAR_FUSION,           # 62.9% — full LiDAR target
        "C": MAP_TARGET_LIDAR_FUSION - 0.02,   # 60.9% — DSI helps but no LiDAR
        "D": MAP_TARGET_LIDAR_FUSION - 0.03,   # 59.9% — pure generative
        "E": MAP_TARGET_LIDAR_FUSION + 0.015,  # 64.4% — L3+L4 combined
    }[variant]

    arch_factor = {"yolov8": 1.00, "yolov10": 0.97, "faster_rcnn": 0.95, "dino": 1.02}
    sat *= arch_factor[architecture]

    # Logistic growth from baseline to saturation
    k     = 8.0   # growth rate
    x0    = 0.4   # inflection point
    curve = []
    for r in INCREMENTS:
        m = MAP_BASELINE_RGB_ONLY + (sat - MAP_BASELINE_RGB_ONLY) / (1 + math.exp(-k * (r - x0)))
        curve.append(round(float(m) + float(noise[INCREMENTS.index(r)]), 4))

    # Clamp to [0, 1]
    return [max(0.0, min(1.0, v)) for v in curve]


# ---------------------------------------------------------------------------
# ROI calculation
# ---------------------------------------------------------------------------
def compute_roi(map_curve: list[float]) -> list[float]:
    """
    ROI(r) = ΔmAP(r) / ΔImages(r)
    Returns list aligned with INCREMENTS[1:] (r=0 has no ROI).
    """
    roi = []
    for i in range(1, len(INCREMENTS)):
        delta_map    = map_curve[i] - map_curve[i - 1]
        delta_images = REAL_IMAGES_PER_INCREMENT  # fixed 754 per 10% increment
        # Expressed as mAP gain per 100 images
        roi.append(round(delta_map / delta_images * 100, 5))
    return roi


def find_crt(roi_values: list[float]) -> float | None:
    """
    Critical Realism Threshold: smallest r where ROI < BRIDGE_GAIN_THRESHOLD.
    Returns the increment fraction or None if never crossed.
    """
    for i, roi in enumerate(roi_values):
        if roi < BRIDGE_GAIN_THRESHOLD:
            return INCREMENTS[i + 1]
    return None


# ---------------------------------------------------------------------------
# Result loader (real results from Stage 2 run logs)
# ---------------------------------------------------------------------------
def load_real_results(results_dir: pathlib.Path) -> dict:
    """
    Loads per-variant, per-architecture mAP curves from Stage 2 run logs.
    Expected file: {results_dir}/{variant}_{architecture}.json
    Format: {"increments": [...], "map50": [...]}
    """
    results = {v: {} for v in VARIANTS}
    for v in VARIANTS:
        for arch in ARCHITECTURES:
            p = results_dir / f"{v}_{arch}.json"
            if p.exists():
                with open(p) as f:
                    data = json.load(f)
                results[v][arch] = data["map50"]
            else:
                results[v][arch] = None
    return results


# ---------------------------------------------------------------------------
# Statistical test (Wilcoxon signed-rank across architectures)
# ---------------------------------------------------------------------------
def wilcoxon_test(a_vals: list[float], b_vals: list[float]) -> float:
    """
    Approximate Wilcoxon signed-rank p-value for paired samples.
    Uses normal approximation (valid for n>=6).
    """
    diffs  = [a - b for a, b in zip(a_vals, b_vals) if a - b != 0]
    n      = len(diffs)
    if n == 0:
        return 1.0
    ranks  = sorted(range(n), key=lambda i: abs(diffs[i]))
    w_plus = sum(i + 1 for i, d in enumerate(sorted(diffs, key=abs)) if d > 0)
    mu     = n * (n + 1) / 4
    sigma  = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z      = (w_plus - mu) / sigma if sigma > 0 else 0.0
    # Two-tailed p-value via normal approximation
    import math as _m
    p = 2 * (1 - 0.5 * (1 + _m.erf(abs(z) / _m.sqrt(2))))
    return round(p, 4)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------
def generate_report(results: dict, mock: bool) -> dict:
    """
    Computes ROI, CRT, and hypothesis test for all variants.
    """
    report = {
        "mode":       "mock (protocol validation)" if mock else "real Stage-2 results",
        "increments": INCREMENTS,
        "bridge_gain_threshold_pct_per_100imgs": BRIDGE_GAIN_THRESHOLD,
        "real_images_per_increment": REAL_IMAGES_PER_INCREMENT,
        "reference_baselines": {
            "L3_rgb_only_mAP50_r0":     MAP_BASELINE_RGB_ONLY,
            "L3_lidar_fusion_target":   MAP_TARGET_LIDAR_FUSION,
        },
        "variants": {},
        "hypothesis_test": {},
        "efficiency_bridge_verdict": {},
    }

    # Per-variant summary
    for v, label in VARIANTS.items():
        arch_curves = results[v]
        variant_data = {"label": label, "architectures": {}, "mean_map50": [], "roi": []}

        all_curves = []
        for arch in ARCHITECTURES:
            curve = arch_curves.get(arch)
            if curve is None:
                continue
            roi    = compute_roi(curve)
            crt    = find_crt(roi)
            arch_d = {"map50": curve, "roi": roi, "crt_r": crt}
            variant_data["architectures"][arch] = arch_d
            all_curves.append(curve)

        if all_curves:
            mean_curve = [round(sum(c[i] for c in all_curves) / len(all_curves), 4)
                          for i in range(len(INCREMENTS))]
            mean_roi   = compute_roi(mean_curve)
            mean_crt   = find_crt(mean_roi)
            variant_data["mean_map50"] = mean_curve
            variant_data["roi"]        = mean_roi
            variant_data["mean_crt_r"] = mean_crt
            variant_data["map50_at_r0"]   = mean_curve[0]
            variant_data["map50_at_r100"] = mean_curve[-1]
            variant_data["total_recovery_pct"] = round(
                (mean_curve[-1] - mean_curve[0]) * 100, 2
            )

        report["variants"][v] = variant_data

    # Hypothesis test: H₀: DSI (C/D) ≤ LiDAR (B) at any r ∈ [0.1, 0.5]
    # Test at increments 0.1…0.5 (indices 1..5)
    for test_v in ["C", "D"]:
        b_data    = report["variants"].get("B", {})
        test_data = report["variants"].get(test_v, {})
        if not b_data.get("mean_map50") or not test_data.get("mean_map50"):
            continue
        b_vals    = b_data["mean_map50"][1:6]    # r=0.1…0.5
        tv_vals   = test_data["mean_map50"][1:6]
        p         = wilcoxon_test(tv_vals, b_vals)
        rejected  = p < 0.05 and all(t > b for t, b in zip(tv_vals, b_vals))
        report["hypothesis_test"][f"H0_DSI_{test_v}_vs_B"] = {
            "p_value":  p,
            "rejected": rejected,
            "note":     (f"H0 rejected: {VARIANTS[test_v]} > L3+LiDAR at r in [0.1,0.5]"
                         if rejected else
                         f"H0 not rejected (p={p}): {VARIANTS[test_v]} <= L3+LiDAR"),
        }

    # Efficiency Bridge Verdict
    best_v    = max(
        (v for v in VARIANTS if report["variants"][v].get("mean_map50")),
        key=lambda v: report["variants"][v].get("map50_at_r100", 0),
        default=None,
    )
    if best_v:
        report["efficiency_bridge_verdict"] = {
            "best_variant":        best_v,
            "best_variant_label":  VARIANTS[best_v],
            "best_mAP50_at_r100":  report["variants"][best_v]["map50_at_r100"],
            "best_crt_r":          report["variants"][best_v].get("mean_crt_r"),
            "lidar_baseline_mAP50": report["variants"].get("B", {}).get("map50_at_r100"),
            "dsi_advantage_pct":   round(
                (report["variants"][best_v]["map50_at_r100"] -
                 report["variants"].get("B", {}).get("map50_at_r100", 0)) * 100, 2
            ) if best_v in ("C", "D", "E") else 0.0,
        }

    return report


# ---------------------------------------------------------------------------
# ASCII table printer
# ---------------------------------------------------------------------------
def print_report(report: dict):
    print("\n" + "=" * 72)
    print("  Efficiency Bridge Validation — Informational ROI Comparison")
    print(f"  Mode: {report['mode']}")
    print("=" * 72)
    print(f"\n  Reference baselines:")
    print(f"    L3 RGB-only (r=0):       {MAP_BASELINE_RGB_ONLY*100:.1f}%")
    print(f"    L3 LiDAR target:         {MAP_TARGET_LIDAR_FUSION*100:.1f}%")
    print(f"    Bridge threshold:        {BRIDGE_GAIN_THRESHOLD:.1f}% mAP / 100 images")

    print(f"\n  {'Variant':<5} {'Label':<30} {'r=0':>6} {'r=50%':>7} {'r=100%':>7} "
          f"{'Recovery':>9} {'CRT':>6}")
    print("  " + "-" * 70)
    for v, label in VARIANTS.items():
        vd = report["variants"].get(v, {})
        if not vd.get("mean_map50"):
            print(f"  {v:<5} {label:<30} {'(no data)':>31}")
            continue
        r0     = vd["map50_at_r0"]   * 100
        r50    = vd["mean_map50"][5] * 100   # index 5 = r=0.5
        r100   = vd["map50_at_r100"] * 100
        recov  = vd["total_recovery_pct"]
        crt    = vd.get("mean_crt_r")
        crt_s  = f"{crt:.0%}" if crt else "never"
        print(f"  {v:<5} {label:<30} {r0:>5.1f}%  {r50:>5.1f}%  {r100:>5.1f}%  "
              f"{recov:>7.1f}pp  {crt_s:>6}")

    print(f"\n  Hypothesis tests (H0: DSI <= LiDAR at r in [0.1, 0.5]):")
    for key, ht in report["hypothesis_test"].items():
        status = "REJECTED" if ht["rejected"] else "not rejected"
        print(f"    {key:30s}  p={ht['p_value']:.4f}  {status}")
        print(f"      {ht['note']}")

    verdict = report.get("efficiency_bridge_verdict", {})
    if verdict:
        print(f"\n  Efficiency Bridge Verdict:")
        print(f"    Best variant:   {verdict['best_variant_label']}")
        print(f"    Best mAP@r=100: {verdict['best_mAP50_at_r100']*100:.1f}%")
        print(f"    CRT:            {verdict['best_crt_r']}")
        if verdict.get("dsi_advantage_pct", 0) > 0:
            print(f"    DSI advantage:  +{verdict['dsi_advantage_pct']:.1f}pp over LiDAR baseline")
    print()


# ---------------------------------------------------------------------------
# Optional plot
# ---------------------------------------------------------------------------
def plot_report(report: dict, out_dir: pathlib.Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not available — skipping plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = {"A": "#9E9E9E", "B": "#2196F3", "C": "#FF9800", "D": "#4CAF50", "E": "#9C27B0"}

    # Left: mAP curves
    ax = axes[0]
    for v, label in VARIANTS.items():
        vd = report["variants"].get(v, {})
        if not vd.get("mean_map50"):
            continue
        x = [r * 100 for r in INCREMENTS]
        y = [m * 100 for m in vd["mean_map50"]]
        ax.plot(x, y, "o-", color=colors[v], label=f"{v}: {label}", linewidth=2, markersize=4)
    ax.axhline(MAP_TARGET_LIDAR_FUSION * 100, color="#2196F3", linestyle="--",
               alpha=0.5, label="LiDAR target (62.9%)")
    ax.axhline(MAP_BASELINE_RGB_ONLY * 100, color="#9E9E9E", linestyle=":",
               alpha=0.5, label="RGB-only baseline (44.3%)")
    ax.set_xlabel("Real data increment (%)")
    ax.set_ylabel("mAP50 (%)")
    ax.set_title("mAP50 vs Real Data Increment\n(mean across 4 architectures)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Right: ROI curves
    ax = axes[1]
    roi_increments = [r * 100 for r in INCREMENTS[1:]]
    for v, label in VARIANTS.items():
        vd = report["variants"].get(v, {})
        if not vd.get("roi"):
            continue
        ax.plot(roi_increments, vd["roi"], "s-", color=colors[v],
                label=f"{v}: {label}", linewidth=2, markersize=4)
    ax.axhline(BRIDGE_GAIN_THRESHOLD, color="red", linestyle="--",
               label=f"Bridge threshold ({BRIDGE_GAIN_THRESHOLD}% / 100 imgs)", linewidth=1.5)
    ax.set_xlabel("Real data increment (%)")
    ax.set_ylabel("ROI (mAP gain % per 100 real images)")
    ax.set_title("Informational ROI\n(Critical Realism Threshold = first crossing)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    mode_tag = "mock" if "mock" in report["mode"] else "real"
    fig.suptitle(f"Efficiency Bridge Validation — BTL++ ({mode_tag})",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()

    out_path = out_dir / f"efficiency_bridge_{mode_tag}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Plot saved: {out_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Efficiency Bridge Validation")
    parser.add_argument("--results_dir", type=pathlib.Path,
                        default=WORKSPACE / "phase2_generative/outputs/bridge_validation")
    parser.add_argument("--mock", action="store_true",
                        help="Use simulated mAP curves (protocol validation mode)")
    parser.add_argument("--plot", action="store_true",
                        help="Save comparison plot to results_dir")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)

    if args.mock:
        print("Running in MOCK mode — simulated mAP curves for framework validation")
        results = {
            v: {
                arch: _mock_map_curve(v, arch, seed=i * 10 + j)
                for j, arch in enumerate(ARCHITECTURES)
            }
            for i, v in enumerate(VARIANTS)
        }
    else:
        results = load_real_results(args.results_dir)
        any_real = any(
            results[v][arch] is not None
            for v in VARIANTS for arch in ARCHITECTURES
        )
        if not any_real:
            print("No real results found. Run with --mock to validate the framework.")
            print(f"Expected files: {args.results_dir}/{{A-E}}_{{arch}}.json")
            sys.exit(1)

    report = generate_report(results, mock=args.mock)
    print_report(report)

    # Save JSON report
    out_json = args.results_dir / ("mock_report.json" if args.mock else "real_report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved: {out_json}")

    if args.plot:
        plot_report(report, args.results_dir)


if __name__ == "__main__":
    main()
