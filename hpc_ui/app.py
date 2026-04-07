# -*- coding: utf-8 -*-
"""
BTL++ HPC Command Center
========================
Streamlit dashboard for monitoring and controlling the BTL++ research pipeline.

Launch (on GPU node, from repo root):
    streamlit run hpc_ui/app.py --server.port 8501
Then SSH tunnel from local:
    ssh -L 8501:localhost:8501 peter337@hpc-login.cm.cluster
"""

from __future__ import annotations

from html import escape as html_escape
import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_OUTPUTS = REPO_ROOT / "phase1_model_training" / "outputs" / "pilot"
FOUNDATION_OUTPUTS = REPO_ROOT / "phase1_model_training" / "outputs" / "foundation"
WANDB_RUN_IDS_DIR = REPO_ROOT / "phase1_model_training" / "outputs" / "wandb_run_ids"
ADAPT_OUTPUTS = REPO_ROOT / "phase1_model_training" / "outputs" / "adaptation"
PHASE0_ROOT = REPO_ROOT / "Datasets" / "cache" / "btl" / "phase0_final"
KITTI_ROOT = REPO_ROOT / "Datasets" / "real" / "kitti" / "training"

ARCHS = ["yolov8", "yolov10", "faster_rcnn", "dino"]
LEVELS = ["L1", "L2", "L3"]
LEVEL_NAMES = {"L1": "Synscapes (L1)", "L2": "UrbanSyn (L2)", "L3": "RealDriveSim (L3)"}
DATASETS = ["kitti", "cityscapes", "bdd100k"]
INCREMENTS = list(range(0, 101, 10))   # 0..100 in 10% steps → 11 values
ROI_GATE_PP = 2.0
TARGET_POOL = 7539

PILOT_SCRIPT = REPO_ROOT / "phase1_model_training" / "train" / "btl_stage1_pilot.py"
FOUNDATION_SCRIPT = REPO_ROOT / "phase1_model_training" / "train" / "btl_stage1_foundation.py"
BRIDGE_SCRIPT = REPO_ROOT / "phase1_model_training" / "train" / "btl_bridge_surgery.py"
STAGE2_SCRIPT = REPO_ROOT / "phase1_model_training" / "train" / "btl_stage2_adaptation.py"

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="BTL++ HPC Command Center",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _has_local_nvidia_gpu() -> bool:
    """True if this machine exposes a GPU device (login nodes usually do not)."""
    return Path("/dev/nvidia0").exists()


def _gpu_info() -> dict:
    """Parse nvidia-smi into structured info."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=5, text=True,
        )
        gpus = []
        for i, line in enumerate(out.strip().splitlines()):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append({
                    "id": i,
                    "name": parts[0],
                    "mem_total_mb": int(parts[1]),
                    "mem_used_mb": int(parts[2]),
                    "mem_free_mb": int(parts[3]),
                    "temp_c": int(parts[4]),
                    "util_pct": int(parts[5]),
                })
        return {"ok": True, "gpus": gpus}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _check_pool(level: str) -> dict:
    """Check COCO annotation pool size for a given level."""
    level_dir = level.lower().replace("l1", "synscapes").replace("l2", "urbansyn").replace("l3", "realdrivesim")
    # map L1/L2/L3 to folder names
    folder_map = {"L1": "synscapes", "L2": "urbansyn", "L3": "realdrivesim"}
    coco_path = PHASE0_ROOT / folder_map[level] / "train_coco.json"
    if not coco_path.exists():
        return {"ok": False, "path": str(coco_path), "n_images": 0, "n_anns": 0}
    try:
        data = json.loads(coco_path.read_bytes())
        return {
            "ok": True,
            "path": str(coco_path),
            "n_images": len(data.get("images", [])),
            "n_anns": len(data.get("annotations", [])),
        }
    except Exception as e:
        return {"ok": False, "path": str(coco_path), "error": str(e), "n_images": 0, "n_anns": 0}


def _load_pilot_report(arch: str, level: str) -> Optional[dict]:
    path = PILOT_OUTPUTS / f"{arch}_{level}_pilot_report.json"
    if path.exists():
        try:
            return json.loads(path.read_bytes())
        except Exception:
            return None
    return None


def _tail_log(log_path: Path, n: int = 60) -> str:
    if not log_path.exists():
        return ""
    try:
        lines = log_path.read_text(errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def _parse_epoch_losses(log_text: str, prefix: str = "SYN") -> list[tuple[int, float]]:
    """Extract epoch/loss pairs from log text. prefix: SYN, ADAPT, BASE."""
    pattern = rf"\[{prefix} Epoch\s+(\d+)/\d+\]\s+loss=([\d.]+)"
    return [(int(m.group(1)), float(m.group(2))) for m in re.finditer(pattern, log_text)]


def _parse_nan_events(log_text: str) -> int:
    return len(re.findall(r"\[NaN WATCHDOG\]", log_text))


def _foundation_log(arch: str, level: str) -> Path:
    return REPO_ROOT / f"foundation_{arch}_{level}.log"


def _pilot_log(arch: str, level: str) -> Path:
    return REPO_ROOT / f"pilot_{arch}_{level}.log"


def _is_process_running(search: str) -> bool:
    try:
        out = subprocess.check_output(["pgrep", "-f", search], stderr=subprocess.DEVNULL, text=True)
        return bool(out.strip())
    except subprocess.CalledProcessError:
        return False
    except FileNotFoundError:
        # pgrep not available (Windows)
        try:
            out = subprocess.check_output(
                ["tasklist", "/FI", f"IMAGENAME eq python*"], text=True, stderr=subprocess.DEVNULL
            )
            return search[:20] in out
        except Exception:
            return False


def _pilot_training_running_for_level(level: str) -> bool:
    """
    True only if a real btl_stage1_pilot.py training process is alive for this level.

    Broad ``pgrep -f btl_stage1_pilot`` matches editors, ripgrep, Streamlit smoke tests, etc.
    We require the script path and ``--level L1|L3`` on the same command line.
    """
    if level not in ("L1", "L3"):
        return False
    needle_level = f"--level {level}"
    try:
        out = subprocess.check_output(
            ["pgrep", "-af", r"btl_stage1_pilot\.py"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
    noise = (
        "streamlit", "grep", "rg ", "vim ", "nvim ", "less ", "more ",
        "code ", "cursor ", "nano ", "emacs", "git ", "tail ", "head ",
    )
    for line in out.strip().splitlines():
        low = line.lower()
        if any(n in low for n in noise):
            continue
        if "btl_stage1_pilot.py" not in line or needle_level not in line:
            continue
        return True
    return False


def _adaptation_matrix() -> pd.DataFrame:
    """Build 396-cell status DataFrame. Checks for output .pt files."""
    rows = []
    for arch in ARCHS:
        for level in LEVELS:
            for ds in DATASETS:
                for pct in INCREMENTS:
                    fname = f"{arch}_{level}_{ds}_adapted_{pct}pct.pt"
                    done = (ADAPT_OUTPUTS / fname).exists()
                    rows.append({
                        "arch": arch, "level": level, "dataset": ds,
                        "pct": pct, "done": done,
                        "key": f"{arch}/{level}/{ds}/{pct}%",
                    })
    return pd.DataFrame(rows)


def _adaptation_grid_pivot(arch: str) -> pd.DataFrame:
    """Pivot table for one arch: rows=level×dataset, cols=pct, values=done."""
    df = _adaptation_matrix()
    df = df[df["arch"] == arch].copy()
    df["row"] = df["level"] + "/" + df["dataset"]
    pivot = df.pivot(index="row", columns="pct", values="done")
    return pivot


def _verdict_badge(report: Optional[dict]) -> str:
    if report is None:
        return "NO REPORT"
    v = report.get("verdict", "")
    if v == "GO":
        return "GO"
    elif v == "NO-GO":
        return "NO-GO"
    elif v == "SMOKE_TEST":
        return "SMOKE"
    return v or "PENDING"


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("BTL++ Command Center")
    st.caption(f"Repo: `{REPO_ROOT.name}`")
    st.caption(f"Refreshed: {datetime.now().strftime('%H:%M:%S')}")

    if st.button("Refresh all", use_container_width=True):
        st.rerun()

    st.divider()
    st.markdown("**ROI Gate**")
    st.metric("ΔmAP50 threshold", f"+{ROI_GATE_PP:.1f} pp")
    st.markdown("**Protocol**")
    st.metric("Configs (3×3×4×11)", "396")
    st.metric("Cohort size / level", f"{TARGET_POOL:,}")

    st.divider()
    auto_refresh = st.checkbox("Auto-refresh (30s)", value=False)
    if auto_refresh:
        time.sleep(30)
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "1  Integrity",
    "2  Canary Pilot",
    "3  Foundation",
    "4  Adaptation Matrix",
])


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 1 — INTEGRITY DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════

with tab1:
    st.header("Module 1 — Ultimate Integrity Dashboard")
    st.caption("Entry gate: all checks must pass before launching training.")

    # ── GPU health ──────────────────────────────────────────────────────────
    st.subheader("GPU Health (A5500)")
    gpu_info = _gpu_info()
    if not gpu_info["ok"]:
        if not _has_local_nvidia_gpu():
            st.info(
                "**GPU panel not available on this host** — no `/dev/nvidia0` (normal on "
                "**login / CPU nodes**). COCO and KITTI checks below still apply.\n\n"
                "For live A5500 stats, start Streamlit on a GPU node (e.g. inside "
                "`salloc` on **gpu002**), then SSH-tunnel to **that** machine’s "
                "`localhost:8501` (tunneling only to the login node will not reach it)."
            )
            with st.expander("Technical detail (nvidia-smi)"):
                st.code(str(gpu_info.get("error", "unknown")), language="text")
        else:
            st.error(f"nvidia-smi failed: {gpu_info.get('error', 'unknown')}")
            st.warning("GPU device node exists but `nvidia-smi` failed — check driver / permissions.")
    else:
        gpus = gpu_info["gpus"]
        if not gpus:
            st.warning("nvidia-smi returned no GPUs.")
        else:
            cols = st.columns(len(gpus))
            for col, g in zip(cols, gpus):
                vram_pct = g["mem_used_mb"] / g["mem_total_mb"] * 100
                col.metric(
                    f"GPU {g['id']}  {g['name']}",
                    f"{g['mem_used_mb']:,} / {g['mem_total_mb']:,} MB",
                    f"{vram_pct:.0f}% VRAM  |  {g['util_pct']}% util  |  {g['temp_c']}°C",
                )
                buf_gb = g["mem_free_mb"] / 1024
                if buf_gb < 4:
                    col.warning(f"Low VRAM buffer: {buf_gb:.1f} GB free")
                else:
                    col.success(f"24 GB buffer OK ({buf_gb:.1f} GB free)")

    # ── NCCL / DDP ──────────────────────────────────────────────────────────
    st.subheader("NCCL / DDP Status")
    if gpu_info["ok"] and len(gpu_info.get("gpus", [])) >= 2:
        st.success("2× A5500 detected — dual-GPU DDP available (`--nproc_per_node=2`)")
    elif gpu_info["ok"] and len(gpu_info.get("gpus", [])) == 1:
        st.info("1× GPU detected — single-GPU mode (`--nproc_per_node=1`)")
    elif not _has_local_nvidia_gpu():
        st.info("NCCL / multi-GPU: N/A on this host (no local GPU).")
    else:
        st.warning("GPU status unknown — NCCL check skipped")

    # ── Data pool verification ──────────────────────────────────────────────
    st.subheader("COCO Annotation Pool (7,539-image parity check)")
    pool_cols = st.columns(3)
    all_pools_ok = True
    for col, level in zip(pool_cols, LEVELS):
        info = _check_pool(level)
        with col:
            if info["ok"]:
                match = info["n_images"] == TARGET_POOL
                if match:
                    st.success(f"{LEVEL_NAMES[level]}\n\n**{info['n_images']:,} images** ✓\n\n{info['n_anns']:,} annotations")
                else:
                    st.warning(f"{LEVEL_NAMES[level]}\n\n**{info['n_images']:,} images** (expected {TARGET_POOL:,})\n\n{info['n_anns']:,} annotations")
                    all_pools_ok = False
            else:
                st.error(f"{LEVEL_NAMES[level]}\n\nMissing: `{Path(info['path']).name}`\n\n`{info['path']}`")
                all_pools_ok = False

    if all_pools_ok:
        st.success("All three cohort pools verified at 7,539 images.")
    else:
        st.error("Pool parity FAIL — run `scp -r Datasets/cache/btl/phase0_final peter337@hpc-login.cm.cluster:/data/users/peter337/Datasets/cache/btl/`")

    # ── KITTI real data ──────────────────────────────────────────────────────
    st.subheader("KITTI Real-World Data")
    kitti_img = KITTI_ROOT / "image_2"
    kitti_lbl = KITTI_ROOT / "label_2"
    kc1, kc2 = st.columns(2)
    with kc1:
        if kitti_img.exists():
            n = len(list(kitti_img.glob("*.png")))
            if n == 7481:
                st.success(f"image_2: {n:,} images ✓")
            else:
                st.warning(f"image_2: {n:,} images (expected 7,481)")
        else:
            st.error(f"image_2 not found at `{kitti_img}`")
    with kc2:
        if kitti_lbl.exists():
            n = len(list(kitti_lbl.glob("*.txt")))
            st.success(f"label_2: {n:,} labels ✓")
        else:
            st.error(f"label_2 not found at `{kitti_lbl}`")

    # ── Loader fix & test ────────────────────────────────────────────────────
    st.subheader("Loader Verification")
    st.caption("Smoke-tests btl_stage1_pilot.py ingestion (2 epochs, CPU only).")
    if st.button("Run Loader Smoke Test (--smoke flag)", use_container_width=True):
        with st.spinner("Running smoke test…"):
            cmd = [
                "python", str(PILOT_SCRIPT),
                "--arch", "yolov8", "--level", "L1",
                "--epochs", "2", "--adapt_ratio", "0.1", "--smoke",
            ]
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300,
                cwd=str(REPO_ROOT),
            )
            if result.returncode == 0:
                st.success("Smoke test PASSED")
                st.code(result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
            else:
                st.error("Smoke test FAILED")
                st.code(result.stdout[-2000:] + "\n\n" + result.stderr[-1000:])


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 2 — CANARY PILOT
# ═════════════════════════════════════════════════════════════════════════════

with tab2:
    st.header("Module 2 — Canary Pilot (ROI Gatekeeper)")
    st.caption(f"Gate: ΔmAP50 ≥ +{ROI_GATE_PP:.1f} pp unlocks 17.6-day foundation cycle.")

    # ── Launch controls ───────────────────────────────────────────────────────
    st.subheader("One-Click Launch")
    nproc = st.radio("GPUs", [1, 2], horizontal=True, key="canary_nproc",
                     help="Match to your salloc GPU count")
    arch_sel = st.selectbox("Architecture", ARCHS, key="canary_arch")

    p_col1, p_col2 = st.columns(2)

    def _launch_pilot(level: str, arch: str, nproc: int):
        log_file = _pilot_log(arch, level)
        cmd = (
            f"nohup torchrun --nproc_per_node={nproc} "
            f"{PILOT_SCRIPT} "
            f"--arch {arch} --level {level} --epochs 10 --adapt_ratio 0.1 "
            f"> {log_file} 2>&1 &"
        )
        os.system(f"cd {REPO_ROOT} && {cmd}")
        return log_file

    with p_col1:
        st.markdown("**L1 — Synscapes**")
        l1_report = _load_pilot_report(arch_sel, "L1")
        l1_verdict = _verdict_badge(l1_report)
        if l1_verdict == "GO":
            st.success(f"Verdict: {l1_verdict}")
        elif l1_verdict in ("NO-GO", "SMOKE"):
            st.warning(f"Verdict: {l1_verdict}")
        else:
            st.info(f"Verdict: {l1_verdict}")

        l1_running = _pilot_training_running_for_level("L1")
        if l1_running:
            st.warning("Pilot running…")
        else:
            if st.button("Launch L1 Pilot", use_container_width=True, key="launch_l1"):
                lf = _launch_pilot("L1", arch_sel, nproc)
                st.success(f"Launched → `{lf.name}`")
                time.sleep(1)
                st.rerun()

    with p_col2:
        st.markdown("**L3 — RealDriveSim**")
        l3_report = _load_pilot_report(arch_sel, "L3")
        l3_verdict = _verdict_badge(l3_report)
        if l3_verdict == "GO":
            st.success(f"Verdict: {l3_verdict}")
        elif l3_verdict in ("NO-GO", "SMOKE"):
            st.warning(f"Verdict: {l3_verdict}")
        else:
            st.info(f"Verdict: {l3_verdict}")

        l3_running = _pilot_training_running_for_level("L3")
        if l3_running:
            st.warning("Pilot running…")
        else:
            if st.button("Launch L3 Pilot", use_container_width=True, key="launch_l3"):
                lf = _launch_pilot("L3", arch_sel, nproc)
                st.success(f"Launched → `{lf.name}`")
                time.sleep(1)
                st.rerun()

    # ── ROI Verdict Engine ────────────────────────────────────────────────────
    st.subheader("ROI Verdict Engine")
    verdict_cols = st.columns(len(LEVELS))
    any_go = False
    for col, level in zip(verdict_cols, LEVELS):
        report = _load_pilot_report(arch_sel, level)
        with col:
            st.markdown(f"**{LEVEL_NAMES[level]}**")
            if report is None:
                st.info("No report yet")
            else:
                delta = report.get("delta_mAP50_pp", 0.0)
                v = report.get("verdict", "")
                btl_map = report.get("adapted_metrics", {}).get("mAP50", None)
                base_map = report.get("baseline_metrics", {}).get("mAP50", None)
                if btl_map is not None:
                    st.metric("BTL adapted mAP50", f"{btl_map:.2f}%")
                if base_map is not None:
                    st.metric("Real-only baseline", f"{base_map:.2f}%")
                st.metric("ΔmAP50", f"{delta:+.2f} pp",
                          delta_color="normal" if delta >= ROI_GATE_PP else "inverse")
                nan_syn = report.get("nan_shield", {}).get("foundation", {})
                nan_ada = report.get("nan_shield", {}).get("adaptation", {})
                st.caption(
                    f"NaN (syn): {nan_syn.get('total_nan_events', '?')} events  |  "
                    f"NaN (adapt): {nan_ada.get('total_nan_events', '?')} events"
                )
                if v == "GO":
                    st.success(f"VERDICT: GO")
                    any_go = True
                elif v == "NO-GO":
                    st.error("VERDICT: NO-GO")
                elif v == "SMOKE_TEST":
                    st.warning("SMOKE TEST — re-run with --epochs 10")
                else:
                    st.info(f"VERDICT: {v or 'pending'}")

    # ── HPC Unlock ────────────────────────────────────────────────────────────
    st.subheader("HPC Foundation Unlock")
    if any_go:
        st.success("Canary PASS detected — Foundation cycle authorized.")
        fn_nproc = st.radio("Foundation GPUs", [1, 2], horizontal=True, key="fn_nproc")
        fn_level = st.selectbox("Foundation level", LEVELS, key="fn_level")
        fn_arch = st.selectbox("Foundation arch", ARCHS, key="fn_arch")
        if st.button("Authorize & Launch Foundation (100 epochs)", type="primary", use_container_width=True):
            log_file = REPO_ROOT / f"foundation_{fn_arch}_{fn_level}_full.log"
            cmd = (
                f"nohup torchrun --nproc_per_node={fn_nproc} "
                f"{FOUNDATION_SCRIPT} "
                f"--arch {fn_arch} --level {fn_level} --epochs 100 --adapt_ratio 0.1 "
                f"> {log_file} 2>&1 &"
            )
            os.system(f"cd {REPO_ROOT} && {cmd}")
            st.success(f"Foundation launched → `{log_file.name}`")
    else:
        st.info("Foundation locked — requires a Canary GO verdict.")
        st.button("Authorize Foundation (locked)", disabled=True, use_container_width=True)

    # ── Live log tails ────────────────────────────────────────────────────────
    st.subheader("Live Log — Last 60 lines")
    log_level = st.selectbox("Show log for", LEVELS, key="pilot_log_level")
    log_path = _pilot_log(arch_sel, log_level)
    tail = _tail_log(log_path)
    if tail:
        st.code(tail, language=None)
        losses = _parse_epoch_losses(tail, "SYN")
        if losses:
            df_loss = pd.DataFrame(losses, columns=["Epoch", "Loss"])
            st.line_chart(df_loss.set_index("Epoch"))
    else:
        st.info(f"No log at `{log_path}`")


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 3 — STAGE 1 FOUNDATION & NaN WATCHDOG
# ═════════════════════════════════════════════════════════════════════════════

with tab3:
    st.header("Module 3 — Stage 1 Foundation & NaN Watchdog")

    # ── Weight persistence tracker ─────────────────────────────────────────
    st.subheader("Foundation Weight Persistence (16 primary weights)")
    arch_rows = []
    for arch in ARCHS:
        for level in LEVELS:
            for suffix in ["foundation", "bridged"]:
                fname = f"{arch}_{level}_pilot_{suffix}.pt"
                path = PILOT_OUTPUTS / fname
                sha_path = path.with_suffix(".sha256")
                exists = path.exists()
                sha_ok = sha_path.exists()
                size_mb = path.stat().st_size / (1024 ** 2) if exists else 0
                arch_rows.append({
                    "arch": arch, "level": level, "type": suffix,
                    "exists": exists, "sha256": sha_ok,
                    "size_mb": f"{size_mb:.0f} MB" if exists else "—",
                })
    df_weights = pd.DataFrame(arch_rows)

    for arch in ARCHS:
        with st.expander(f"{arch}", expanded=(arch == "yolov8")):
            sub = df_weights[df_weights["arch"] == arch]
            for _, row in sub.iterrows():
                c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
                c1.write(f"{row['level']}  {row['type']}")
                c2.write(row["size_mb"])
                if row["exists"]:
                    c3.success("PT ✓")
                else:
                    c3.error("PT ✗")
                if row["sha256"]:
                    c4.success("SHA ✓")
                else:
                    c4.warning("SHA —")

    # ── 3-Strike NaN Watchdog ─────────────────────────────────────────────
    st.subheader("3-Strike NaN Shield")
    nan_arch = st.selectbox("Architecture", ARCHS, key="nan_arch")
    nan_level = st.selectbox("Level", LEVELS, key="nan_level")

    fn_log = _foundation_log(nan_arch, nan_level)
    pilot_log_path = _pilot_log(nan_arch, nan_level)

    for label, lp in [("Foundation log", fn_log), ("Pilot log", pilot_log_path)]:
        text = _tail_log(lp, n=500)
        if text:
            nan_count = _parse_nan_events(text)
            overflow_matches = re.findall(r"overflow_events[\":\s]+(\d+)", text)
            overflow = int(overflow_matches[-1]) if overflow_matches else 0
            abort = "[NaN WATCHDOG] ABORT" in text

            c1, c2, c3 = st.columns(3)
            c1.metric(f"{label} — NaN events", nan_count,
                      delta_color="inverse" if nan_count > 0 else "off")
            c2.metric("Overflow events", overflow,
                      delta_color="inverse" if overflow > 0 else "off")
            if abort:
                c3.error("ABORT triggered")
            else:
                c3.success("Shield active, no abort")

            if nan_count >= 3 or abort:
                st.error("3-Strike threshold reached. Manual weight recovery path:")
                st.code(
                    f"# Recover from last good checkpoint\n"
                    f"python {PILOT_SCRIPT} \\\n"
                    f"  --arch {nan_arch} --level {nan_level} --epochs 10 \\\n"
                    f"  --adapt_ratio 0.1 --resume\n\n"
                    f"# Or reduce LR in protocol.yaml (training.lr: 0.0001) and restart"
                )
        else:
            st.info(f"No {label} at `{lp}`")

    # ── Epoch loss charts ─────────────────────────────────────────────────
    st.subheader("Epoch Loss Curves")
    chart_log = _tail_log(fn_log, n=1000) or _tail_log(pilot_log_path, n=1000)
    if chart_log:
        for prefix, label in [("SYN", "Synthetic Foundation"), ("ADAPT", "KITTI Adaptation"), ("BASE", "Real-only Baseline")]:
            pts = _parse_epoch_losses(chart_log, prefix)
            if pts:
                df_e = pd.DataFrame(pts, columns=["Epoch", "Loss"])
                st.markdown(f"**{label}**")
                st.line_chart(df_e.set_index("Epoch"))
    else:
        st.info("No training logs found. Run the pilot or foundation job first.")

    # ── W&B / MLflow links ─────────────────────────────────────────────────
    st.subheader("W&B / MLflow Integration")
    st.caption(
        "Foundation runs write `phase1_model_training/outputs/wandb_run_ids/<arch>_<level>.json` "
        "(run_id + URL) on successful `wandb.init` — use the table below for one-click opens."
    )
    if WANDB_RUN_IDS_DIR.is_dir():
        rows = []
        for p in sorted(WANDB_RUN_IDS_DIR.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                rows.append(
                    {
                        "run": p.stem,
                        "run_id": d.get("run_id", ""),
                        "url": d.get("run_url", ""),
                    }
                )
            except Exception:
                continue
        if rows:
            st.markdown("**Registered W&B runs (Foundation)**")
            for r in rows:
                url = r.get("url") or ""
                if url:
                    st.markdown(f"- `{r['run']}` — `{r['run_id']}` — [open run]({url})")
                else:
                    st.markdown(f"- `{r['run']}` — `{r['run_id']}`")
        else:
            st.info("No `*.json` sidecars yet — start a foundation job with W&B enabled.")
    else:
        st.info(f"Directory not found yet: `{WANDB_RUN_IDS_DIR}`")

    st.info(
        "Manual link: paste a W&B run URL to bookmark a run not yet in the sidecar table."
    )
    wb_url = st.text_input("W&B run URL", placeholder="https://wandb.ai/…")
    if wb_url:
        st.markdown(f"[Open run]({wb_url})")


# ═════════════════════════════════════════════════════════════════════════════
# MODULE 4 — BRIDGE & ADAPTATION MATRIX
# ═════════════════════════════════════════════════════════════════════════════

with tab4:
    st.header("Module 4 — Bridge & Adaptation Matrix")
    st.caption("396 configs (3 levels × 3 datasets × 4 archs × 11 increments)")

    # ── Bridge status ─────────────────────────────────────────────────────
    st.subheader("Bridge Status (FC Reinitialization)")
    bridge_rows = []
    for arch in ARCHS:
        for level in LEVELS:
            bridged = (PILOT_OUTPUTS / f"{arch}_{level}_pilot_bridged.pt").exists()
            bridge_rows.append({"arch": arch, "level": level, "bridged": bridged})
    df_bridge = pd.DataFrame(bridge_rows)

    bridge_pivot = df_bridge.pivot(index="arch", columns="level", values="bridged")
    bridge_display = bridge_pivot.map(lambda x: "DONE" if x else "PENDING")
    # Avoid pandas Styler — requires jinja2 (often missing with user-site pandas).
    _cols = "".join(f"<th>{html_escape(str(c))}</th>" for c in bridge_display.columns)
    _rows = []
    for arch in bridge_display.index:
        tds = f"<td><b>{html_escape(str(arch))}</b></td>"
        for level in bridge_display.columns:
            v = bridge_display.loc[arch, level]
            bg = "#1a7a1a" if v == "DONE" else "#7a1a1a"
            tds += f"<td style='background:{bg};color:#fff;padding:8px;text-align:center'>{html_escape(str(v))}</td>"
        _rows.append(f"<tr>{tds}</tr>")
    st.markdown(
        "<table style='width:100%;border-collapse:collapse'>"
        f"<thead><tr><th>arch</th>{_cols}</tr></thead>"
        f"<tbody>{''.join(_rows)}</tbody></table>",
        unsafe_allow_html=True,
    )

    # ── Adaptation grid ──────────────────────────────────────────────────
    st.subheader("Adaptation Grid (396 cells)")
    grid_arch = st.selectbox("Show arch", ARCHS, key="grid_arch")

    df_mat = _adaptation_matrix()
    df_arch = df_mat[df_mat["arch"] == grid_arch].copy()

    done_count = df_arch["done"].sum()
    total_count = len(df_arch)
    pct_done = done_count / total_count * 100 if total_count > 0 else 0

    st.progress(pct_done / 100, text=f"{done_count}/{total_count} configs complete ({pct_done:.0f}%)")

    for level in LEVELS:
        st.markdown(f"**{LEVEL_NAMES[level]}**")
        level_cols = st.columns(len(DATASETS))
        for col, ds in zip(level_cols, DATASETS):
            with col:
                st.caption(ds.upper())
                sub = df_arch[(df_arch["level"] == level) & (df_arch["dataset"] == ds)]
                for _, row in sub.iterrows():
                    label = f"{row['pct']}%"
                    if row["done"]:
                        st.success(label, icon="✓")
                    else:
                        st.empty()
                        col.markdown(f"<span style='color:#555'>{label}</span>", unsafe_allow_html=True)

    # ── Compact grid view ─────────────────────────────────────────────────
    with st.expander("Compact heat table (all archs)"):
        all_rows = []
        df_all = _adaptation_matrix()
        for arch in ARCHS:
            for level in LEVELS:
                for ds in DATASETS:
                    row_label = f"{arch}/{level}/{ds}"
                    row_data = {"config": row_label}
                    for pct in INCREMENTS:
                        mask = (df_all["arch"] == arch) & (df_all["level"] == level) & \
                               (df_all["dataset"] == ds) & (df_all["pct"] == pct)
                        row_data[f"{pct}%"] = "✓" if df_all.loc[mask, "done"].any() else "·"
                    all_rows.append(row_data)
        df_compact = pd.DataFrame(all_rows).set_index("config")
        st.dataframe(df_compact, use_container_width=True)

    # ── Pedestrian Pivot ─────────────────────────────────────────────────
    st.subheader("Pedestrian Pivot Panel (~60% success weight)")
    st.info(
        "Protocol: Pedestrian detection performance carries ~60%+ weight in the final "
        "Critical Realism Threshold verdict. Per-class mAP50 (class_id=2 / 'pedestrian') "
        "is logged in each adaptation report."
    )

    ped_rows = []
    for f in sorted(ADAPT_OUTPUTS.glob("*_report.json")) if ADAPT_OUTPUTS.exists() else []:
        try:
            r = json.loads(f.read_bytes())
            ped_map = r.get("metrics", {}).get("class_mAP50", {}).get("pedestrian", None)
            if ped_map is not None:
                ped_rows.append({
                    "run": f.stem.replace("_report", ""),
                    "ped_mAP50": ped_map,
                    "overall_mAP50": r.get("metrics", {}).get("mAP50", None),
                })
        except Exception:
            pass

    if ped_rows:
        df_ped = pd.DataFrame(ped_rows).sort_values("ped_mAP50", ascending=False)
        st.dataframe(df_ped, use_container_width=True)
        st.bar_chart(df_ped.set_index("run")["ped_mAP50"])
    else:
        st.info("No Stage 2 adaptation reports yet. Run `btl_stage2_adaptation.py` to populate this panel.")

    # ── Critical Realism Threshold verdict ─────────────────────────────
    st.subheader("Research Verdict — Critical Realism Threshold")
    total_done = df_mat["done"].sum()
    st.metric("Configs complete", f"{total_done} / 396")
    if total_done == 396:
        st.balloons()
        st.success(
            "All 396 adaptation configs complete. "
            "Proceed to CRT analysis: compare efficiency bridge curves per level."
        )
    else:
        remaining = 396 - total_done
        st.info(f"{remaining} configs remaining before final CRT verdict.")
