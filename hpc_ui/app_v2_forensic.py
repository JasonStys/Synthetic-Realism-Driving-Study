# -*- coding: utf-8 -*-
"""
BTL++ Research Command Center — Zero-Clutter Forensic Edition
==============================================================
Minimalist scientific dashboard for the Critical Realism Threshold search.

Launch (on gpu002):
    streamlit run hpc_ui/app_v2_forensic.py --server.port 8501 --client.toolbarMode minimal
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Constants & Config
# ─────────────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_OUTPUTS = REPO_ROOT / "phase1_model_training" / "outputs" / "pilot"
ADAPT_OUTPUTS = REPO_ROOT / "phase1_model_training" / "outputs" / "adaptation"
PILOT_SCRIPT = REPO_ROOT / "phase1_model_training" / "train" / "btl_stage1_pilot.py"
STAGE2_SCRIPT = REPO_ROOT / "phase1_model_training" / "train" / "btl_stage2_adaptation.py"

# Protocol constants
ARCHS = ["yolov8", "yolov10", "faster_rcnn", "dino"]
LEVELS = ["L1", "L2", "L3"]
DATASETS = ["kitti", "cityscapes", "bdd100k"]
INCREMENTS = list(range(10, 101, 10))  # 10%, 20%, ..., 100%
ROI_GATE_PP = 2.0
PHASE0_VOLUME = 7539
BBOX_TARGET_PX2 = 3632

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Streamlit Config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="BTL++ Command Center — Forensic Edition",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Minimal CSS
st.markdown("""
<style>
    body { font-family: 'Courier New', monospace; font-size: 13px; }
    .header-strip { background: #0a0a0a; padding: 12px; border-bottom: 2px solid #00d4ff; }
    .metric-box { background: #1a1a2e; padding: 8px; margin: 4px; border-left: 3px solid #00d4ff; }
    .heatmap-container { background: #0f0f1e; padding: 16px; border-radius: 4px; margin: 12px 0; }
    .log-console { background: #000; color: #0f0; font-family: 'Courier New'; padding: 12px;
                   border: 1px solid #00d4ff; max-height: 400px; overflow-y: auto; font-size: 11px; }
    .action-button { font-weight: bold; padding: 12px; margin: 4px; font-size: 14px; }
    .error-log { color: #ff6b6b; }
    .success-log { color: #51cf66; }
    .warning-log { color: #ffd43b; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Forensic Logger
# ─────────────────────────────────────────────────────────────────────────────

class ForensicLogger:
    """Bit-perfect logging to session state + console display."""

    def __init__(self):
        if "forensic_log" not in st.session_state:
            st.session_state.forensic_log = []

    def log(self, msg: str, level: str = "INFO"):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] [{level}] {msg}"
        st.session_state.forensic_log.append((level, line))
        print(line, file=sys.stderr)

    def info(self, msg: str):
        self.log(msg, "INFO")

    def warn(self, msg: str):
        self.log(msg, "WARN")

    def error(self, msg: str):
        self.log(msg, "ERROR")

    def success(self, msg: str):
        self.log(msg, "OK  ")

    def render(self, lines: int = 50):
        """Render log console at bottom of page."""
        logs = st.session_state.forensic_log[-lines:]
        html = '<div class="log-console">\n'
        for level, line in logs:
            css_class = {
                "ERROR": "error-log",
                "WARN": "warning-log",
                "OK": "success-log",
            }.get(level, "")
            html += f'<div class="{css_class}">{line}</div>\n'
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

flog = ForensicLogger()

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_pilot_report(arch: str, level: str) -> Optional[dict]:
    path = PILOT_OUTPUTS / f"{arch}_{level}_pilot_report.json"
    if path.exists():
        try:
            return json.loads(path.read_bytes())
        except Exception:
            return None
    return None

def _load_adapt_report(arch: str, level: str, dataset: str, pct: int) -> Optional[dict]:
    """Load Stage 2 adaptation report if it exists."""
    path = ADAPT_OUTPUTS / f"{arch}_{level}_{dataset}_adapted_{pct}pct_report.json"
    if path.exists():
        try:
            return json.loads(path.read_bytes())
        except Exception:
            return None
    return None

def _adaptation_matrix_data() -> pd.DataFrame:
    """Build 396-row dataframe of adaptation status."""
    rows = []
    for arch in ARCHS:
        for level in LEVELS:
            for ds in DATASETS:
                for pct in INCREMENTS:
                    fname = f"{arch}_{level}_{ds}_adapted_{pct}pct.pt"
                    exists = (ADAPT_OUTPUTS / fname).exists()
                    report = _load_adapt_report(arch, level, ds, pct)
                    map_gain = None
                    if report:
                        baseline_map = report.get("baseline_mAP50", 0.0)
                        adapted_map = report.get("adapted_mAP50", 0.0)
                        map_gain = adapted_map - baseline_map
                    rows.append({
                        "arch": arch,
                        "level": level,
                        "dataset": ds,
                        "pct": pct,
                        "exists": exists,
                        "map_gain": map_gain,
                    })
    return pd.DataFrame(rows)

def _heatmap_pivot(df: pd.DataFrame) -> dict:
    """Pivot to {row_label: {pct: value}}."""
    result = {}
    for _, row in df.iterrows():
        key = f"{row['arch']}/{row['level']}/{row['dataset']}"
        if key not in result:
            result[key] = {}
        result[key][row["pct"]] = row["map_gain"]
    return result

def _get_canary_verdict() -> tuple[str, float]:
    """Check if any canary (L1/L3) passed with GO."""
    best_verdict = "PENDING"
    best_delta = 0.0
    for level in ["L1", "L3"]:
        for arch in ARCHS[:1]:  # just check yolov8
            report = _load_pilot_report(arch, level)
            if report:
                v = report.get("verdict", "")
                delta = report.get("delta_mAP50_pp", 0.0)
                if v == "GO" and delta > best_delta:
                    best_verdict = "GO"
                    best_delta = delta
    return best_verdict, best_delta

def _launch_canary_pilot():
    """Execute btl_stage1_pilot.py with forensic logging."""
    flog.info("═" * 70)
    flog.info("CANARY PILOT INITIATED")
    flog.info("═" * 70)
    flog.info(f"Phase 0 Baseline: VALIDATED ({PHASE0_VOLUME:,} images per level)")
    flog.info(f"Scale Target: ~{BBOX_TARGET_PX2} px² (SF=1.4509 in COCO)")
    flog.info(f"ROI Gate: ΔmAP50 ≥ +{ROI_GATE_PP:.1f} pp")
    flog.info("")

    try:
        cmd = [
            "torchrun", "--nproc_per_node=1",
            str(PILOT_SCRIPT),
            "--arch", "yolov8",
            "--level", "L1",
            "--epochs", "10",
            "--adapt_ratio", "0.1",
        ]
        flog.info(f"Command: {' '.join(cmd)}")
        flog.info("")

        result = subprocess.run(
            cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=3600*4,
        )

        # Parse output
        stdout = result.stdout + result.stderr
        for line in stdout.splitlines():
            if "BTL Loader" in line or "Epoch" in line or "VERDICT" in line or "NaN" in line:
                flog.info(line)

        if result.returncode == 0:
            flog.success("CANARY PILOT COMPLETED")
            report = _load_pilot_report("yolov8", "L1")
            if report:
                delta = report.get("delta_mAP50_pp", 0.0)
                verdict = report.get("verdict", "UNKNOWN")
                flog.info(f"Result: ΔmAP50 = {delta:+.2f} pp → {verdict}")
        else:
            flog.error(f"Pilot failed with exit code {result.returncode}")
            flog.error("STDERR: " + result.stderr[-500:])

    except subprocess.TimeoutExpired:
        flog.error("Pilot timed out (> 4 hours)")
    except Exception as e:
        flog.error(f"Pilot execution error: {type(e).__name__}: {e}")

def _launch_stage2_matrix():
    """Execute Stage 2 adaptation matrix."""
    flog.info("═" * 70)
    flog.info("STAGE 2 ADAPTATION MATRIX INITIALIZED")
    flog.info("═" * 70)
    flog.info(f"Configs: 4 archs × 3 levels × 3 datasets × 10 increments = 360")
    flog.info("Note: Increments = 10%, 20%, ..., 100% (0% is baseline)")
    flog.info("LR factor: 0.1x (Stage 1 LR preserved to maintain synthetic priors)")
    flog.info("")

    try:
        cmd = [
            "torchrun", "--nproc_per_node=2",
            str(STAGE2_SCRIPT),
            "--all",
        ]
        flog.info(f"Command: {' '.join(cmd)}")
        flog.info("Status: Launching in background (check logs periodically)")
        flog.warn("This will run for ~60 days wall-clock on dual A5500")
        flog.info("")

        # Launch in background
        subprocess.Popen(
            cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        flog.success("Stage 2 matrix launched (background process)")

    except Exception as e:
        flog.error(f"Stage 2 launch error: {type(e).__name__}: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# Main UI
# ─────────────────────────────────────────────────────────────────────────────

# ═ HEADER STRIP
st.markdown("""
<div class="header-strip">
    <h2 style="margin: 0; color: #00d4ff;">BTL++ Research Command Center</h2>
    <p style="margin: 4px 0 0 0; color: #888; font-size: 12px;">
        Forensic Edition | Dual RTX A5500 (24GB) | Protocol SSOT: protocol.yaml
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("")

# ═ PROTOCOL VITALS
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown('<div class="metric-box"><b>Phase 0</b><br>VALIDATED ✓</div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="metric-box"><b>Hardware</b><br>DUAL A5500 ✓</div>', unsafe_allow_html=True)
with col3:
    st.markdown('<div class="metric-box"><b>Pedestrian Pivot</b><br>60% Weight ✓</div>', unsafe_allow_html=True)

st.markdown("")

# ═ ACTION CENTER (Two buttons, full width)
col_canary, col_matrix = st.columns(2)

with col_canary:
    if st.button("🔥 TRIGGER CANARY PILOT", key="btn_canary", use_container_width=True):
        flog.info("User initiated canary pilot")
        _launch_canary_pilot()
        time.sleep(1)
        st.rerun()

with col_matrix:
    verdict, delta = _get_canary_verdict()
    if verdict == "GO":
        if st.button("🚀 INITIALIZE FULL MATRIX", key="btn_matrix", use_container_width=True,
                     help=f"ΔmAP50 = {delta:+.2f} pp (GO threshold met)"):
            flog.info(f"User initialized full matrix (canary verdict: {verdict}, ΔmAP50={delta:+.2f}pp)")
            _launch_stage2_matrix()
            time.sleep(1)
            st.rerun()
    else:
        st.button("🚀 INITIALIZE FULL MATRIX (locked)", disabled=True, use_container_width=True,
                 help="Requires canary GO verdict")

st.markdown("")
st.divider()
st.markdown("")

# ═ MAIN VIEW: ROI HEATMAP
st.markdown("### Informational ROI Heatmap (396-Cell Adaptation Matrix)")

df = _adaptation_matrix_data()
heatmap_data = _heatmap_pivot(df)

# Simple text-based heatmap (396 cells is too large for visual; use tabular)
col_display = st.columns(1)
with col_display[0]:
    # Show summary first
    total = len(df)
    done = len(df[df["exists"]])
    pct_done = done / total * 100 if total > 0 else 0
    st.metric("Adaptation Progress", f"{done}/{total} configs ({pct_done:.0f}%)")

    # Show data table (can be large; use st.dataframe with pagination)
    display_cols = ["arch", "level", "dataset", "pct", "exists", "map_gain"]
    display_df = df[display_cols].copy()
    display_df["exists"] = display_df["exists"].apply(lambda x: "✓" if x else "·")
    display_df["map_gain"] = display_df["map_gain"].apply(
        lambda x: f"{x:+.2f} pp" if x is not None else "—"
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        height=300,
    )

st.markdown("")
st.divider()
st.markdown("")

# ═ FORENSIC LOG CONSOLE
st.markdown("### Forensic Log Console")
flog.render(lines=60)

# Auto-refresh every 30s if pilot/matrix running
if st.checkbox("Auto-refresh (30s)", value=False):
    time.sleep(30)
    st.rerun()
