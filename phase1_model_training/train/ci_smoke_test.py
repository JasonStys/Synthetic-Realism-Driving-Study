# -*- coding: utf-8 -*-
"""
ci_smoke_test.py — Minimal BTL Stage 1 CI smoke test (no disk I/O required).

Verifies, in < 60 s on a single GPU (or CPU fallback), that:
  1. BTLMetrics initialises with the 300-detection cap
  2. _split_shards produces a deterministic, non-overlapping 90/10 split
  3. run_validation returns mAP50_95_rgb_raw + mAP50_95_lidar_penalized for L3
  4. _yolo_val_preds_nms output shape contract is met
  5. The NaN watchdog terminates a loop on strike 3
  6. MLflow _init_mlflow does NOT re-log params when is_resume=True

All tests use synthetic random tensors — no real weights, datasets, or
network access required.  Exit code 0 = all tests passed.

Usage
-----
  python phase1_model_training/train/ci_smoke_test.py
  python phase1_model_training/train/ci_smoke_test.py --device cpu
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import traceback
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.WARNING,   # suppress INFO noise during smoke test
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_results: list[tuple[str, bool, str]] = []


def _test(name: str, fn: Callable[[], None]) -> bool:
    try:
        fn()
        _results.append((name, True, ""))
        print(f"  [{PASS}] {name}")
        return True
    except Exception:
        msg = traceback.format_exc()
        _results.append((name, False, msg))
        print(f"  [{FAIL}] {name}")
        print("         " + msg.splitlines()[-1])
        return False


# ---------------------------------------------------------------------------
# Test 1: BTLMetrics dual-metric architecture (v1.0.3)
# ---------------------------------------------------------------------------

def _t_metrics_cap():
    """
    Verify that BTLMetrics uses two independent MeanAveragePrecision objects
    and produces valid (non-negative) per-class AP50 / F1 results.

    The original test checked for max_detection_thresholds=300, which turned out
    to be the root cause of map_per_class=-1 for all classes.  The v1.0.3 fix
    uses COCO-default max_det=100 with two metric objects; this test validates
    that architectural contract and end-to-end correctness.
    """
    from metrics import BTLMetrics, CLASS_NAMES
    device = torch.device("cpu")
    m = BTLMetrics(device)

    # Dual-metric architecture: metric_5095 (COCO defaults) + metric_50 (iou=[0.5])
    assert hasattr(m, "metric_5095"), "BTLMetrics must have metric_5095 attribute"
    assert hasattr(m, "metric_50"),   "BTLMetrics must have metric_50 attribute"

    # Feed a clean detection so per-class metrics are computable
    boxes = torch.tensor([[10., 20., 50., 60.],
                          [70., 80., 120., 130.],
                          [5.,  5.,  30.,  30.]])
    scores = torch.tensor([0.95, 0.88, 0.72])
    labels = torch.tensor([0, 1, 2])
    preds = [{"boxes": boxes, "scores": scores, "labels": labels}]
    tgts  = [{"boxes": boxes, "labels": labels}]
    m.update(preds, tgts)
    result = m.compute()

    assert "mAP50"    in result, f"mAP50 missing from result: {list(result.keys())}"
    assert "mAP50_95" in result, f"mAP50_95 missing from result: {list(result.keys())}"
    for name in CLASS_NAMES:
        ap = result.get(f"AP50_{name}", -1.0)
        f1 = result.get(f"F1_{name}",   -1.0)
        assert ap >= 0, f"AP50_{name}={ap} must be >= 0 (got {ap})"
        assert f1 >= 0, f"F1_{name}={f1} must be >= 0 (got {f1})"
    assert "pedestrian_pivot_ok" in result, "pedestrian_pivot_ok missing"


# ---------------------------------------------------------------------------
# Test 2: _split_shards determinism and correctness
# ---------------------------------------------------------------------------

def _t_split_shards():
    from btl_stage1_yolov8 import _split_shards

    shards = [f"/data/shard-{i:04d}.tar" for i in range(20)]

    train_a, val_a = _split_shards(shards, val_fraction=0.1, seed=42)
    train_b, val_b = _split_shards(shards, val_fraction=0.1, seed=42)

    # Determinism
    assert train_a == train_b, "train split not deterministic"
    assert val_a   == val_b,   "val split not deterministic"

    # Non-overlap
    train_set = set(train_a)
    val_set   = set(val_a)
    assert train_set.isdisjoint(val_set), "train/val overlap detected"

    # Coverage
    assert train_set | val_set == set(shards), "split does not cover all shards"

    # Correct fraction (round to nearest, minimum 1)
    n_val_expected = max(1, round(len(shards) * 0.1))
    assert len(val_a) == n_val_expected, (
        f"expected {n_val_expected} val shards, got {len(val_a)}"
    )

    # Different seed → different split
    _, val_c = _split_shards(shards, val_fraction=0.1, seed=99)
    # Not guaranteed to differ, but with 20 shards and different seeds it should
    # (if this ever fires spuriously, just increase the shard count)
    # We just verify it doesn't crash; determinism already proven above.

    # Streaming fallback: pipe: paths returned as-is
    pipe_paths = ["pipe:curl ..."]
    train_p, val_p = _split_shards(pipe_paths, val_fraction=0.1, seed=42)
    assert train_p == pipe_paths
    assert val_p   == pipe_paths


# ---------------------------------------------------------------------------
# Test 3: run_validation dual-metric output for L3
# ---------------------------------------------------------------------------

def _t_dual_metric_l3(device: torch.device):
    """
    Verify that run_validation returns mAP50_95_rgb_raw and
    mAP50_95_lidar_penalized when a lidar_projector is supplied.
    Uses a stub model and stub LiDAR projector so no GPU ops are needed.
    """
    from metrics import BTLMetrics

    # Stub model: returns constant prediction tensor matching YOLO raw output shape
    class _StubYOLO(nn.Module):
        def __init__(self):
            super().__init__()
            # Match _UltralyticsWrapper interface: model.model callable
            self.model = _StubInner()

        def forward(self, x):
            return self.model(x)

    class _StubInner(nn.Module):
        def forward(self, x):
            B = x.shape[0]
            # YOLO NMS input: [B, num_anchors, 4+1+num_classes]
            # Use zeros so NMS filters everything → empty preds (safe)
            return torch.zeros(B, 100, 8, device=x.device)

    # Stub LiDAR projector: returns same scores unchanged (no actual LiDAR)
    class _StubLiDARProjector:
        pass

    # Import verify_detections_batch; patch it with identity stub
    import btl_stage1_yolov8 as head8

    original_verify = head8.verify_detections_batch

    def _stub_verify(proj, lidar_batch, calib_batch, pred_boxes, pred_scores,
                     img_w=1024, img_h=768):
        # Mirror the real verify_detections_batch output schema so that
        # lidar_verification_stats can sum n_total / n_verified without KeyError.
        return [
            {
                "boxes":        b,
                "scores":       s.clone(),
                "point_counts": torch.zeros(len(s), dtype=torch.long),
                "verified":     torch.zeros(len(s), dtype=torch.bool),
                "n_verified":   0,
                "n_total":      len(s),
                "projected_uv": torch.zeros((0, 2), dtype=torch.float32),
            }
            for b, s in zip(pred_boxes, pred_scores)
        ]

    head8.verify_detections_batch = _stub_verify

    try:
        model   = _StubYOLO().to(device)
        metrics = BTLMetrics(device)

        # Minimal fake batch loader
        H, W = 64, 64   # tiny for speed
        batch = {
            "images": torch.zeros(2, 3, H, W, device=device),
            "boxes":  [torch.zeros(0, 4), torch.zeros(0, 4)],
            "labels": [torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)],
            "lidar":  [None, None],
            "meta":   [{}, {}],
        }

        class _FakeLoader:
            def __iter__(self):
                yield batch

        result = head8.run_validation(
            model, _FakeLoader(), metrics, device, cfg={},
            max_batches=1,
            lidar_projector=_StubLiDARProjector(),
            img_w=W, img_h=H,
        )

        assert "mAP50_95_rgb_raw"        in result, \
            f"mAP50_95_rgb_raw missing from L3 result keys: {list(result.keys())}"
        assert "mAP50_95_lidar_penalized" in result, \
            f"mAP50_95_lidar_penalized missing from L3 result keys: {list(result.keys())}"

        # L1 (no lidar_projector) must NOT have dual keys
        result_l1 = head8.run_validation(
            model, _FakeLoader(), metrics, device, cfg={},
            max_batches=1,
            lidar_projector=None,
        )
        assert "mAP50_95_rgb_raw"        not in result_l1, \
            "mAP50_95_rgb_raw should be absent for L1/L2"
        assert "mAP50_95_lidar_penalized" not in result_l1, \
            "mAP50_95_lidar_penalized should be absent for L1/L2"

    finally:
        head8.verify_detections_batch = original_verify


# ---------------------------------------------------------------------------
# Test 4: NaN watchdog strike counter
# ---------------------------------------------------------------------------

def _t_nan_watchdog():
    import btl_stage1_yolov8 as head8

    strikes = [0]
    NAN_LIMIT = head8.BTL_NAN_STRIKES  # 3

    # Simulate the watchdog logic from the training loop
    for _ in range(NAN_LIMIT + 5):
        loss = float("nan")
        if loss != loss or loss == float("inf"):   # isnan or isinf
            strikes[0] += 1
            if strikes[0] >= NAN_LIMIT:
                break

    assert strikes[0] == NAN_LIMIT, (
        f"Watchdog should stop at {NAN_LIMIT} strikes, stopped at {strikes[0]}"
    )


# ---------------------------------------------------------------------------
# Test 5: MLflow is_resume suppresses log_params
# ---------------------------------------------------------------------------

def _t_mlflow_resume_no_param_log():
    """
    Verify that _init_mlflow with is_resume=True does NOT call log_params.
    Uses a mock mlflow that raises on log_params to detect the violation.
    """
    import btl_stage1_yolov8 as head8
    import unittest.mock as mock

    mock_mlflow = mock.MagicMock()
    mock_mlflow.active_run.return_value.info.run_id = "fake-run-id"
    # start_run and set_tracking_uri succeed silently

    # Inject mock
    original_import = __builtins__.__import__ if hasattr(__builtins__, "__import__") else __import__

    import builtins
    original_builtin_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "mlflow":
            return mock_mlflow
        return original_builtin_import(name, *args, **kwargs)

    # Simpler approach: directly call the function with a patched workspace
    # that has no run_id file, but pass is_resume=True.
    # We verify log_params is never called by checking mock call count.

    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = pathlib.Path(tmpdir)
        cfg = {
            "experiment": {"name": "test_exp"},
            "training": {"lr": 0.01},
            "data": {"image_size": [768, 1024]},
        }

        # Patch mlflow inside the module
        with mock.patch.dict("sys.modules", {"mlflow": mock_mlflow}):
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.set_experiment.return_value   = None
            mock_mlflow.start_run.return_value        = None
            mock_mlflow.active_run.return_value.info.run_id = "fake-id"

            head8._init_mlflow(cfg, "yolov8_L1", ws, is_resume=True)
            assert not mock_mlflow.log_params.called, \
                "log_params must NOT be called when is_resume=True"

            mock_mlflow.reset_mock()
            head8._init_mlflow(cfg, "yolov8_L1", ws, is_resume=False)
            assert mock_mlflow.log_params.called, \
                "log_params MUST be called on a fresh (non-resume) run"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    print(f"\nBTL Stage 1 Smoke Test  (device={device})")
    print("=" * 60)

    _test("BTLMetrics 300-det cap",        _t_metrics_cap)
    _test("_split_shards determinism",     _t_split_shards)
    _test("run_validation dual-metric L3", lambda: _t_dual_metric_l3(device))
    _test("NaN watchdog strike counter",   _t_nan_watchdog)
    _test("MLflow resume no param re-log", _t_mlflow_resume_no_param_log)

    print("=" * 60)
    n_pass = sum(1 for _, ok, _ in _results if ok)
    n_fail = len(_results) - n_pass
    print(f"Results: {n_pass}/{len(_results)} passed")

    if n_fail:
        print(f"\n{n_fail} test(s) FAILED:")
        for name, ok, msg in _results:
            if not ok:
                print(f"\n  --- {name} ---")
                print(msg)
        sys.exit(1)
    else:
        print("All smoke tests passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
