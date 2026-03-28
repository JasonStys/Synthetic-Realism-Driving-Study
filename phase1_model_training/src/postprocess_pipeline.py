"""
Backbone-specific post-processing for BTL (Transformer vs CNN).

- Transformer: Drago tonemapping + Reinhard color transfer with SSIM target selection.
- CNN (YOLO): linear exposure + posterior clamp + Lee color transfer (random target).

Requires: numpy, opencv-python (cv2), scikit-image (optional SSIM)
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError as e:  # pragma: no cover
    cv2 = None  # type: ignore
    _CV2_ERR = e
else:
    _CV2_ERR = None

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    ssim = None  # type: ignore


class BackboneBranch(str, Enum):
    TRANSFORMER = "transformer"
    CNN = "cnn"


@dataclass
class DragoParams:
    gamma: float = 1.0
    saturation: float = 0.8
    bias: float = 0.78


def _ensure_cv2():
    if cv2 is None:
        raise ImportError(
            "OpenCV (cv2) required for Drago/linear pipelines. "
            f"Original error: {_CV2_ERR}"
        )


def tonemap_drago(
    image_bgr_float01: np.ndarray,
    params: Optional[DragoParams] = None,
) -> np.ndarray:
    """
    Apply Drago TMO to float HDR-like image in [0,1] (BGR or RGB; OpenCV uses BGR).

    Returns uint8 BGR in [0,255].
    """
    _ensure_cv2()
    p = params or DragoParams()
    # HDR expects float32; scale 0-1 to typical HDR range
    hdr = np.clip(image_bgr_float01.astype(np.float32), 0.0, 1.0)
    # OpenCV TonemapDrago asserts max > 0; all-black input would crash otherwise
    if float(hdr.max()) <= 0.0:
        return np.zeros((hdr.shape[0], hdr.shape[1], 3), dtype=np.uint8)
    tonemap = cv2.createTonemapDrago(p.gamma, p.saturation, p.bias)
    ldr = tonemap.process(hdr)
    ldr = np.clip(ldr, 0, 1)
    return (ldr * 255).astype(np.uint8)


def linear_exposure_clamp(
    image_bgr_uint8: np.ndarray,
    exposure_scale: float = 1.0,
    clamp_max: float = 1.0,
) -> np.ndarray:
    """CNN branch: linear exposure in float space, then clamp and convert back to uint8."""
    _ensure_cv2()
    x = image_bgr_uint8.astype(np.float32) / 255.0
    x = np.clip(x * exposure_scale, 0.0, clamp_max)
    return (x / max(clamp_max, 1e-6) * 255.0).astype(np.uint8)


def _reinhard_stats_lab(img_bgr_uint8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and std in L*a*b* for Reinhard transfer."""
    _ensure_cv2()
    lab = cv2.cvtColor(img_bgr_uint8, cv2.COLOR_BGR2LAB).astype(np.float64)
    mean = lab.reshape(-1, 3).mean(axis=0)
    std = lab.reshape(-1, 3).std(axis=0) + 1e-6
    return mean, std


def reinhard_transfer(
    src_bgr: np.ndarray,
    tgt_bgr: np.ndarray,
) -> np.ndarray:
    """Classic Reinhard color transfer in L*a*b*."""
    _ensure_cv2()
    src_mean, src_std = _reinhard_stats_lab(src_bgr)
    tgt_mean, tgt_std = _reinhard_stats_lab(tgt_bgr)
    lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    lab = (lab - src_mean) * (tgt_std / src_std) + tgt_mean
    lab = np.clip(lab, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def lee_color_transfer(
    src_bgr: np.ndarray,
    tgt_bgr: np.ndarray,
) -> np.ndarray:
    """
    Simplified Lee-style correlation transfer (linear color mapping in RGB).
    Full Lee et al. uses per-channel statistics; this matches common practice for pipelines.
    """
    _ensure_cv2()
    s = src_bgr.astype(np.float64)
    t = tgt_bgr.astype(np.float64)
    out = np.zeros_like(s)
    for c in range(3):
        sc, tc = s[..., c].ravel(), t[..., c].ravel()
        s_mean, t_mean = sc.mean(), tc.mean()
        s_std, t_std = sc.std() + 1e-6, tc.std() + 1e-6
        out[..., c] = (s[..., c] - s_mean) * (t_std / s_std) + t_mean
    return np.clip(out, 0, 255).astype(np.uint8)


def _ssim_score(
    img_a_bgr: np.ndarray,
    img_b_bgr: np.ndarray,
    *,
    win_size: int = 11,
    luminance_only: bool = True,
) -> float:
    if ssim is None:
        raise ImportError("scikit-image required for SSIM-based target selection")
    _ensure_cv2()
    a = cv2.cvtColor(img_a_bgr, cv2.COLOR_BGR2GRAY) if luminance_only else cv2.cvtColor(img_a_bgr, cv2.COLOR_BGR2RGB)
    b = cv2.cvtColor(img_b_bgr, cv2.COLOR_BGR2GRAY) if luminance_only else cv2.cvtColor(img_b_bgr, cv2.COLOR_BGR2RGB)
    h, w = a.shape[:2]
    kw = min(win_size | 1, min(h, w) | 1)
    if kw < 3:
        kw = 3
    if luminance_only:
        return float(ssim(a, b, data_range=255, win_size=kw))
    return float(
        ssim(
            a,
            b,
            data_range=255,
            channel_axis=-1,
            win_size=kw,
        )
    )


def select_reinhard_target_ssim(
    source_bgr: np.ndarray,
    candidates_bgr: Sequence[np.ndarray],
    *,
    win_size: int = 11,
    luminance_only: bool = True,
) -> Tuple[int, float]:
    """Return (best_index, best_ssim)."""
    best_i, best_s = 0, -1.0
    for i, c in enumerate(candidates_bgr):
        score = _ssim_score(source_bgr, c, win_size=win_size, luminance_only=luminance_only)
        if score > best_s:
            best_s, best_i = score, i
    return best_i, best_s


def select_random_target(n_candidates: int, rng: np.random.Generator) -> int:
    return int(rng.integers(0, n_candidates))


def pipeline_transformer(
    image_bgr_uint8: np.ndarray,
    reinhard_target_bgr: np.ndarray,
    drago: Optional[DragoParams] = None,
) -> np.ndarray:
    """Drago on float01 from uint8, then Reinhard to fixed target."""
    f = image_bgr_uint8.astype(np.float32) / 255.0
    ldr = tonemap_drago(f, drago)
    return reinhard_transfer(ldr, reinhard_target_bgr)


def pipeline_cnn(
    image_bgr_uint8: np.ndarray,
    lee_target_bgr: np.ndarray,
    exposure_scale: float = 1.0,
    clamp_max: float = 1.0,
) -> np.ndarray:
    x = linear_exposure_clamp(image_bgr_uint8, exposure_scale, clamp_max)
    return lee_color_transfer(x, lee_target_bgr)


def load_candidate_images(paths: List[Path]) -> List[np.ndarray]:
    _ensure_cv2()
    return [cv2.imread(str(p)) for p in paths]
