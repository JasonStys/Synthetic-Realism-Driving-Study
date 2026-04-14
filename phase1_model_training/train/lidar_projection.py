# -*- coding: utf-8 -*-
"""
lidar_projection.py — L3 RealDriveSim Multi-Modal Reliability Floor

Implements the vectorized 3D→2D projection camera model and
LiDAR point-in-bbox sensor redundancy filter for the BTL++ L3 cohort.

Camera model (pinhole):
    x' = fx * (X / Z) + cx
    y' = fy * (Y / Z) + cy

Sensor Redundancy Filter:
    A 2D bounding box is 'Verified' if it contains >= T LiDAR points (default T=5).
    Unverified boxes are flagged but not discarded — they receive a confidence penalty.

mAP recovery target:
    RGB-only baseline : 44.3% mAP50_95
    LiDAR-verified    : 62.9% mAP50_95  (target recovery)

Usage (standalone):
    from lidar_projection import LiDARProjector, verify_detections_batch

Usage in training loop:
    projector = LiDARProjector()
    verified  = verify_detections_batch(projector, lidar_batch, calib_batch, pred_boxes_batch)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# LiDAR Projector
# ---------------------------------------------------------------------------

class LiDARProjector:
    """
    Vectorized pinhole projection of LiDAR point clouds onto the image plane.

    Accepts calibration dicts (as parsed from L3 calib.json) and projects
    3D points (X, Y, Z) in camera coordinates to 2D pixel coordinates (x', y').
    """

    @staticmethod
    def project(
        points: torch.Tensor,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        img_w: int,
        img_h: int,
    ) -> torch.Tensor:
        """
        Vectorized pinhole projection.

        Args:
            points : FloatTensor [N, 3+] — columns 0=X, 1=Y, 2=Z in camera frame
            fx, fy : focal lengths (pixels)
            cx, cy : principal point (pixels)
            img_w, img_h : image dimensions for valid point filtering

        Returns:
            uv_valid : FloatTensor [M, 2] — pixel coords of M in-front-of-camera points
            mask     : BoolTensor  [N]    — True for points that project into frame
        """
        X = points[:, 0]
        Y = points[:, 1]
        Z = points[:, 2]

        # Only keep points in front of camera
        valid = Z > 0.1

        # Projection: x' = fx*(X/Z)+cx,  y' = fy*(Y/Z)+cy
        u = fx * (X / Z.clamp(min=1e-6)) + cx
        v = fy * (Y / Z.clamp(min=1e-6)) + cy

        # Filter to image bounds
        in_frame = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
        mask = valid & in_frame

        uv_valid = torch.stack([u[mask], v[mask]], dim=1)
        return uv_valid, mask

    @staticmethod
    def project_with_pmatrix(
        points: torch.Tensor,
        P: torch.Tensor,
        img_w: int,
        img_h: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Project using the full 3×4 camera-relative projection matrix
        P = K @ [R_cam^T @ R_sensor | R_cam^T @ (t_sensor - t_cam)].

        This is the correct transform from LiDAR sensor frame → image pixels.
        Stored as calib["extrinsics"][1]["P_proj"] when the TAR was built with
        the patched btl_phase0_engine._load_rds_calib (2026-04-03).

        For each 3D point [X, Y, Z] in sensor frame:
            [uw, vw, w]^T = P @ [X, Y, Z, 1]^T
            pixel = (uw/w, vw/w)

        w is the z-coordinate in camera frame; the Z > 0.1 phantom guard is
        applied as w > 0.1 (same threshold as project()).

        Args:
            points : FloatTensor [N, 3+] — XYZ in sensor's own frame
            P      : FloatTensor [3, 4]  — camera-relative projection matrix
            img_w, img_h : canvas dimensions for valid-point filtering

        Returns:
            uv_valid : FloatTensor [M, 2] — pixel (u, v) of M visible points
            mask     : BoolTensor  [N]    — True for in-frame, in-front points
        """
        N = points.shape[0]
        if N == 0:
            return (torch.zeros((0, 2), dtype=torch.float32),
                    torch.zeros(N, dtype=torch.bool))

        # Homogeneous coords [N, 4]
        ones  = torch.ones(N, 1, dtype=torch.float32, device=points.device)
        pts_h = torch.cat([points[:, :3].float(), ones], dim=1)   # [N, 4]

        # [3, 4] @ [4, N] = [3, N]
        P_dev = P.to(device=points.device, dtype=torch.float32)
        proj  = P_dev @ pts_h.T   # [3, N]

        w = proj[2]                          # z in camera frame
        u = proj[0] / w.clamp(min=1e-6)
        v = proj[1] / w.clamp(min=1e-6)

        valid    = w > 0.1                   # Z > 0.1 phantom guard
        in_frame = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
        mask     = valid & in_frame

        uv_valid = torch.stack([u[mask], v[mask]], dim=1)
        return uv_valid, mask

    @staticmethod
    def from_calib_dict(
        calib: dict,
        points: torch.Tensor,
        img_w: int,
        img_h: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Project LiDAR points using a calibration dict from the packed L3 calib.json.

        Priority order:
          1. extrinsics[1]["P_proj"] — camera-relative 3×4 matrix for the HDL-32E
             sensor frame.  Present when the TAR was built with the patched engine
             (translation keys "x/y/z" + camera-relative formula, 2026-04-03).
             Uses project_with_pmatrix() for correct sensor-frame → image projection.

          2. flat "fx","fy","cx","cy" — intrinsics-only fallback.  Assumes points are
             already in camera frame.  Applies Z > 0.1 phantom guard via project().
        """
        extrinsics = calib.get("extrinsics", [])

        # Path 1: full camera-relative P_proj from LiDAR extrinsic (HDL-32E = index 1)
        if len(extrinsics) > 1 and "P_proj" in extrinsics[1]:
            P = torch.tensor(
                extrinsics[1]["P_proj"],
                dtype=torch.float32,
                device=points.device,
            )
            return LiDARProjector.project_with_pmatrix(points, P, img_w, img_h)

        # Path 2: intrinsics-only fallback (legacy or non-RDS calib)
        intr = calib if "fx" in calib else calib.get("intrinsics", calib)
        if isinstance(intr, list):
            intr = intr[0] if intr else {}
        fx = float(intr.get("fx", intr.get("focal_x", 1000.0)))
        fy = float(intr.get("fy", intr.get("focal_y", 1000.0)))
        cx = float(intr.get("cx", intr.get("principal_x", img_w / 2)))
        cy = float(intr.get("cy", intr.get("principal_y", img_h / 2)))
        return LiDARProjector.project(points, fx, fy, cx, cy, img_w, img_h)


# ---------------------------------------------------------------------------
# Sensor Redundancy Filter
# ---------------------------------------------------------------------------

def count_lidar_in_box(
    uv: torch.Tensor,   # [M, 2]  projected LiDAR points (u, v)
    box: torch.Tensor,  # [4]     (x1, y1, x2, y2) in pixel coords
) -> int:
    """Count the number of projected LiDAR points inside a 2D bounding box."""
    if uv.numel() == 0:
        return 0
    u, v = uv[:, 0], uv[:, 1]
    inside = (u >= box[0]) & (u <= box[2]) & (v >= box[1]) & (v <= box[3])
    return int(inside.sum().item())


def verify_detections(
    uv:             torch.Tensor,   # [M, 2]  all projected points for this image
    boxes:          torch.Tensor,   # [N, 4]  predicted boxes (x1,y1,x2,y2)
    scores:         torch.Tensor,   # [N]     confidence scores
    threshold:      int = 5,        # T — minimum LiDAR points for verification
    penalty_factor: float = 0.5,    # confidence multiplier for unverified boxes
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply sensor redundancy filter to a single image's detections.

    For each predicted box:
      - Count projected LiDAR points inside
      - If count >= T: mark Verified (score unchanged)
      - If count <  T: apply confidence penalty (score *= penalty_factor)

    Returns:
        verified_scores : FloatTensor [N] — adjusted confidence scores
        point_counts    : LongTensor  [N] — LiDAR point count per box
    """
    N = boxes.shape[0]
    if N == 0:
        return scores, torch.zeros(0, dtype=torch.long, device=scores.device)

    # LiDAR projection often leaves uv on CPU (collate) while DDP preds are on GPU.
    dev = boxes.device
    if uv.numel() > 0:
        uv = uv.to(device=dev, dtype=torch.float32)
    else:
        uv = torch.zeros((0, 2), device=dev, dtype=torch.float32)

    counts = torch.zeros(N, dtype=torch.long, device=dev)
    for i in range(N):
        counts[i] = count_lidar_in_box(uv, boxes[i])

    verified       = counts >= threshold
    adjusted_scores = scores.clone()
    adjusted_scores[~verified] *= penalty_factor

    return adjusted_scores, counts


def verify_detections_batch(
    projector:  LiDARProjector,
    lidar_batch: list[Optional[torch.Tensor]],   # [B] each [M, 7] or None
    calib_batch: list[Optional[dict]],           # [B] each calib dict or None
    pred_boxes:  list[torch.Tensor],             # [B] each [N, 4]
    pred_scores: list[torch.Tensor],             # [B] each [N]
    img_w:       int = 1024,
    img_h:       int = 768,
    threshold:   int = 5,
) -> list[dict]:
    """
    Batch version of the sensor redundancy filter.

    Returns list of dicts per image:
      {
        "boxes":        Tensor [N, 4],
        "scores":       Tensor [N]       — penalized if unverified
        "point_counts": Tensor [N, long] — LiDAR hits per box
        "verified":     Tensor [N, bool] — True if >= threshold points
        "n_verified":   int,
        "n_total":      int,
        "projected_uv": Tensor [M, 2]   — all projected points
      }
    """
    results = []
    for i, (lidar, calib, boxes, scores) in enumerate(
        zip(lidar_batch, calib_batch, pred_boxes, pred_scores)
    ):
        if lidar is None or calib is None or lidar.numel() == 0:
            # No LiDAR available — return detections unchanged
            dev = boxes.device if boxes.numel() else scores.device
            results.append({
                "boxes":        boxes,
                "scores":       scores,
                "point_counts": torch.zeros(len(boxes), dtype=torch.long, device=dev),
                "verified":     torch.zeros(len(boxes), dtype=torch.bool, device=dev),
                "n_verified":   0,
                "n_total":      len(boxes),
                "projected_uv": torch.zeros((0, 2), device=dev, dtype=torch.float32),
            })
            continue

        # Project LiDAR points to image plane
        pts = lidar[:, :3].float()   # take X, Y, Z columns
        uv, _ = projector.from_calib_dict(calib, pts, img_w, img_h)

        # Apply sensor redundancy filter
        adj_scores, counts = verify_detections(uv, boxes, scores, threshold=threshold)
        verified = counts >= threshold

        results.append({
            "boxes":        boxes,
            "scores":       adj_scores,
            "point_counts": counts,
            "verified":     verified,
            "n_verified":   int(verified.sum().item()),
            "n_total":      len(boxes),
            "projected_uv": uv,
        })

    return results


# ---------------------------------------------------------------------------
# mAP recovery metric helper
# ---------------------------------------------------------------------------

def lidar_verification_stats(batch_results: list[dict]) -> dict[str, float]:
    """
    Aggregate LiDAR verification statistics across a batch.
    Used for logging the mAP recovery baseline (44.3% → 62.9% target).

    Uses .get() with default=0 so stub/incomplete dicts from tests do not raise KeyError.
    """
    total    = sum(r.get("n_total",    0) for r in batch_results)
    verified = sum(r.get("n_verified", 0) for r in batch_results)

    if total == 0:
        return {"lidar_verified_pct": 0.0, "lidar_total_dets": 0}

    return {
        "lidar_verified_pct":   verified / total * 100,
        "lidar_total_dets":     total,
        "lidar_verified_dets":  verified,
        "lidar_unverified_dets": total - verified,
    }
