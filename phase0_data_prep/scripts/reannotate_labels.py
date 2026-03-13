#!/usr/bin/env python3
"""
reannotate_labels.py  (v2 – x3d matching, no _extracted_keys.txt required)

Re-writes every label_2/*.txt and calib/*.txt in an existing
cosmos_30k_clear output directory with all four KITTI 3D bbox fixes:

  Fix 1: z   = depth center_c[2], NOT Euclidean ‖center_c‖
  Fix 2: ry  = rotation_y in CAMERA frame (object fwd dir → camera)
  Fix 3: alpha = observation angle ry − arctan2(cx, cz), normalised [−π, π]
  Fix 4: y3d  = bottom-centre center_c[1] + h/2  (y-down camera)

Clip-ID identification (no mapping file needed)
-----------------------------------------------
The original buggy notebook preserved center_c[0] = x3d correctly.
This script reads those x3d values from each on-disk label, then tests
candidate clips (matched by their K-matrix fingerprint) until it finds
the clip whose computed x3d values match.  This works even when many
clips share the same focal length, because poses are unique.

If _stem_to_clip.json or _extracted_keys.txt already exists, it is used
directly and the matching step is skipped.

Usage
-----
  python reannotate_labels.py \\
      --output_dir  F:/vscode/Synthetic_Realism_Study/cosmos_30k_clear \\
      --data_dir    F:/vscode/Synthetic_Realism_Study/data
"""

import argparse
import io
import json
import logging
import os
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-7s | %(message)s',
    datefmt='%H:%M:%S',
    stream=sys.stdout,
)
log = logging.getLogger('reannotate')

# ── Constants (must match process_cosmos_drive_dreams.py) ─────────────────────
CAMERA  = 'camera_front_wide_120fov'
FRAME_W = 1280
FRAME_H = 704

VIDEO_RE = re.compile(
    r'^(?P<clip_id>.+?)_(?P<chunk_id>\d+)_(?P<weather>[A-Za-z_]+)$'
)

TYPE_MAP = {
    'Automobile': 'Car',     'Heavy_truck': 'Truck',  'School_bus': 'Truck',
    'Bus': 'Truck',          'Medium_truck': 'Truck',
    'Motorcycle': 'Cyclist', 'Bicycle': 'Cyclist',    'Rider': 'Cyclist',
    'Person': 'Pedestrian',  'Stroller': 'Pedestrian',
    'Animal': 'Misc',        'Protruding_object': 'Misc',
}


# ── F-theta camera model ──────────────────────────────────────────────────────

def _eval_poly(xs, coeffs):
    xs  = np.asarray(xs, dtype=np.float64)
    ret = np.zeros_like(xs)
    for c in reversed(coeffs):
        ret = ret * xs + float(c)
    return ret


def _compute_fw_poly(bw_coeffs, w, h, cx, cy, n_samples=500, degree=5):
    max_r  = np.sqrt(max(cx, w - cx)**2 + max(cy, h - cy)**2)
    r_samp = np.linspace(0, max_r, n_samples, dtype=np.float64)
    a_samp = _eval_poly(r_samp, bw_coeffs)
    deg    = max(len(bw_coeffs) - 1, degree)
    V      = np.column_stack([a_samp**i for i in range(1, deg + 1)])
    c_fit, _, _, _ = np.linalg.lstsq(V, r_samp, rcond=None)
    return np.concatenate([[0.0], c_fit])


class FThetaProjector:
    def __init__(self, arr: np.ndarray):
        arr = np.asarray(arr, dtype=np.float64)
        self.cx = float(arr[0]);  self.cy = float(arr[1])
        self.native_w = int(arr[2]); self.native_h = int(arr[3])
        poly  = arr[4:10];  is_bw = float(arr[10]) > 0
        cde   = arr[11:14] if len(arr) >= 14 else np.array([1., 0., 0.])
        self.A = np.array([[cde[0], cde[1]], [cde[2], 1.]], dtype=np.float64)
        self.fw_poly = (_compute_fw_poly(poly, self.native_w, self.native_h,
                                         self.cx, self.cy)
                        if is_bw else poly.copy())

    def project_to_frame(self, cam_pts: np.ndarray, fw: int, fh: int):
        """(N,3) → (N,2) pixels scaled to fw×fh, plus (N,) visibility mask."""
        pts    = np.asarray(cam_pts, dtype=np.float64)
        vis    = pts[:, 2] > 0.3
        xy_n   = np.linalg.norm(pts[:, :2], axis=1, keepdims=True)
        pt_n   = np.linalg.norm(pts,         axis=1, keepdims=True)
        cos_a  = pts[:, 2:3] / np.maximum(pt_n, 1e-10)
        alpha  = np.arccos(np.clip(cos_a, -1., 1.))
        delta  = _eval_poly(alpha, self.fw_poly)
        sc     = delta / np.maximum(xy_n, 1e-10)
        pix    = sc * pts[:, :2]
        result = (self.A @ pix.T).T + np.array([self.cx, self.cy])
        result[:, 0] *= fw / self.native_w
        result[:, 1] *= fh / self.native_h
        return result.astype(np.float64), vis.ravel()


# ── Tar helpers ───────────────────────────────────────────────────────────────

def load_tar_npy(tar_path: Path, substr: str) -> np.ndarray | None:
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            if substr in m.name:
                return np.load(io.BytesIO(tf.extractfile(m).read()))
    return None


def load_tar_json(tar_path: Path, substr: str):
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            if substr in m.name:
                return json.load(tf.extractfile(m))
    return None


# ── KITTI helpers ────────────────────────────────────────────────────────────

def get_3d_box_corners(o2w: np.ndarray, lwh) -> np.ndarray:
    l, w, h = float(lwh[0]), float(lwh[1]), float(lwh[2])
    local = np.array([
        [-l/2, -w/2, -h/2], [-l/2,  w/2, -h/2], [ l/2,  w/2, -h/2], [ l/2, -w/2, -h/2],
        [-l/2, -w/2,  h/2], [-l/2,  w/2,  h/2], [ l/2,  w/2,  h/2], [ l/2, -w/2,  h/2],
    ])
    return (o2w[:3, :3] @ local.T).T + o2w[:3, 3]


def write_calib_file(path: Path, K: np.ndarray):
    P    = np.zeros((3, 4)); P[:3, :3] = K
    p_s  = ' '.join(f'{v:.6e}' for v in P.flatten())
    r_s  = ' '.join(f'{v:.6e}' for v in np.eye(3).flatten())
    t_s  = ' '.join(f'{v:.6e}' for v in np.eye(3, 4).flatten())
    with open(path, 'w') as f:
        for name in ('P0', 'P1', 'P2', 'P3'):
            f.write(f'{name}: {p_s}\n')
        f.write(f'R0_rect: {r_s}\n')
        f.write(f'Tr_velo_to_cam: {t_s}\n')
        f.write(f'Tr_imu_to_velo: {t_s}\n')


# ── Core re-annotation ────────────────────────────────────────────────────────

def _find_ftheta_tar(clip_id: str, ftheta_dir: Path) -> Path | None:
    """Return ftheta tar for clip_id, or fall back to any available tar."""
    exact = ftheta_dir / f'{clip_id}.tar'
    if exact.exists():
        return exact
    # Fallback: use any available ftheta tar (camera model is shared)
    for p in sorted(ftheta_dir.glob('*.tar')):
        return p
    return None


def reannotate_clip(
    clip_id: str,
    stem: str,
    data_dir: Path,
    output_dir: Path,
    ftheta_cache: dict,
):
    """
    Re-project objects for one clip and write label + calib files.
    Returns number of objects written, or -1 on failure.
    """
    try:
        # ── Load tars ───────────────────────────────────────────────────────
        fth_path = _find_ftheta_tar(clip_id, data_dir / 'ftheta_intrinsic')
        paths = {
            'aoi':  data_dir / f'all_object_info/{clip_id}.tar',
            'pose': data_dir / f'pose/{clip_id}.tar',
            'pin':  data_dir / f'pinhole_intrinsic/{clip_id}.tar',
        }
        for k, p in paths.items():
            if not p.exists():
                log.warning(f'  [{stem}] Missing: {p.name} — skipping')
                return -1
        if fth_path is None:
            log.warning(f'  [{stem}] No ftheta_intrinsic tar found — skipping')
            return -1

        # ── Pose ────────────────────────────────────────────────────────────
        c2w = load_tar_npy(paths['pose'], f'.000000.pose.{CAMERA}.npy')
        if c2w is None:
            log.warning(f'  [{stem}] pose npy not found'); return -1
        w2c   = np.linalg.inv(c2w)
        R_cam = w2c[:3, :3];  t_bias = w2c[:3, 3]

        # ── F-theta projector (cached by model tar path) ─────────────────────
        fth_key = str(fth_path)
        if fth_key not in ftheta_cache:
            arr = load_tar_npy(fth_path, f'.ftheta_intrinsic.{CAMERA}.npy')
            if arr is None:
                log.warning(f'  [{stem}] ftheta npy not found'); return -1
            ftheta_cache[fth_key] = FThetaProjector(arr)
        ftp = ftheta_cache[fth_key]

        # ── Pinhole intrinsic → KITTI P matrix ──────────────────────────────
        pin = load_tar_npy(paths['pin'], f'.pinhole_intrinsic.{CAMERA}.npy')
        if pin is None:
            log.warning(f'  [{stem}] pinhole npy not found'); return -1
        sx = FRAME_W / pin[4];  sy = FRAME_H / pin[5]
        K  = np.array([
            [pin[0]*sx, 0,        pin[2]*sx],
            [0,         pin[1]*sy, pin[3]*sy],
            [0,         0,         1        ],
        ])

        # ── Objects ──────────────────────────────────────────────────────────
        objects = load_tar_json(paths['aoi'], '.000000.all_object_info.json')
        if not objects:
            log.warning(f'  [{stem}] empty all_object_info'); return -1

        kitti_rows = []
        for _oid, obj in objects.items():
            kitti_type = TYPE_MAP.get(obj['object_type'], 'DontCare')
            if kitti_type == 'DontCare':
                continue

            o2w = np.array(obj['object_to_world'])
            lwh = obj['object_lwh']
            l, w_dim, h_dim = float(lwh[0]), float(lwh[1]), float(lwh[2])

            # F-theta projection for accurate 2-D bbox ──────────────────────
            corners = get_3d_box_corners(o2w, lwh)
            pts_2d, vis = ftp.project_to_frame(
                (R_cam @ corners.T).T + t_bias, FRAME_W, FRAME_H
            )
            if not np.any(vis):
                continue
            in_frame = (
                vis &
                (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < FRAME_W) &
                (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < FRAME_H)
            )
            if not np.any(in_frame):
                continue
            vp = pts_2d[in_frame]
            x1 = float(np.clip(vp[:, 0].min(), 0, FRAME_W - 1))
            y1 = float(np.clip(vp[:, 1].min(), 0, FRAME_H - 1))
            x2 = float(np.clip(vp[:, 0].max(), 0, FRAME_W - 1))
            y2 = float(np.clip(vp[:, 1].max(), 0, FRAME_H - 1))
            if (y2 - y1) < 3:
                continue

            # ── KITTI 3-D fields (all four bugs fixed) ───────────────────────
            center_c = R_cam @ o2w[:3, 3] + t_bias

            # Fix 1: z = depth (optical axis), not Euclidean ‖center_c‖
            x3d = float(center_c[0])
            z3d = float(center_c[2])

            # Fix 4: y3d = bottom-centre in y-down camera space
            y3d = float(center_c[1] + h_dim / 2)

            # Fix 2: rotation_y in CAMERA frame
            heading_c = R_cam @ o2w[:3, 0]   # fwd dir (col-0 of o2w) → cam
            ry = float(np.arctan2(heading_c[0], heading_c[2]))

            # Fix 3: alpha = observation angle, normalised to [−π, π]
            alpha = ry - float(np.arctan2(center_c[0], center_c[2]))
            alpha = float(np.arctan2(np.sin(alpha), np.cos(alpha)))

            kitti_rows.append(
                f'{kitti_type} 0.00 0 {alpha:.2f} '
                f'{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} '
                f'{h_dim:.2f} {w_dim:.2f} {l:.2f} '
                f'{x3d:.2f} {y3d:.2f} {z3d:.2f} {ry:.2f}'
            )

        # ── Write files ───────────────────────────────────────────────────────
        lbl_path = output_dir / 'label_2' / f'{stem}.txt'
        lbl_path.write_text(''.join(r + '\n' for r in kitti_rows))

        write_calib_file(output_dir / 'calib' / f'{stem}.txt', K)

        return len(kitti_rows)

    except Exception as exc:
        log.warning(f'  [{stem}] Error: {type(exc).__name__}: {exc}')
        return -1


# ── x3d matching helpers ─────────────────────────────────────────────────────

def label_x3d(label_path: Path) -> list[float]:
    """Return sorted list of x3d values (field 11) from an on-disk label."""
    vals = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 14 and parts[0] not in ('DontCare', ''):
            try:
                vals.append(float(parts[11]))
            except ValueError:
                pass
    return sorted(vals)


def x3d_match(ref: list[float], candidate: list[float], tol: float = 0.05) -> bool:
    """True when two sorted x3d lists agree within tol on every entry."""
    if len(ref) != len(candidate):
        return False
    return all(abs(r - c) < tol for r, c in zip(ref, candidate))


def compute_x3d_for_clip(clip_id: str, data_dir: Path,
                          ftheta_cache: dict) -> list[float] | None:
    """
    Re-project objects with f-theta for frame 000000 of clip_id and return
    sorted x3d values for all visible objects.  Returns None on error.
    """
    paths = {
        'aoi':  data_dir / f'all_object_info/{clip_id}.tar',
        'pose': data_dir / f'pose/{clip_id}.tar',
    }
    fth_path = _find_ftheta_tar(clip_id, data_dir / 'ftheta_intrinsic')
    if any(not p.exists() for p in paths.values()) or fth_path is None:
        return None
    try:
        c2w = load_tar_npy(paths['pose'], f'.000000.pose.{CAMERA}.npy')
        if c2w is None:
            return None
        w2c   = np.linalg.inv(c2w)
        R_cam = w2c[:3, :3];  t_bias = w2c[:3, 3]

        if clip_id not in ftheta_cache:
            arr = load_tar_npy(fth_path, f'.ftheta_intrinsic.{CAMERA}.npy')
            if arr is None:
                return None
            ftheta_cache[clip_id] = FThetaProjector(arr)
        ftp = ftheta_cache[clip_id]

        objects = load_tar_json(paths['aoi'], '.000000.all_object_info.json')
        if not objects:
            return None

        x3d_list = []
        for _oid, obj in objects.items():
            if TYPE_MAP.get(obj['object_type'], 'DontCare') == 'DontCare':
                continue
            o2w   = np.array(obj['object_to_world'])
            lwh   = obj['object_lwh']
            corners = get_3d_box_corners(o2w, lwh)
            pts_c   = (R_cam @ corners.T).T + t_bias
            pts_2d, vis = ftp.project_to_frame(pts_c, FRAME_W, FRAME_H)
            in_frame = (
                vis &
                (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < FRAME_W) &
                (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < FRAME_H)
            )
            if not np.any(in_frame):
                continue
            vp = pts_2d[in_frame]
            if (vp[:, 1].max() - vp[:, 1].min()) < 3:
                continue
            center_c = R_cam @ o2w[:3, 3] + t_bias
            x3d_list.append(float(center_c[0]))

        return sorted(x3d_list)
    except Exception:
        return None


def find_clip_for_stem(
    stem: str,
    label_path: Path,
    candidates: list[str],
    data_dir: Path,
    ftheta_cache: dict,
) -> str | None:
    """Return the matching clip_id from candidates, or None."""
    ref = label_x3d(label_path)
    if not ref:
        return candidates[0] if candidates else None

    for cid in candidates:
        got = compute_x3d_for_clip(cid, data_dir, ftheta_cache)
        if got is not None and x3d_match(ref, got):
            return cid
    return None


# ── K-fingerprint lookup ──────────────────────────────────────────────────────

def build_kfp_lookup(data_dir: Path) -> dict[tuple, list[str]]:
    """Map (fx,fy,cx,cy) → [clip_id, ...] from local pinhole_intrinsic tars."""
    fp2clip: dict[tuple, list[str]] = {}
    pin_dir = data_dir / 'pinhole_intrinsic'
    for tar_path in sorted(pin_dir.glob('*.tar')):
        clip_id = tar_path.stem
        try:
            with tarfile.open(tar_path) as tf:
                for m in tf.getmembers():
                    if f'pinhole_intrinsic.{CAMERA}.npy' in m.name:
                        pin = np.load(io.BytesIO(tf.extractfile(m).read()))
                        sx  = FRAME_W / float(pin[4])
                        sy  = FRAME_H / float(pin[5])
                        key = (round(float(pin[0]) * sx, 4),
                               round(float(pin[1]) * sy, 4),
                               round(float(pin[2]) * sx, 4),
                               round(float(pin[3]) * sy, 4))
                        fp2clip.setdefault(key, []).append(clip_id)
        except Exception:
            pass
    return fp2clip


def calib_fingerprint(calib_path: Path) -> tuple | None:
    """Extract (fx,fy,cx,cy) fingerprint from an on-disk calib file."""
    for line in calib_path.read_text().splitlines():
        if line.startswith(('P2:', 'P0:')):
            v = [float(x) for x in line.split(':', 1)[1].split()]
            return (round(v[0], 4), round(v[5], 4), round(v[2], 4), round(v[6], 4))
    return None


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(
        description='Re-annotate existing cosmos_30k_clear labels with '
                    'corrected KITTI 3-D bounding-box fields.'
    )
    ap.add_argument('--output_dir', type=Path,
                    default=Path('cosmos_30k_clear'),
                    help='Directory produced by process_cosmos_drive_dreams.py')
    ap.add_argument('--data_dir', '--local_data_dir', dest='data_dir',
                    type=Path, default=Path('data'),
                    help='Root dir of the locally-downloaded Cosmos data')
    ap.add_argument('--mapping', type=Path, default=None,
                    help='Optional path to _stem_to_clip.json or '
                         '_extracted_keys.txt (auto-detected if omitted)')
    return ap.parse_args()


def main():
    args       = parse_args()
    output_dir = args.output_dir.resolve()
    data_dir   = args.data_dir.resolve()

    log.info(f'Output dir : {output_dir}')
    log.info(f'Data dir   : {data_dir}')

    # ── Try to load explicit or auto-detected mapping ─────────────────────
    stem_to_clip: dict[str, str] = {}

    mapping_file = args.mapping
    if mapping_file is None:
        for candidate in ('_stem_to_clip.json', '_extracted_keys.txt'):
            p = output_dir / candidate
            if p.exists():
                mapping_file = p
                log.info(f'Auto-detected mapping: {candidate}')
                break

    if mapping_file is not None and mapping_file.exists():
        if mapping_file.suffix == '.json':
            raw = json.loads(mapping_file.read_text())
            # Support both {stem: clip_id} and {stem: {clip_id: ...}}
            for k, v in raw.items():
                stem_to_clip[k] = v['clip_id'] if isinstance(v, dict) else v
            log.info(f'Loaded {len(stem_to_clip)} entries from {mapping_file.name}')
        else:  # .txt line-list
            lines = [l.strip() for l in mapping_file.read_text().splitlines()
                     if l.strip()]
            for idx, vk in enumerate(lines):
                m = VIDEO_RE.match(vk)
                if m:
                    stem_to_clip[f'{idx:06d}'] = m.group('clip_id')
            log.info(f'Loaded {len(stem_to_clip)} entries from {mapping_file.name}')

    # ── Build K-fingerprint lookup for any stems not in mapping ──────────
    label_dir = output_dir / 'label_2'
    calib_dir = output_dir / 'calib'
    stems     = sorted(p.stem for p in label_dir.glob('*.txt'))

    unknown_stems = [s for s in stems if s not in stem_to_clip]
    fp2clip: dict[tuple, list[str]] = {}
    if unknown_stems:
        log.info(f'{len(unknown_stems)} stems need K-fingerprint matching — '
                 f'building lookup …')
        fp2clip = build_kfp_lookup(data_dir)
        n_clips = sum(len(v) for v in fp2clip.values())
        log.info(f'  {len(fp2clip)} unique K fingerprints, {n_clips} clips')

    ftheta_cache: dict = {}
    t0       = time.time()
    n_ok     = 0; n_fail = 0; n_obj = 0; n_ambig = 0

    for stem in stems:
        label_path = label_dir / f'{stem}.txt'
        calib_path = calib_dir / f'{stem}.txt'

        # ── Determine clip_id ─────────────────────────────────────────────
        if stem in stem_to_clip:
            clip_id = stem_to_clip[stem]
        else:
            fp  = calib_fingerprint(calib_path) if calib_path.exists() else None
            cands = fp2clip.get(fp, []) if fp else []
            if not cands:
                log.warning(f'  [{stem}] No candidates — skipping')
                n_fail += 1; continue

            if len(cands) == 1:
                clip_id = cands[0]
            else:
                n_ambig += 1
                log.debug(f'  [{stem}] {len(cands)} candidates — matching x3d …')
                matched = find_clip_for_stem(stem, label_path, cands,
                                             data_dir, ftheta_cache)
                if matched is None:
                    log.warning(f'  [{stem}] x3d match failed '
                                f'({len(cands)} candidates)')
                    n_fail += 1; continue
                clip_id = matched

        # ── Re-annotate ───────────────────────────────────────────────────
        result = reannotate_clip(clip_id, stem, data_dir, output_dir,
                                 ftheta_cache)
        if result >= 0:
            n_ok  += 1
            n_obj += result
            idx_done = n_ok + n_fail
            if idx_done % 10 == 0 or idx_done == 1:
                elapsed = time.time() - t0
                rate    = idx_done / max(elapsed, 1e-6)
                log.info(
                    f'  {idx_done}/{len(stems)} | ok={n_ok} fail={n_fail} '
                    f'rate={rate:.1f}/s | {stem} → {result} objs'
                )
        else:
            n_fail += 1

    elapsed = time.time() - t0
    log.info('=' * 60)
    log.info(f'DONE: {n_ok}/{len(stems)} re-annotated  ({elapsed:.1f}s)')
    log.info(f'  K-fingerprint ambiguous (needed x3d match): {n_ambig}')
    log.info(f'  Total objects written : {n_obj}')
    log.info(f'  Failures              : {n_fail}')
    log.info('=' * 60)


if __name__ == '__main__':
    main()
