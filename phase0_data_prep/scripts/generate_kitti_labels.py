"""Generate KITTI label_2_rgb/ and calib_rgb/ from bb3d CS_FRONT for all 25,372 frames."""
import json, math, os, sys
import numpy as np
from pathlib import Path
from tqdm import tqdm

RDS = Path("Datasets/synthetic/RealDriveSim")
RGB_DIR = RDS / "images__normal_weather_sampled"
BB3D_DIR = RDS / "bounding_box_3d"
OUT_LABEL = RDS / "label_2_rgb"
OUT_CALIB = RDS / "calib_rgb"

K_RGB = np.array([[2262.52, 0., 1096.98], [0., 2265.30, 513.14], [0., 0., 1.]])
IMG_W, IMG_H = 2048, 1024

# Frame-level quality filter (matches Cosmos pipeline)
MIN_BBOX_H  = 40    # px – 2D bbox height threshold for a "big" object
MIN_OBJECTS = 1     # frame must have ≥ this many big objects to be included

CID_TO_KITTI = {1:'Cyclist',2:'Pedestrian',4:'Truck',5:'Car',6:'Truck',7:'Truck',
                13:'Cyclist',14:'Cyclist',22:'Pedestrian',35:'Truck',36:'Truck',
                47:'Truck',104:'Truck'}

def q2r(qw,qx,qy,qz):
    return np.array([
        [1-2*(qy*qy+qz*qz),2*(qx*qy-qz*qw),2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw),1-2*(qx*qx+qz*qz),2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw),2*(qy*qz+qx*qw),1-2*(qx*qx+qy*qy)]])

def bb3d_to_kitti(anns, max_z=150, min_bbox_h=5):
    objects = []
    n_big = 0
    max_bbox_h = 0.0
    for ann in anns:
        cid = ann['class_id']
        cls = CID_TO_KITTI.get(cid)
        if cls is None: continue
        if ann.get('attributes',{}).get('ego_vehicle','') == 'True': continue
        # trunc=1.0 → fully hidden behind scene geometry; drop unconditionally (93% of all anns)
        trunc=ann['box'].get('truncation',0.0)
        occ=ann['box'].get('occlusion',0)
        if trunc>=0.99: continue
        t = ann['box']['pose']['translation']
        tx,ty,tz = t['x'],t['y'],t['z']
        if tz < 0.5 or tz > max_z: continue
        q = ann['box']['pose']['rotation']
        R = q2r(q['qw'],q['qx'],q['qy'],q['qz'])
        bb_w,bb_l,bb_h = ann['box']['width'],ann['box']['length'],ann['box']['height']
        bottom_off = R @ np.array([0.,0.,-bb_h/2.])
        x_k = tx+bottom_off[0]; y_k = ty+bottom_off[1]; z_k = tz+bottom_off[2]
        fwd = R[:,0]
        ry = math.atan2(-fwd[2], fwd[0])
        alpha = ry - math.atan2(tx, tz)
        alpha = (alpha+math.pi)%(2*math.pi)-math.pi
        hw,hl,hh = bb_w/2,bb_l/2,bb_h/2
        lc = np.array([[hl,hw,hh],[hl,hw,-hh],[hl,-hw,-hh],[hl,-hw,hh],
                        [-hl,hw,hh],[-hl,hw,-hh],[-hl,-hw,-hh],[-hl,-hw,hh]]).T
        cc = R @ lc + np.array([[tx],[ty],[tz]])
        if np.any(cc[2,:]<=0.3): continue
        proj = K_RGB @ cc
        pts = (proj[:2,:]/proj[2:,:]).T
        x1=float(np.clip(pts[:,0].min(),0,IMG_W-1))
        y1=float(np.clip(pts[:,1].min(),0,IMG_H-1))
        x2=float(np.clip(pts[:,0].max(),0,IMG_W-1))
        y2=float(np.clip(pts[:,1].max(),0,IMG_H-1))
        h2d = y2 - y1
        if x2-x1<1 or h2d<min_bbox_h: continue
        if h2d >= MIN_BBOX_H:
            n_big += 1
        max_bbox_h = max(max_bbox_h, h2d)
        objects.append({'cls':cls,'trunc':float(trunc),'occ':int(occ),'alpha':alpha,
            'bbox':(x1,y1,x2,y2),'h':bb_h,'w':bb_w,'l':bb_l,
            'x':x_k,'y':y_k,'z':z_k,'ry':ry})
    return {'objects': objects, 'n_big': n_big, 'max_bbox_h': max_bbox_h}

def fmt(o):
    x1,y1,x2,y2 = o['bbox']
    return (f"{o['cls']} {o['trunc']:.2f} {o['occ']} {o['alpha']:.4f} "
            f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
            f"{o['h']:.4f} {o['w']:.4f} {o['l']:.4f} "
            f"{o['x']:.6f} {o['y']:.6f} {o['z']:.6f} {o['ry']:.6f}")

# Calib template
P2_row = " ".join(f"{v:.6e}" for v in np.hstack([K_RGB, np.zeros((3,1))]).flatten())
CALIB = "\n".join([
    "P0: " + " ".join(["0"]*12),
    "P1: " + " ".join(["0"]*12),
    f"P2: {P2_row}",
    "P3: " + " ".join(["0"]*12),
    "R0_rect: 1 0 0 0 1 0 0 0 1",
    "Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0",
    "Tr_imu_to_veh: 1 0 0 0 0 1 0 0 0 0 1 0",
]) + "\n"

# Build index
OUT_LABEL.mkdir(exist_ok=True)
OUT_CALIB.mkdir(exist_ok=True)

rgb_scenes = sorted(RGB_DIR.iterdir())
pairs = []
for si, sd in enumerate(rgb_scenes):
    cd = sd / "CS_FRONT"
    bd = BB3D_DIR / sd.name / "CS_FRONT"
    if not cd.exists() or not bd.exists(): continue
    rf = sorted(cd.glob("*.png"))
    bf = sorted(bd.glob("*.json"))
    n = min(len(rf), len(bf))
    for fi in range(n):
        pairs.append((si*4+fi, bf[fi], rf[fi]))

print(f"Total pairs: {len(pairs)}")

train_indices = []
written = empty = filtered = 0
total_objs = 0

for flat_idx, bb3d_path, rgb_path in tqdm(pairs, desc="bb3d → KITTI"):
    with open(bb3d_path) as f:
        anns = json.load(f)['annotations']
    result = bb3d_to_kitti(anns)
    objs = result['objects']
    stem = f"{flat_idx:06d}"
    
    if not objs:
        (OUT_LABEL / f"{stem}.txt").write_text("")
        empty += 1
    elif result['n_big'] < MIN_OBJECTS:
        lines = [fmt(o) for o in objs]
        (OUT_LABEL / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        filtered += 1
    else:
        lines = [fmt(o) for o in objs]
        (OUT_LABEL / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        train_indices.append(stem)
        written += 1
        total_objs += len(objs)
    
    (OUT_CALIB / f"{stem}.txt").write_text(CALIB)

# Train split
train_path = RDS / "train_image_ids__normal_weather_sampled.txt"
train_path.write_text("\n".join(train_indices) + "\n")

print(f"\n[DONE] label_2_rgb: {written} files with qualifying objects, {empty} empty, {filtered} filtered")
print(f"       Filter: bbox_h >= {MIN_BBOX_H}px, >= {MIN_OBJECTS} big obj/frame")
print(f"       Total objects in training set: {total_objs} ({total_objs/(written or 1):.1f} avg/frame)")
print(f"       calib_rgb: {written+empty+filtered} files")
print(f"       train_image_ids__normal_weather_sampled.txt: {len(train_indices)} entries")
