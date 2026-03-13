"""
classify_gta_weather.py
-----------------------
Classify each GTA image by weather condition using sky-region and scene analysis.

Sky region  = top 15% of frame
Scene region = bottom 70% of frame (road level, avoids sky overlap)

Weather classes:
  clear_blue      – blue sky (B > R+8, sky_sat > 0.12)
  clear_warm      – warm/sunset sky (R > B+8, scene_sat > 0.15)
  clear_extrasunny– blown-out bright sky (GTA ExtraSunny), scene still saturated
  foggy           – bright sky but desaturated scene (fog/smog)
  night           – very dark (brightness < 40)
  overcast        – everything else (clouds, heavy overcast)

"clear" = clear_blue | clear_warm | clear_extrasunny
"""

import os
import csv
from PIL import Image, ImageFile
import numpy as np
from multiprocessing import Pool, cpu_count

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_DIR = r"F:\vscode\Synthetic_Realism_Study\Datasets\GTA\images\image_2"
OUT_CSV = r"F:\vscode\Synthetic_Realism_Study\gta_weather_labels.csv"

SKY_FRAC   = 0.15   # top fraction used as sky sample
SCENE_BOT  = 0.30   # start of scene sample (skip hood/sky border)
THUMB_W    = 320    # resize width for fast analysis (keeps aspect ratio)


def sky_scene_stats(img_arr):
    h = img_arr.shape[0]
    sky_px   = img_arr[:int(h * SKY_FRAC), :].reshape(-1, 3).astype(float)
    scene_px = img_arr[int(h * SCENE_BOT):, :].reshape(-1, 3).astype(float)

    def mean_sat(px):
        mx = px.max(axis=1)
        mn = px.min(axis=1)
        return np.where(mx > 0, (mx - mn) / mx, 0.0).mean()

    R, G, B   = sky_px[:, 0].mean(), sky_px[:, 1].mean(), sky_px[:, 2].mean()
    sky_bright = (R + G + B) / 3.0
    sky_sat    = mean_sat(sky_px)
    scene_sat  = mean_sat(scene_px)
    return R, G, B, sky_bright, sky_sat, scene_sat


def process_file(fname):
    path = os.path.join(IMG_DIR, fname)
    try:
        pil = Image.open(path).convert("RGB")
        # Resize to small thumbnail for speed (colour stats don't need full res)
        w, h = pil.size
        new_w = THUMB_W
        new_h = int(h * new_w / w)
        pil = pil.resize((new_w, new_h), Image.BILINEAR)
        img = np.array(pil)
        stats = sky_scene_stats(img)
        label = classify(*stats)
    except Exception:
        label = "error"
        stats = (0,) * 6
    R, G, B, sky_bright, sky_sat, scene_sat = stats
    return {
        "filename": fname,
        "label": label,
        "sky_bright": round(sky_bright, 1),
        "sky_sat": round(sky_sat, 3),
        "scene_sat": round(scene_sat, 3),
        "sky_B_minus_R": round(B - R, 1),
    }


def classify(R, G, B, sky_bright, sky_sat, scene_sat):
    blue_bias = B - R

    if sky_bright < 40:
        return "night"

    # Definitive blue sky
    if blue_bias > 8 and sky_sat > 0.12:
        return "clear_blue"

    # Warm/sunset (orange-red sky) with normal scene colours
    if blue_bias < -8 and sky_bright > 100 and scene_sat > 0.15:
        return "clear_warm"

    # ExtraSunny: sky is blown-out near-white but scene colours are intact
    if sky_bright > 185 and sky_sat < 0.07 and scene_sat > 0.18:
        return "clear_extrasunny"

    # Foggy / smoggy: bright sky but scene is desaturated
    if scene_sat < 0.12:
        return "foggy"

    return "overcast"


def main():
    files = sorted(f for f in os.listdir(IMG_DIR) if f.endswith(".png"))
    total = len(files)
    print(f"Classifying {total} images with {cpu_count()} workers …", flush=True)

    workers = max(1, cpu_count() - 1)
    rows = []
    with Pool(workers) as pool:
        for i, row in enumerate(pool.imap(process_file, files, chunksize=32)):
            rows.append(row)
            if (i + 1) % 2000 == 0:
                print(f"  {i+1}/{total}", flush=True)

    rows.sort(key=lambda r: r["filename"])
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. Results saved to {OUT_CSV}")
    from collections import Counter
    counts = Counter(r["label"] for r in rows)
    clear_labels = {"clear_blue", "clear_warm", "clear_extrasunny"}
    n_clear = sum(v for k, v in counts.items() if k in clear_labels)
    print("\nWeather distribution:")
    for label, n in sorted(counts.items(), key=lambda x: -x[1]):
        is_clear = "✓ CLEAR" if label in clear_labels else ""
        print(f"  {label:22s}: {n:6d}  ({100*n/total:.1f}%)  {is_clear}")
    print(f"\n  TOTAL CLEAR: {n_clear} / {total}  ({100*n_clear/total:.1f}%)")


if __name__ == "__main__":
    main()
