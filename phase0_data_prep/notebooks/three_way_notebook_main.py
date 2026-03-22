# Notebook cell 3 — full-cohort empirical stats + pixel-weather splits (see three_way_notebook_fid for FID/JSD).

def load_bbox_json(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("instances", data.get("annotations", []))


def normalize_cat(name: str) -> str | None:
    n = name.lower()
    if n == "car":
        return "car"
    if n in ("person", "pedestrian", "ped"):
        return "ped"
    if n == "truck":
        return "truck"
    return None


def bbox_json_to_rgb_path(jf: Path) -> Path | None:
    m = re.search(r"bbox2d_(\d+)\.json$", jf.name, re.I)
    if not m:
        return None
    return URBAN_RGB_DIR / f"rgb_{m.group(1)}.png"


def resolve_coco_image_path(img_root: Path, file_name: str) -> Path:
    rel = Path(str(file_name).replace("\\", "/"))
    if len(rel.parts) > 2:
        rel = Path(*rel.parts[2:])
    return img_root / rel


def rgb_mean_hsv_vs(path: Path) -> tuple[float, float, float] | None:
    try:
        import cv2

        img = cv2.imread(str(path))
        if img is None or img.size == 0:
            return None
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h = float(hsv[:, :, 0].mean()) / 179.0
        s = float(hsv[:, :, 1].mean()) / 255.0
        v = float(hsv[:, :, 2].mean()) / 255.0
        return h, s, v
    except Exception:
        return None


def is_urbansyn_day_clear(path: Path) -> bool:
    if not path.exists():
        return False
    if not URBANSYN_DAY_CLEAR_FILTER:
        return True
    t = rgb_mean_hsv_vs(path)
    if t is None:
        return False
    _h, s, v = t
    return URBANSYN_CLEAR_V_MIN <= v <= URBANSYN_CLEAR_V_MAX and s >= URBANSYN_CLEAR_S_MIN


def load_urbansyn_stats() -> tuple[dict, dict[str, np.ndarray], list]:
    if not BBOX_DIR.exists():
        raise FileNotFoundError(f"UrbanSyn not found: {BBOX_DIR}")
    all_labels_all = []
    areas_3 = []
    size_tiers = []
    per_image_3class: list[int] = []
    occlusions = []
    cohort_rows: list[tuple[Path, list]] = []
    for jf in sorted(BBOX_DIR.glob("bbox2d_*.json")):
        objs = load_bbox_json(jf)
        if not any(
            normalize_cat(str(o.get("label", "unknown")).lower()) for o in objs
        ):
            continue
        cohort_rows.append((jf, objs))

    if URBANSYN_DAY_CLEAR_FILTER:
        kept = []
        for jf, objs in cohort_rows:
            rp = bbox_json_to_rgb_path(jf)
            if rp and is_urbansyn_day_clear(rp):
                kept.append((jf, objs))
        cohort_rows = kept
        if not cohort_rows:
            print(
                "[UrbanSyn] Warning: day/clear filter removed all images "
                "(tune URBANSYN_CLEAR_* or rgb/)."
            )

    for jf, objs in cohort_rows:
        n3 = 0
        for o in objs:
            lab = str(o.get("label", "unknown")).lower()
            all_labels_all.append(lab)
            nc = normalize_cat(lab)
            bb = o.get("bbox", {})
            w = float(bb.get("xMax", 0) - bb.get("xMin", 0))
            h = float(bb.get("yMax", 0) - bb.get("yMin", 0))
            if nc is None:
                continue
            n3 += 1
            if w > 0 and h > 0:
                area = w * h
                areas_3.append(area)
                if area < SMALL_THRESH:
                    size_tiers.append("Small")
                elif area < MEDIUM_THRESH:
                    size_tiers.append("Medium")
                else:
                    size_tiers.append("Large")
            occ = o.get("occlusion_percentage", 0)
            if occ is not None:
                occlusions.append(float(occ))
        per_image_3class.append(n3)

    ucar = sum(1 for o in all_labels_all if normalize_cat(o) == "car")
    uped = sum(1 for o in all_labels_all if normalize_cat(o) == "ped")
    utrk = sum(1 for o in all_labels_all if normalize_cat(o) == "truck")
    u3 = ucar + uped + utrk
    other_inst = len(all_labels_all) - u3
    urban_vec = np.array([ucar, uped, utrk], dtype=float) / u3 if u3 else np.zeros(3)
    st_u = Counter(size_tiers)
    n_area = len(areas_3)

    row = {
        "Typical resolution": "2048×1024",
        "Images (loaded)": len(cohort_rows),
        "Total 3-class bboxes": int(u3),
        "Car": int(ucar),
        "Ped (person)": int(uped),
        "Truck": int(utrk),
        "Other instances": int(other_inst),
        "Car % (3-cls)": round(100 * ucar / u3, 2) if u3 else 0,
        "Ped % (3-cls)": round(100 * uped / u3, 2) if u3 else 0,
        "Truck % (3-cls)": round(100 * utrk / u3, 2) if u3 else 0,
        "Small %": round(100 * st_u.get("Small", 0) / n_area, 2) if n_area else 0,
        "Medium %": round(100 * st_u.get("Medium", 0) / n_area, 2) if n_area else 0,
        "Large %": round(100 * st_u.get("Large", 0) / n_area, 2) if n_area else 0,
        "BBox area median (px²)": round(float(np.median(areas_3)), 1) if areas_3 else 0,
        "Avg obj/img ± std": f"{np.mean(per_image_3class):.1f} ± {np.std(per_image_3class):.1f}",
        "Occlusion % mean ± std": (
            f"{np.mean(occlusions):.1f} ± {np.std(occlusions):.1f}" if occlusions else "—"
        ),
    }
    return row, {"UrbanSyn": urban_vec}, cohort_rows


def image_mean_hsv_v(path: Path) -> float | None:
    try:
        import cv2

        img = cv2.imread(str(path))
        if img is None or img.size == 0:
            return None
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        return float(hsv[:, :, 2].mean()) / 255.0
    except Exception:
        return None


def fmt_lighting(vs: list[float]) -> str:
    if not vs:
        return "—"
    return f"{np.mean(vs):.4f} ± {np.std(vs):.4f} (n={len(vs)})"


def coco_three_class_and_sizes(data: dict) -> dict:
    """Aggregate 3-class stats + geometry on full COCO dict (same rules as UrbanSyn)."""
    cat_map = {c["id"]: c["name"] for c in data["categories"]}
    img_wh = {im["id"]: (im["width"], im["height"]) for im in data["images"]}
    cc = cp = ct = 0
    areas = []
    per_img = {}
    for ann in data.get("annotations", []):
        if "bbox" not in ann or len(ann["bbox"]) != 4:
            continue
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue
        raw = normalize_cat(cat_map.get(ann["category_id"], ""))
        if raw == "car":
            cc += 1
        elif raw == "ped":
            cp += 1
        elif raw == "truck":
            ct += 1
        else:
            continue
        iw, ih = img_wh.get(ann["image_id"], (1, 1))
        normalized = max(x, y, w, h) <= 1.0
        area_px = (w * iw) * (h * ih) if normalized else (w * h)
        areas.append(area_px)
        per_img[ann["image_id"]] = per_img.get(ann["image_id"], 0) + 1
    total = cc + cp + ct
    st = {"Small": 0, "Medium": 0, "Large": 0}
    for a in areas:
        if a < SMALL_THRESH:
            st["Small"] += 1
        elif a < MEDIUM_THRESH:
            st["Medium"] += 1
        else:
            st["Large"] += 1
    nimg = len(data["images"])
    counts = list(per_img.values()) if per_img else [0]
    return {
        "n_images": nimg,
        "total_3class": total,
        "car": cc,
        "ped": cp,
        "truck": ct,
        "car_pct": 100 * cc / total if total else 0,
        "ped_pct": 100 * cp / total if total else 0,
        "truck_pct": 100 * ct / total if total else 0,
        "small_pct": 100 * st["Small"] / len(areas) if areas else 0,
        "med_pct": 100 * st["Medium"] / len(areas) if areas else 0,
        "large_pct": 100 * st["Large"] / len(areas) if areas else 0,
        "median_area": float(np.median(areas)) if areas else 0,
        "mean_obj_per_img": float(np.mean(counts)),
        "std_obj_per_img": float(np.std(counts)),
        "p_vec": np.array([cc, cp, ct], dtype=float) / total if total else np.zeros(3),
        "total_ann_all": len([a for a in data.get("annotations", []) if "bbox" in a]),
    }


def weather_bucket(h: float, s: float, v: float) -> str:
    """Coarse buckets from global mean HSV (0–1). Same classifier for all datasets."""
    if v < 0.22:
        return "very_dark"
    if v < 0.36:
        return "low_light"
    if v > 0.92:
        return "very_bright"
    if s < 0.06:
        return "low_saturation"
    if 0.36 <= v <= 0.90 and s >= 0.08:
        return "day_clear"
    return "other_mixed"


def iter_urbansyn_cohort_3class_unfiltered() -> list[tuple[Path, list]]:
    """All bbox2d scenes with ≥1 3-class object (before day/clear RGB filter)."""
    cohort_rows: list[tuple[Path, list]] = []
    for jf in sorted(BBOX_DIR.glob("bbox2d_*.json")):
        objs = load_bbox_json(jf)
        if not any(
            normalize_cat(str(o.get("label", "unknown")).lower()) for o in objs
        ):
            continue
        cohort_rows.append((jf, objs))
    return cohort_rows


def weather_distribution_urbansyn_cohort(
    cohort_rows: list[tuple[Path, list]],
) -> dict[str, int]:
    counts: Counter = Counter()
    for jf, _objs in cohort_rows:
        rp = bbox_json_to_rgb_path(jf)
        if not rp or not rp.exists():
            counts["(no rgb)"] += 1
            continue
        t = rgb_mean_hsv_vs(rp)
        if t is None:
            counts["(read fail)"] += 1
            continue
        h, s, v = t
        counts[weather_bucket(h, s, v)] += 1
    return dict(counts)


def lighting_coco_json(coco_path: Path, img_root: Path, rng: np.random.Generator) -> str:
    if not coco_path.exists() or not img_root.exists():
        return "—"
    with open(coco_path, encoding="utf-8") as f:
        data = json.load(f)
    imgs = data.get("images", [])
    if not imgs:
        return "—"
    n = min(LIGHTING_SAMPLE_MAX, len(imgs))
    idx = rng.choice(len(imgs), size=n, replace=False)
    vs = []
    for i in idx:
        fn = imgs[i].get("file_name", "")
        p = resolve_coco_image_path(img_root, fn)
        v = image_mean_hsv_v(p)
        if v is not None:
            vs.append(v)
    return fmt_lighting(vs)


def weather_distribution_coco(
    data: dict, img_root: Path, rng: np.random.Generator
) -> dict[str, int]:
    """Pixel-weather buckets on COCO images (subsample if huge)."""
    imgs = list(data.get("images", []))
    n = len(imgs)
    if n > WEATHER_LOG_MAX_IMAGES:
        idx = rng.choice(n, size=WEATHER_LOG_MAX_IMAGES, replace=False)
        imgs = [imgs[i] for i in idx]
    counts: Counter = Counter()
    for im in imgs:
        p = resolve_coco_image_path(img_root, im.get("file_name", ""))
        t = rgb_mean_hsv_vs(p)
        if t is None:
            counts["(read fail)"] += 1
            continue
        h, s, v = t
        counts[weather_bucket(h, s, v)] += 1
    return dict(counts)


def lighting_urbansyn(cohort_rows: list, rng: np.random.Generator) -> str:
    paths = []
    for jf, _ in cohort_rows:
        p = bbox_json_to_rgb_path(jf)
        if p and p.exists():
            paths.append(p)
    if not paths:
        return "— (no rgb/ files)"
    n = min(LIGHTING_SAMPLE_MAX, len(paths))
    idx = rng.choice(len(paths), size=n, replace=False)
    vs = [v for i in idx if (v := image_mean_hsv_v(paths[i])) is not None]
    return fmt_lighting(vs)


W_NOTE_US = (
    "No native weather field — optional day/clear filter (cell 1); pixel buckets below"
)
W_NOTE_COCO = {
    "RealDriveSim": "No weather in COCO JSON — pixel buckets in table below",
    "Synscapes": "No weather in COCO JSON — pixel buckets in table below",
}

vecs: dict[str, np.ndarray] = {}
empirical_rows: list = []

if not BBOX_DIR.exists():
    raise FileNotFoundError(
        f"UrbanSyn required for comparison: missing {BBOX_DIR}"
    )

u_row_full, vecs_u, cohort_rows = load_urbansyn_stats()
urban_row = {"Dataset": "UrbanSyn", **u_row_full}
rng_light = np.random.default_rng(SEED)
urban_row["Weather (metadata)"] = W_NOTE_US
urban_row["Lighting (mean HSV V ± std)"] = (
    lighting_urbansyn(cohort_rows, rng_light) if cohort_rows else "—"
)
empirical_rows.append(urban_row)
vecs["UrbanSyn"] = vecs_u["UrbanSyn"]

COCO_FILTERED_CACHE: dict[str, dict] = {}
for _name, _path in CACHE_COCO.items():
    if _path.exists():
        with open(_path, encoding="utf-8") as f:
            COCO_FILTERED_CACHE[_name] = json.load(f)

rng_w = np.random.default_rng(SEED + 7)

cohort_unfiltered = iter_urbansyn_cohort_3class_unfiltered()
weather_splits: dict[str, dict[str, int]] = {
    "UrbanSyn — 3-class cohort (before rgb filter)": weather_distribution_urbansyn_cohort(
        cohort_unfiltered
    ),
    "UrbanSyn — analysis cohort (after cell-1 filter)": weather_distribution_urbansyn_cohort(
        cohort_rows
    ),
}
for ds_name in ("RealDriveSim", "Synscapes"):
    if ds_name in COCO_FILTERED_CACHE:
        d = COCO_FILTERED_CACHE[ds_name]
        nimg = len(d.get("images", []))
        weather_splits[ds_name] = weather_distribution_coco(
            d, IMG_ROOTS[ds_name], rng_w
        )
        tag = (
            f"all {nimg} images"
            if nimg <= WEATHER_LOG_MAX_IMAGES
            else f"random {WEATHER_LOG_MAX_IMAGES} / {nimg} images"
        )
        print(f"  {ds_name} weather split: {tag}")

all_buckets = sorted(
    set().union(*[set(v) for v in weather_splits.values()]),
    key=lambda x: (
        x.startswith("("),
        x,
    ),
)
weather_count_df = pd.DataFrame(
    {k: [weather_splits[k].get(b, 0) for b in all_buckets] for k in weather_splits},
    index=all_buckets,
)
weather_count_df.index.name = "bucket"
weather_pct_df = weather_count_df.div(weather_count_df.sum(axis=0), axis=1) * 100
weather_pct_df = weather_pct_df.round(2)

print(
    "\n=== Pixel-weather buckets (global mean HSV per image; same classifier for all datasets) ==="
)
print(
    "Buckets: very_dark | low_light | day_clear (V∈[0.36,0.90], S≥0.08) | "
    "very_bright | low_saturation | other_mixed"
)
print(
    "UrbanSyn 'analysis cohort' = bbox cohort after optional day/clear filter (cell 1).\n"
)
display(weather_count_df.T)
print("Percent of images in each bucket (columns sum to 100%):")
display(weather_pct_df.T)
_wc = RESULTS_DIR / "synthetic_three_way_weather_counts.csv"
_wp = RESULTS_DIR / "synthetic_three_way_weather_pct.csv"
weather_count_df.to_csv(_wc)
weather_pct_df.to_csv(_wp)
print("Saved weather split CSVs:", _wc.name, ",", _wp.name)

for name, path in CACHE_COCO.items():
    if not path.exists():
        print(f"[skip] Missing COCO: {name} → {path}")
        empirical_rows.append(
            {
                "Dataset": name,
                "Typical resolution": "—",
                "Images (loaded)": "—",
                "Total 3-class bboxes": "—",
                "Car": "—",
                "Ped (person)": "—",
                "Truck": "—",
                "Other instances": "—",
                "Car % (3-cls)": "—",
                "Ped % (3-cls)": "—",
                "Truck % (3-cls)": "—",
                "Small %": "—",
                "Medium %": "—",
                "Large %": "—",
                "BBox area median (px²)": "—",
                "Avg obj/img ± std": "—",
                "Occlusion % mean ± std": "— (N/A in COCO export)",
                "Weather (metadata)": "—",
                "Lighting (mean HSV V ± std)": "—",
            }
        )
        continue
    d = COCO_FILTERED_CACHE[name]
    s = coco_three_class_and_sizes(d)
    res = (
        f'{d["images"][0]["width"]}×{d["images"][0]["height"]}' if d.get("images") else "—"
    )
    empirical_rows.append(
        {
            "Dataset": name,
            "Typical resolution": res,
            "Images (loaded)": s["n_images"],
            "Total 3-class bboxes": int(s["total_3class"]),
            "Car": int(s["car"]),
            "Ped (person)": int(s["ped"]),
            "Truck": int(s["truck"]),
            "Other instances": "—",
            "Car % (3-cls)": round(s["car_pct"], 2),
            "Ped % (3-cls)": round(s["ped_pct"], 2),
            "Truck % (3-cls)": round(s["truck_pct"], 2),
            "Small %": round(s["small_pct"], 2),
            "Medium %": round(s["med_pct"], 2),
            "Large %": round(s["large_pct"], 2),
            "BBox area median (px²)": round(s["median_area"], 1),
            "Avg obj/img ± std": f'{s["mean_obj_per_img"]:.1f} ± {s["std_obj_per_img"]:.1f}',
            "Occlusion % mean ± std": "— (N/A in COCO export)",
            "Weather (metadata)": W_NOTE_COCO.get(name, "—"),
            "Lighting (mean HSV V ± std)": lighting_coco_json(
                path, IMG_ROOTS[name], rng_light
            ),
        }
    )
    vecs[name] = s["p_vec"]

emp_df = pd.DataFrame(empirical_rows).set_index("Dataset").reindex(DATASETS_ORDER)
print(
    "Lighting: mean HSV V per image (0–1), random sample ≤",
    LIGHTING_SAMPLE_MAX,
)
display(emp_df.T)


def save_table_png(df: pd.DataFrame, path: Path, title: str) -> None:
    fig_h = max(10.0, 0.38 * len(df.index) + 2.5)
    fig_w = max(16.0, 2.4 * len(df.columns) + 4.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    cell = [[df.iloc[r, c] for c in range(df.shape[1])] for r in range(df.shape[0])]
    tbl = ax.table(
        cellText=cell,
        rowLabels=df.index.tolist(),
        colLabels=df.columns.tolist(),
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    tbl.scale(1.15, 1.25)
    for (row, col), cell_obj in tbl.get_celld().items():
        if row == 0 or col == -1:
            cell_obj.set_facecolor("#E8EEF5")
            cell_obj.set_text_props(fontweight="bold")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.show()
    print("Saved PNG:", path)
