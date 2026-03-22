# Notebook cell: FID + JSD + master CSV/PNG (run after main cell)


def load_latest_fid_summary() -> pd.Series:
    files = sorted(RESULTS_DIR.glob("fid_results_*.json"))
    if not files:
        return pd.Series(
            {ds: "—" for ds in DATASETS_ORDER},
            name="Mean FID (avg over BDD/KITTI/CS/COCO refs)",
        )
    path = files[-1]
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    mat = data.get("fid_matrix", {})
    rows = {}
    for ds in DATASETS_ORDER:
        if ds not in mat:
            rows[ds] = "—"
            continue
        vals = list(mat[ds].values())
        rows[ds] = round(float(np.mean(vals)), 2) if vals else "—"
    s = pd.Series(rows, name=f"Mean FID (from {path.name})")
    print("Loaded:", path)
    return s


fid_row = load_latest_fid_summary()
display(fid_row.to_frame().T)

keys = [k for k in vecs if vecs[k].sum() > 0]
jsd_pairs = []
if len(keys) >= 2:
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            j = jensenshannon(vecs[a], vecs[b], base=2)
            jsd_pairs.append((a, b, j))
            print(f"JSD {a:12s} vs {b:12s}  = {j:.6f}")
    mean_jsd = {}
    for k in keys:
        rel = [t[2] for t in jsd_pairs if t[0] == k or t[1] == k]
        mean_jsd[k] = round(float(np.mean(rel)), 4) if rel else np.nan
    jsd_series = pd.Series(mean_jsd, name="Mean pairwise JSD (3-class)")
else:
    print("Need at least 2 datasets with 3-class counts for JSD.")
    jsd_series = pd.Series(
        {d: "—" for d in DATASETS_ORDER},
        name="Mean pairwise JSD (3-class)",
    )
display(jsd_series.reindex(DATASETS_ORDER).to_frame().T)

block_emp = emp_df.T.reindex(columns=DATASETS_ORDER)
block_fid = pd.DataFrame([fid_row.reindex(DATASETS_ORDER)], index=[fid_row.name])
block_jsd = pd.DataFrame([jsd_series.reindex(DATASETS_ORDER)], index=[jsd_series.name])
master = pd.concat([block_emp, block_fid, block_jsd], axis=0)
master = master.replace({np.nan: "—"})

csv_path = RESULTS_DIR / "synthetic_three_way_master_table.csv"
master.to_csv(csv_path)
print("Saved CSV:", csv_path)
display(master)

png_path = FIGURES_DIR / "synthetic_three_way_master_table.png"
save_table_png(
    master,
    png_path,
    "Synthetic datasets — UrbanSyn vs RealDriveSim vs Synscapes (full caches + weather splits)",
)
