# IEEE manuscript — where to insert figures (current draft scope)

Outputs from [`notebooks/ieee_paper_figure_suite.ipynb`](notebooks/ieee_paper_figure_suite.ipynb) land in **`manuscript/figures/paper_r1/`** (300 DPI PNG + vector PDF).

| File | Insert after | LaTeX snippet |
|------|----------------|---------------|
| `fig01_btl_pipeline` | Introduction (replace the old “FIGURE 1” comment block) | See below |
| `fig02_phase0_parity` | §Phase 0 — end of **Volume and Scale Parity** or start of **Forensic Audit and Sanitization** (replaces “FIGURE 2” comment) | See below |
| `fig03_phase0_lidar_and_bus` | After **Multi-Modal Integrity and LiDAR Recovery** and/or **Silent Bus** (one composite aligns with paper flow) | See below |

## LaTeX (IEEEtran)

```latex
% --- Figure 1: BTL++ pipeline (Introduction) ---
\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figures/paper_r1/fig01_btl_pipeline.pdf}
\caption{Bridged Transfer++ (BTL++) overview: synthetic foundation pretraining, fully-connected bridge (head reinitialization), and staged real-data adaptation ($0$--$100\%$ in $10\%$ increments; protocol excludes the $0\%\!\to\!10\%$ step from bridge accounting).}
\label{fig:btl_pipeline}
\end{figure}

% --- Figure 2: Phase~0 volume, scale, and distributional parity ---
\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figures/paper_r1/fig02_phase0_parity.pdf}
\caption{Phase~0 standardization snapshot: cohort volume parity, effective median bounding-box area relative to the $3{,}632$\,px$^2$ target ($\pm 5\%$ band), and Jensen--Shannon divergence of class distributions versus the UrbanSyn reference (threshold $0.10$). Values are drawn from archived Phase~0 reports.}
\label{fig:phase0_parity}
\end{figure*}

% --- Figure 3: LiDAR hygiene and Silent Bus exposure (Phase~0) ---
\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{figures/paper_r1/fig03_phase0_lidar_and_bus.pdf}
\caption{L3 RealDriveSim audit: phantom LiDAR points removed at $Z\le 0.1$\,m (camera frame); box-level $T\!\ge\!5$ verification rate on the LiDAR-audited subset; pedestrian verification after adaptive recovery (FINDINGS); Silent Bus frame fraction in the BTL COCO export ($N{=}7{,}539$).}
\label{fig:phase0_lidar_bus}
\end{figure}
```

**Note:** Place PDFs under your paper project’s `figures/paper_r1/` (or adjust the path). Double-column figure uses `figure*`; single column uses `figure`.
