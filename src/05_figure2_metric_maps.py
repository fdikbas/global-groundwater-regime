# -*- coding: utf-8 -*-
"""
Paper 3 – Figure 2
Global aquifer regime metric maps

This script creates a publication-ready 2x2 figure showing the global spatial
distribution of four core aquifer-scale regime metrics derived from annual
groundwater anomalies.

Panels
------
(a) median_max_neg_run
(b) median_frac_neg
(c) median_sign_change_freq
(d) median_neg_asym_ratio

Primary outputs
---------------
./out_paper3_figure_designs/Figure_2_aquifer_regime_metric_maps.png
./out_paper3_figure_designs/Figure_2_aquifer_regime_metric_maps.tif
./out_paper3_figure_designs/Figure_2_aquifer_regime_metric_maps.pdf
./out_paper3_figure_designs/Figure_2_aquifer_regime_metric_maps.svg
./out_paper3_figure_designs/Figure_2_aquifer_regime_metric_maps_coverage.csv
./out_paper3_figure_designs/Figure_2_caption.txt

Input search order
------------------
1) ./out_paper3_metrics/aquifer_regime_metrics.csv
2) ./out_paper3_metrics/aquifer_regime_metrics.xlsx

Spyder-ready.
"""

from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

try:
    import geopandas as gpd
    HAS_GPD = True
except Exception:
    HAS_GPD = False

BASE_DIR = Path(r"D:/PythonCodes/GlobalGWDrought")
if not BASE_DIR.exists():
    BASE_DIR = Path(__file__).resolve().parent

FIG_DIR = BASE_DIR / "out_paper3_figure_designs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FIG_STEM = "Figure_2_aquifer_regime_metric_maps"

AQUIFER_COL = "AQUIFER_ID"
LON_COL = "Lon"
LAT_COL = "Lat"
ELIG_COL = "eligible_main"
NST_COL = "n_stations"

PANELS = [
    ("median_max_neg_run", "(a) Persistence: median maximum consecutive negative run length", "years"),
    ("median_frac_neg", "(b) Negative-year fraction", "proportion"),
    ("median_sign_change_freq", "(c) Sign-change frequency", "proportion"),
    ("median_neg_asym_ratio", "(d) Negative asymmetry ratio", "proportion"),
]

POINT_SIZE = 10.0
POINT_ALPHA = 0.90

# nice map frame
XMIN, XMAX = -180, 180
YMIN, YMAX = -60, 85


def find_input_file(base_dir: Path) -> Path:
    candidates = [
        base_dir / "out_paper3_metrics" / "aquifer_regime_metrics.csv",
        base_dir / "out_paper3_metrics" / "aquifer_regime_metrics.xlsx",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not find aquifer_regime_metrics.csv or aquifer_regime_metrics.xlsx in ./out_paper3_metrics."
    )


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)


def load_world():
    if not HAS_GPD:
        return None
    try:
        world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
        return world.to_crs("EPSG:4326")
    except Exception:
        try:
            world = gpd.read_file("https://naciscdn.org/naturalearth/110m/physical/ne_110m_land.zip")
            return world.to_crs("EPSG:4326")
        except Exception:
            return None


def round_down_nice(x: float) -> float:
    if not np.isfinite(x):
        return np.nan
    if x == 0:
        return 0.0
    p = 10 ** math.floor(math.log10(abs(x)))
    for m in [1, 2, 2.5, 5, 10]:
        step = m * p / 10 if m == 1 else m * p
    # simpler robust approach:
    candidates = np.array([1, 2, 2.5, 5, 10]) * p
    return math.floor(x / candidates[0]) * candidates[0]


def round_up_nice(x: float) -> float:
    if not np.isfinite(x):
        return np.nan
    if x == 0:
        return 0.0
    p = 10 ** math.floor(math.log10(abs(x)))
    candidates = np.array([1, 2, 2.5, 5, 10]) * p
    best = None
    for step in candidates:
        val = math.ceil(x / step) * step
        if best is None or val < best:
            best = val
    return float(best)


def choose_limits(series: pd.Series) -> tuple[float, float]:
    vals = pd.to_numeric(series, errors="coerce")
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 0.0, 1.0

    vmin = float(vals.min())
    vmax = float(vals.max())

    if abs(vmax - vmin) < 1e-12:
        if vmax == 0:
            return 0.0, 1.0
        return 0.0, float(vmax * 1.05)

    # prefer intuitive bounds for proportion-like variables
    if (vmin >= 0) and (vmax <= 1.05):
        lo = max(0.0, math.floor(vmin * 10.0) / 10.0)
        hi = min(1.0, math.ceil(vmax * 10.0) / 10.0)
        if hi <= lo:
            hi = min(1.0, lo + 0.1)
        return lo, hi

    # integer-ish metric like run length
    if vmax <= 20 and vmin >= 0:
        lo = max(0.0, math.floor(vmin))
        hi = math.ceil(vmax)
        if hi <= lo:
            hi = lo + 1.0
        return float(lo), float(hi)

    lo = math.floor(vmin * 10.0) / 10.0
    hi = math.ceil(vmax * 10.0) / 10.0
    if hi <= lo:
        hi = lo + 0.1
    return float(lo), float(hi)


def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    req = [AQUIFER_COL, LON_COL, LAT_COL] + [p[0] for p in PANELS]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing from aquifer_regime_metrics: {missing}")

    out = df.copy()
    for c in req + ([NST_COL] if NST_COL in out.columns else []):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if ELIG_COL in out.columns:
        out[ELIG_COL] = pd.to_numeric(out[ELIG_COL], errors="coerce").fillna(0)
    else:
        out[ELIG_COL] = 1

    out = out.dropna(subset=[AQUIFER_COL, LON_COL, LAT_COL]).copy()
    out[AQUIFER_COL] = out[AQUIFER_COL].astype(int)
    return out


def plot_panel(ax, df: pd.DataFrame, world, metric_col: str, title: str, unit: str):
    if world is not None:
        world.plot(ax=ax, color="#f4f4f4", edgecolor="#b8b8b8", linewidth=0.4, zorder=1)

    sub = df.dropna(subset=[metric_col]).copy()
    coverage = len(sub)

    lo, hi = choose_limits(sub[metric_col])
    norm = Normalize(vmin=lo, vmax=hi)

    sc = ax.scatter(
        sub[LON_COL].values,
        sub[LAT_COL].values,
        c=sub[metric_col].values,
        s=POINT_SIZE,
        cmap="viridis",
        norm=norm,
        linewidths=0.0,
        alpha=POINT_ALPHA,
        zorder=3
    )

    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(YMIN, YMAX)
    ax.set_title(title, fontsize=10.5)
    ax.set_xticks([-120, -60, 0, 60, 120])
    ax.set_yticks([-30, 0, 30, 60])
    ax.tick_params(labelsize=8)
    ax.grid(True, linewidth=0.35, alpha=0.25)

    cbar = plt.colorbar(sc, ax=ax, fraction=0.036, pad=0.02)
    cbar.ax.tick_params(labelsize=8)
    if unit == "proportion":
        cbar.set_label("Metric value", fontsize=8.5)
    else:
        cbar.set_label(unit, fontsize=8.5)

    ax.text(
        0.015, 0.02, f"n={coverage}",
        transform=ax.transAxes,
        ha="left", va="bottom", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="black", linewidth=0.6)
    )

    return {
        "metric": metric_col,
        "panel_title": title,
        "n_aquifers_plotted": coverage,
        "colorbar_min": lo,
        "colorbar_max": hi,
    }


def main():
    input_path = find_input_file(BASE_DIR)
    print(f"Reading input table: {input_path}")

    df = read_table(input_path)
    df = ensure_columns(df)

    sub = df[df[ELIG_COL] == 1].copy()
    if sub.empty:
        sub = df.copy()

    world = load_world()

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), constrained_layout=True)
    coverage_rows = []

    for ax, (metric_col, title, unit) in zip(axes.flat, PANELS):
        row = plot_panel(ax, sub, world, metric_col, title, unit)
        coverage_rows.append(row)

    fig.suptitle(
        "Global spatial distribution of core aquifer anomaly-regime metrics",
        fontsize=13.5
    )

    png_path = FIG_DIR / f"{FIG_STEM}.png"
    tif_path = FIG_DIR / f"{FIG_STEM}.tif"
    pdf_path = FIG_DIR / f"{FIG_STEM}.pdf"
    svg_path = FIG_DIR / f"{FIG_STEM}.svg"
    coverage_path = FIG_DIR / f"{FIG_STEM}_coverage.csv"
    caption_path = FIG_DIR / "Figure_2_caption.txt"

    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(tif_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(coverage_rows).to_csv(coverage_path, index=False)

    caption = (
        "Fig. 2 Global aquifer-scale maps of four core anomaly-regime metrics computed from the main-analysis aquifer set. "
        "Panel (a) shows the median maximum consecutive negative run length, representing persistence of negative anomaly episodes. "
        "Panel (b) shows the median fraction of negative-anomaly years. Panel (c) shows the median sign-change frequency, which "
        "captures how often aquifer anomaly sequences alternate between positive and negative states. Panel (d) shows the median "
        "negative asymmetry ratio, expressing the relative dominance of negative anomalies over positive anomalies. Each point "
        "represents one aquifer positioned by its representative longitude and latitude. Colorbar limits are set dynamically from "
        "the observed distribution of each metric to preserve interpretability and visual contrast."
    )
    caption_path.write_text(caption, encoding="utf-8")

    print("Saved:")
    print(png_path)
    print(tif_path)
    print(pdf_path)
    print(svg_path)
    print(coverage_path)
    print(caption_path)


if __name__ == "__main__":
    main()
