# -*- coding: utf-8 -*-
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(r"D:/PythonCodes/GlobalGWDrought")
if not BASE_DIR.exists():
    BASE_DIR = Path(__file__).resolve().parent

FIG_DIR = BASE_DIR / "out_paper3_figure_designs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FIG_STEM = "Figure_4_persistence_asymmetry_regime_space_revised_v4"

XCOL = "median_max_neg_run"
YCOL = "median_neg_asym_ratio"
SIZE_COL = "n_stations"
TREND_COL = "trend_binary_class"
ELIG_COL = "eligible_main"
REGION_COL = "Region"
AQUIFER_COL = "AQUIFER_ID"
TREND_SOURCE_COL = "trend_binary_source"
TREND_PERIOD_COL = "trend_period"

SIZE_MIN = 18.0
SIZE_SCALE = 7.0
ANNOTATE_TOP_N = 6
ALPHA_POINTS = 0.82

INPUT_PRIORITY = [
    "aquifer_trend_regime_comparison_revised.csv",
    "aquifer_trend_regime_comparison_revised.xlsx",
    "aquifer_trend_regime_comparison.csv",
    "aquifer_trend_regime_comparison.xlsx",
    "aquifer_regime_metrics.csv",
    "aquifer_regime_metrics.xlsx",
]

TITLE_MAP = {
    "significant_negative": "Significant negative trend",
    "negative": "Negative slope sign",
    "other": "Other aquifers",
    "non_negative": "Non-negative slope sign",
    "all_aquifers": "All aquifers",
}

def clean_period_label(text):
    s = str(text)
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("1900 1959", "1900–1959")
    s = s.replace("1960 1989", "1960–1989")
    s = s.replace("1990 2020", "1990–2020")
    s = s.replace("1900-1959", "1900–1959")
    s = s.replace("1960-1989", "1960–1989")
    s = s.replace("1990-2020", "1990–2020")
    return s

def find_input_file(base_dir):
    for name in INPUT_PRIORITY:
        p = base_dir / "out_paper3_metrics" / name
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not find revised/original aquifer comparison file or aquifer_regime_metrics in ./out_paper3_metrics."
    )

def read_table(path):
    return pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)

def ensure_columns(df):
    required = [AQUIFER_COL, XCOL, YCOL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing from input table: {missing}")

    out = df.copy()
    out[AQUIFER_COL] = pd.to_numeric(out[AQUIFER_COL], errors="coerce")
    out[XCOL] = pd.to_numeric(out[XCOL], errors="coerce")
    out[YCOL] = pd.to_numeric(out[YCOL], errors="coerce")

    if SIZE_COL not in out.columns:
        out[SIZE_COL] = 1
    out[SIZE_COL] = pd.to_numeric(out[SIZE_COL], errors="coerce").fillna(1)

    if TREND_COL not in out.columns:
        out[TREND_COL] = "all_aquifers"
    else:
        out[TREND_COL] = out[TREND_COL].fillna("other").astype(str)

    if ELIG_COL in out.columns:
        out[ELIG_COL] = pd.to_numeric(out[ELIG_COL], errors="coerce").fillna(0)
    else:
        out[ELIG_COL] = 1

    if REGION_COL not in out.columns:
        out[REGION_COL] = "All"
    if TREND_SOURCE_COL not in out.columns:
        out[TREND_SOURCE_COL] = "unknown"
    if TREND_PERIOD_COL not in out.columns:
        out[TREND_PERIOD_COL] = "unknown"

    out = out.dropna(subset=[AQUIFER_COL, XCOL, YCOL]).copy()
    out[AQUIFER_COL] = out[AQUIFER_COL].astype(int)
    return out

def compute_thresholds(df):
    sub = df[df[ELIG_COL] == 1].copy()
    if sub.empty:
        sub = df.copy()
    x_thr = float(pd.to_numeric(sub[XCOL], errors="coerce").median())
    y_thr = float(pd.to_numeric(sub[YCOL], errors="coerce").median())
    return x_thr, y_thr

def assign_quadrants(df, x_thr, y_thr):
    out = df.copy()
    xhi = out[XCOL] >= x_thr
    yhi = out[YCOL] >= y_thr
    out["quadrant"] = np.select(
        [(~xhi) & (~yhi), (~xhi) & (yhi), (xhi) & (~yhi), (xhi) & (yhi)],
        ["Q1_lowP_lowA", "Q2_lowP_highA", "Q3_highP_lowA", "Q4_highP_highA"],
        default="unknown"
    )
    return out

def marker_sizes(series):
    s = pd.to_numeric(series, errors="coerce").fillna(1).clip(lower=1)
    return SIZE_MIN + SIZE_SCALE * np.sqrt(s.to_numpy(dtype=float))

def pretty_trend_label(value):
    return TITLE_MAP.get(str(value), str(value).replace("_", " "))

def format_axes(ax, x_thr, y_thr):
    ax.axvline(x_thr, linestyle="--", linewidth=1.1)
    ax.axhline(y_thr, linestyle="--", linewidth=1.1)
    ax.set_xlabel("Persistence metric: median maximum consecutive negative run length (years)")
    ax.set_ylabel("Asymmetry metric: median negative asymmetry ratio (proportion)")
    ax.grid(True, linewidth=0.5, alpha=0.35)

    ax.text(0.02, 0.05, "Lower persistence\nLower negative dominance", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.7))
    ax.text(0.02, 0.95, "Lower persistence\nHigher negative dominance", transform=ax.transAxes,
            ha="left", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.7))
    ax.text(0.98, 0.05, "Higher persistence\nLower negative dominance", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.7))
    ax.text(0.98, 0.95, "Higher persistence\nHigher negative dominance", transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.7))

def annotate_top_points(ax, df):
    if df.empty:
        return
    tmp = df.copy()
    tmp["rank_score"] = (
        pd.to_numeric(tmp["median_max_neg_run"], errors="coerce").fillna(0)
        * pd.to_numeric(tmp["median_neg_asym_ratio"], errors="coerce").fillna(0)
        * np.log1p(pd.to_numeric(tmp["n_stations"], errors="coerce").fillna(1))
    )
    tmp = tmp.sort_values("rank_score", ascending=False).head(ANNOTATE_TOP_N)
    for _, row in tmp.iterrows():
        ax.annotate(
            str(int(row[AQUIFER_COL])),
            (row[XCOL], row[YCOL]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=7.5
        )

def make_quadrant_count_table(df):
    return (
        df.groupby([TREND_COL, "quadrant"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values([TREND_COL, "quadrant"])
        .reset_index(drop=True)
    )

def main():
    input_path = find_input_file(BASE_DIR)
    print(f"Reading input table: {input_path}")
    df = ensure_columns(read_table(input_path))

    sub = df[df[ELIG_COL] == 1].copy()
    if sub.empty:
        sub = df.copy()

    x_thr, y_thr = compute_thresholds(sub)
    sub = assign_quadrants(sub, x_thr, y_thr)

    trend_source = str(sub[TREND_SOURCE_COL].iloc[0]) if len(sub) else "unknown"
    trend_period = clean_period_label(sub[TREND_PERIOD_COL].iloc[0]) if len(sub) else "unknown"

    fig, ax = plt.subplots(figsize=(10.9, 8.8))

    trend_groups = list(sub[TREND_COL].dropna().astype(str).unique())
    if not trend_groups:
        trend_groups = ["all_aquifers"]

    for grp in trend_groups:
        g = sub[sub[TREND_COL].astype(str) == grp].copy()
        ax.scatter(
            g[XCOL], g[YCOL],
            s=marker_sizes(g[SIZE_COL]),
            alpha=ALPHA_POINTS,
            label=f"{pretty_trend_label(grp)} (n={len(g)})"
        )

    format_axes(ax, x_thr, y_thr)
    annotate_top_points(ax, sub[sub["quadrant"] == "Q4_highP_highA"].copy())

    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.82, 0.28),
        frameon=True,
        framealpha=1.0,
        fontsize=9,
        title="Trend class"
    )
    if legend is not None and legend.get_title() is not None:
        legend.get_title().set_fontsize(9)

    if trend_source == "sign_based":
        title = f"Aquifer persistence–asymmetry regime space ({trend_period}; slope-sign classes)"
    elif trend_source == "significance_based":
        title = f"Aquifer persistence–asymmetry regime space ({trend_period}; significance-defined classes)"
    else:
        title = "Aquifer persistence–asymmetry regime space"
    ax.set_title(title)

    note = (
        f"Aquifers shown: {len(sub):,}\n"
        f"x-threshold = {x_thr:.2f}\n"
        f"y-threshold = {y_thr:.4f}\n"
        f"Trend period: {trend_period}\n"
        f"Trend source: {trend_source}\n"
        "Point size ~ number of stations"
    )
    ax.text(
        0.015, 0.985, note,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.7)
    )

    png_path = FIG_DIR / f"{FIG_STEM}.png"
    tif_path = FIG_DIR / f"{FIG_STEM}.tif"
    pdf_path = FIG_DIR / f"{FIG_STEM}.pdf"
    svg_path = FIG_DIR / f"{FIG_STEM}.svg"
    counts_path = FIG_DIR / f"{FIG_STEM}_quadrant_counts.csv"
    caption_path = FIG_DIR / "Figure_4_caption_revised_v4.txt"

    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(tif_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    counts = make_quadrant_count_table(sub)
    counts.to_csv(counts_path, index=False)

    caption = (
        "Fig. 4 Persistence–asymmetry regime space for aquifers. Each point represents one aquifer, positioned by "
        "the median maximum consecutive negative run length and the median negative asymmetry ratio. Dashed reference "
        "lines mark the median values of both metrics across the main-analysis aquifer set and partition the figure into "
        "four conceptual regimes. In the present 1990–2020 comparison, trend colors are based on slope direction "
        "(negative vs non-negative) because significance-based trend classes collapsed to a single category. "
        "Point size scales with the number of stations contributing to each aquifer. Aquifer IDs are annotated for the "
        "highest-ranked aquifers in the upper-right regime, where persistence and negative dominance are both elevated."
    )
    caption_path.write_text(caption, encoding="utf-8")

    print("Saved:")
    print(png_path)
    print(tif_path)
    print(pdf_path)
    print(svg_path)
    print(counts_path)
    print(caption_path)

if __name__ == "__main__":
    main()
