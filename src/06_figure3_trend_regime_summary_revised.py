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

FIG_STEM = "Figure_3_trend_regime_summary_revised_v4"

ELIG_COL = "eligible_main"
TREND_COL = "trend_binary_class"
PERSIST_COL = "persistence_class"
AQUIFER_COL = "AQUIFER_ID"
TREND_SOURCE_COL = "trend_binary_source"
TREND_PERIOD_COL = "trend_period"

INPUT_PRIORITY = [
    "aquifer_trend_regime_comparison_revised.csv",
    "aquifer_trend_regime_comparison_revised.xlsx",
    "aquifer_trend_regime_comparison.csv",
    "aquifer_trend_regime_comparison.xlsx",
]

DEFAULT_TREND_ORDER = [
    "significant_negative",
    "negative",
    "other",
    "non_negative",
]

DEFAULT_PERSIST_ORDER = [
    "high_persistence",
    "low_persistence",
]

TITLE_MAP = {
    "significant_negative": "Significant negative trend",
    "negative": "Negative slope sign",
    "other": "Other aquifers",
    "non_negative": "Non-negative slope sign",
    "high_persistence": "High persistence",
    "low_persistence": "Low persistence",
}

CMAP_COUNTS = "viridis"
CMAP_PCT = "magma"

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
        "Could not find revised or original aquifer_trend_regime_comparison file in ./out_paper3_metrics."
    )

def read_table(path):
    return pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)

def ensure_columns(df):
    required = [AQUIFER_COL, TREND_COL, PERSIST_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing from input table: {missing}")

    out = df.copy()
    out[AQUIFER_COL] = pd.to_numeric(out[AQUIFER_COL], errors="coerce")
    out[TREND_COL] = out[TREND_COL].fillna("other").astype(str)
    out[PERSIST_COL] = out[PERSIST_COL].fillna("unknown").astype(str)

    if ELIG_COL in out.columns:
        out[ELIG_COL] = pd.to_numeric(out[ELIG_COL], errors="coerce").fillna(0)
    else:
        out[ELIG_COL] = 1

    if TREND_SOURCE_COL not in out.columns:
        out[TREND_SOURCE_COL] = "unknown"
    if TREND_PERIOD_COL not in out.columns:
        out[TREND_PERIOD_COL] = "unknown"

    out = out.dropna(subset=[AQUIFER_COL]).copy()
    out[AQUIFER_COL] = out[AQUIFER_COL].astype(int)
    return out

def choose_orders(df):
    trend_vals = list(pd.unique(df[TREND_COL]))
    persist_vals = list(pd.unique(df[PERSIST_COL]))

    trend_order = [x for x in DEFAULT_TREND_ORDER if x in trend_vals]
    trend_order += [x for x in trend_vals if x not in trend_order]

    persist_order = [x for x in DEFAULT_PERSIST_ORDER if x in persist_vals]
    persist_order += [x for x in persist_vals if x not in persist_order]

    return trend_order, persist_order

def make_tables(df, trend_order, persist_order):
    count_tbl = pd.crosstab(df[TREND_COL], df[PERSIST_COL])
    count_tbl = count_tbl.reindex(index=trend_order, columns=persist_order, fill_value=0)
    row_pct_tbl = count_tbl.div(count_tbl.sum(axis=1).replace(0, np.nan), axis=0) * 100.0
    row_pct_tbl = row_pct_tbl.fillna(0.0)
    return count_tbl, row_pct_tbl

def pretty_labels(labels):
    return [TITLE_MAP.get(str(x), str(x).replace("_", " ")) for x in labels]

def draw_heatmap(ax, table, cmap, title, fmt, cbar_label, cbar_pad=0.03):
    im = ax.imshow(table.values, aspect="auto", cmap=cmap)

    ax.set_xticks(np.arange(table.shape[1]))
    ax.set_yticks(np.arange(table.shape[0]))
    ax.set_xticklabels(pretty_labels(table.columns), rotation=18, ha="right", fontsize=10)
    ax.set_yticklabels(pretty_labels(table.index), fontsize=10)
    ax.set_title(title, fontsize=11.5, pad=8)

    ax.set_xticks(np.arange(-0.5, table.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, table.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
    ax.tick_params(which="minor", bottom=False, left=False)

    vals = table.values
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            val = vals[i, j]
            txt = f"{int(round(val))}" if fmt == "int" else f"{val:.1f}%"
            ax.text(
                j, i, txt,
                ha="center", va="center",
                fontsize=13.5, fontweight="bold", color="black",
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor="white",
                    edgecolor="black",
                    linewidth=0.9,
                    alpha=0.90
                )
            )

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=cbar_pad)
    cbar.ax.tick_params(labelsize=8.5)
    cbar.set_label(cbar_label, fontsize=9)

def main():
    input_path = find_input_file(BASE_DIR)
    print(f"Reading input table: {input_path}")
    df = ensure_columns(read_table(input_path))

    sub = df[df[ELIG_COL] == 1].copy()
    if sub.empty:
        sub = df.copy()

    trend_order, persist_order = choose_orders(sub)
    count_tbl, row_pct_tbl = make_tables(sub, trend_order, persist_order)

    trend_source = str(sub[TREND_SOURCE_COL].iloc[0]) if len(sub) else "unknown"
    trend_period = clean_period_label(sub[TREND_PERIOD_COL].iloc[0]) if len(sub) else "unknown"

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2), constrained_layout=True)

    draw_heatmap(
        axes[0], count_tbl, CMAP_COUNTS,
        "(a) Aquifer counts by trend and persistence class",
        "int", "Aquifer count", cbar_pad=0.03
    )
    draw_heatmap(
        axes[1], row_pct_tbl, CMAP_PCT,
        "(b) Row-wise percentage structure",
        "pct", "Row percentage (%)", cbar_pad=0.015
    )

    if trend_source == "sign_based":
        suptitle = f"Summary distribution of aquifers across slope-sign and persistence classes ({trend_period})"
    elif trend_source == "significance_based":
        suptitle = f"Summary distribution of aquifers across significant-trend and persistence classes ({trend_period})"
    else:
        suptitle = "Summary distribution of aquifers across trend–persistence classes"
    fig.suptitle(suptitle, fontsize=13.5)

    note = (
        f"Main-analysis aquifers shown: {len(sub):,}\n"
        f"Trend period: {trend_period}\n"
        f"Trend source: {trend_source}\n"
        "Rows: trend classes\n"
        "Columns: persistence classes"
    )
    axes[1].text(
        0.92, -0.20, note,
        transform=axes[1].transAxes,
        ha="left", va="top", fontsize=8.7,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.6)
    )

    png_path = FIG_DIR / f"{FIG_STEM}.png"
    tif_path = FIG_DIR / f"{FIG_STEM}.tif"
    pdf_path = FIG_DIR / f"{FIG_STEM}.pdf"
    svg_path = FIG_DIR / f"{FIG_STEM}.svg"
    counts_path = FIG_DIR / f"{FIG_STEM}_counts.csv"
    pct_path = FIG_DIR / f"{FIG_STEM}_row_percentages.csv"
    caption_path = FIG_DIR / "Figure_3_caption_revised_v4.txt"

    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(tif_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    count_tbl.to_csv(counts_path)
    row_pct_tbl.to_csv(pct_path)

    caption = (
        "Fig. 3 Summary distribution of aquifers across trend–persistence classes. "
        "Panel (a) shows the number of aquifers assigned to each combination of trend class and persistence class "
        "in the matched aquifer set. Panel (b) shows the same classification as row-wise percentages. "
        "In the present 1990–2020 comparison, no aquifer-scale trends were statistically significant at the adopted threshold, "
        "so the binary trend comparison is based on slope direction (negative vs non-negative) rather than significance-defined classes. "
        "Together, these panels summarize how persistence-based anomaly-regime diagnostics relate to slope-direction screening."
    )
    caption_path.write_text(caption, encoding="utf-8")

    print("Saved:")
    print(png_path)
    print(tif_path)
    print(pdf_path)
    print(svg_path)
    print(counts_path)
    print(pct_path)
    print(caption_path)

if __name__ == "__main__":
    main()
