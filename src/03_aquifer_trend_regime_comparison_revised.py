# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(r"D:/PythonCodes/GlobalGWDrought")
if not BASE_DIR.exists():
    BASE_DIR = Path(__file__).resolve().parent

PAPER3_DIR = BASE_DIR / "out_paper3_metrics"
PAPER3_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
PERSISTENCE_METRIC = "median_max_neg_run"
PERSISTENCE_THRESHOLD_MODE = "median"   # "median" or "quantile"
PERSISTENCE_THRESHOLD_QUANTILE = 0.75

TREND_PRIORITY = [
    "aquifer_trend_summary_1990_2020.csv",
    "aquifer_trend_summary_1990_2020.xlsx",
    "aquifer_trend_summary.csv",
    "aquifer_trend_summary.xlsx",
    "aquifer_trend_summary_1960_1989.csv",
    "aquifer_trend_summary_1960_1989.xlsx",
    "aquifer_trend_summary_1900_1959.csv",
    "aquifer_trend_summary_1900_1959.xlsx",
]

def find_aquifer_regime_file(base_dir):
    candidates = [
        base_dir / "out_paper3_metrics" / "aquifer_regime_metrics.csv",
        base_dir / "out_paper3_metrics" / "aquifer_regime_metrics.xlsx",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Could not find aquifer_regime_metrics.csv or aquifer_regime_metrics.xlsx in ./out_paper3_metrics.")

def find_trend_file(base_dir):
    search_dirs = [base_dir, base_dir / "out_anomalies", base_dir / "out_paper3_metrics"]
    for name in TREND_PRIORITY:
        for folder in search_dirs:
            p = folder / name
            if p.exists():
                return p

    candidates = []
    for folder in search_dirs:
        candidates.extend(sorted(folder.glob("aquifer_trend_summary*.csv")))
        candidates.extend(sorted(folder.glob("aquifer_trend_summary*.xlsx")))
    if not candidates:
        raise FileNotFoundError("Could not find any aquifer_trend_summary*.csv or *.xlsx.")
    return sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]

def read_table(path):
    return pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)

def normalize_aquifer_id(df):
    if "AQUIFER_ID" not in df.columns:
        for c in df.columns:
            if str(c).strip().lower() == "aquifer_id":
                df = df.rename(columns={c: "AQUIFER_ID"})
                break
    if "AQUIFER_ID" not in df.columns:
        raise ValueError("AQUIFER_ID column not found.")
    df["AQUIFER_ID"] = pd.to_numeric(df["AQUIFER_ID"], errors="coerce")
    df = df.dropna(subset=["AQUIFER_ID"]).copy()
    df["AQUIFER_ID"] = df["AQUIFER_ID"].astype(int)
    return df

def infer_period_label(path, df):
    if "Period_label" in df.columns:
        vals = df["Period_label"].dropna().astype(str).unique().tolist()
        if len(vals) == 1:
            return vals[0]
    name = path.stem.lower()
    if "1990_2020" in name:
        return "1990–2020"
    if "1960_1989" in name:
        return "1960–1989"
    if "1900_1959" in name:
        return "1900–1959"
    return "overall"

def build_trend_fields(df, period_label):
    out = df.copy()

    if "sen_slope" not in out.columns:
        raise ValueError("sen_slope column not found in trend summary.")
    if "mk_p" not in out.columns:
        raise ValueError("mk_p column not found in trend summary.")
    if "trend_class" not in out.columns:
        raise ValueError("trend_class column not found in trend summary.")
    if "trend_sign" not in out.columns:
        raise ValueError("trend_sign column not found in trend summary.")

    out["trend_slope"] = pd.to_numeric(out["sen_slope"], errors="coerce")
    out["trend_p"] = pd.to_numeric(out["mk_p"], errors="coerce")
    out["trend_class_full"] = out["trend_class"].astype(str)
    out["trend_sign"] = out["trend_sign"].astype(str).str.strip().str.lower()
    out["trend_significant"] = out["trend_p"] < ALPHA
    out["trend_period"] = period_label

    out["trend_binary_sig"] = np.where(
        (out["trend_significant"] == True) & (out["trend_slope"] < 0),
        "significant_negative",
        "other"
    )

    out["trend_binary_sign"] = np.where(
        out["trend_sign"] == "negative",
        "negative",
        "non_negative"
    )

    sig_unique = pd.unique(out["trend_binary_sig"])
    if len(sig_unique) > 1:
        out["trend_binary_class"] = out["trend_binary_sig"]
        out["trend_binary_source"] = "significance_based"
    else:
        out["trend_binary_class"] = out["trend_binary_sign"]
        out["trend_binary_source"] = "sign_based"

    return out

def compute_persistence_threshold(aq, metric):
    sub = aq[aq["eligible_main"] == 1].copy() if "eligible_main" in aq.columns else aq.copy()
    vals = pd.to_numeric(sub[metric], errors="coerce")
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan
    if PERSISTENCE_THRESHOLD_MODE == "quantile":
        return float(np.quantile(vals, PERSISTENCE_THRESHOLD_QUANTILE))
    return float(np.median(vals))

def build_regime_classes(df):
    out = df.copy()
    if PERSISTENCE_METRIC not in out.columns:
        raise ValueError(f"Persistence metric column not found: {PERSISTENCE_METRIC}")
    threshold = compute_persistence_threshold(out, PERSISTENCE_METRIC)
    out["persistence_metric"] = pd.to_numeric(out[PERSISTENCE_METRIC], errors="coerce")
    out["persistence_threshold"] = threshold
    out["persistence_class"] = np.where(
        out["persistence_metric"].notna(),
        np.where(out["persistence_metric"] >= threshold, "high_persistence", "low_persistence"),
        "unknown"
    )
    out["regime_class"] = out["trend_binary_class"].astype(str) + "__" + out["persistence_class"].astype(str)
    return out, threshold

def write_summary(df, regime_path, trend_path, out_path, threshold, period_label):
    lines = []
    lines.append("Paper 3 – revised aquifer trend/regime comparison summary")
    lines.append("")
    lines.append(f"Aquifer regime input: {regime_path}")
    lines.append(f"Trend summary input: {trend_path}")
    lines.append(f"Trend period used: {period_label}")
    lines.append(f"Matched aquifers: {len(df):,}")
    lines.append("")
    lines.append(f"Chosen binary trend source: {df['trend_binary_source'].iloc[0] if len(df) else 'NA'}")
    lines.append("")
    lines.append("trend_class_full counts:")
    for k, v in df["trend_class_full"].value_counts(dropna=False).to_dict().items():
        lines.append(f"  {k}: {v:,}")
    lines.append("")
    lines.append("trend_sign counts:")
    for k, v in df["trend_sign"].value_counts(dropna=False).to_dict().items():
        lines.append(f"  {k}: {v:,}")
    lines.append("")
    lines.append("trend_binary_sig counts:")
    for k, v in df["trend_binary_sig"].value_counts(dropna=False).to_dict().items():
        lines.append(f"  {k}: {v:,}")
    lines.append("")
    lines.append("trend_binary_sign counts:")
    for k, v in df["trend_binary_sign"].value_counts(dropna=False).to_dict().items():
        lines.append(f"  {k}: {v:,}")
    lines.append("")
    lines.append("trend_binary_class counts (used in comparison):")
    for k, v in df["trend_binary_class"].value_counts(dropna=False).to_dict().items():
        lines.append(f"  {k}: {v:,}")
    lines.append("")
    lines.append(f"Persistence metric: {PERSISTENCE_METRIC}")
    lines.append(f"Persistence threshold mode: {PERSISTENCE_THRESHOLD_MODE}")
    if PERSISTENCE_THRESHOLD_MODE == "quantile":
        lines.append(f"Persistence threshold quantile: {PERSISTENCE_THRESHOLD_QUANTILE}")
    lines.append(f"Persistence threshold value: {threshold:.6f}" if pd.notna(threshold) else "Persistence threshold value: NaN")
    lines.append("")
    lines.append("Regime class counts:")
    for k, v in df["regime_class"].value_counts(dropna=False).to_dict().items():
        lines.append(f"  {k}: {v:,}")
    out_path.write_text("\n".join(lines), encoding="utf-8")

def main():
    regime_path = find_aquifer_regime_file(BASE_DIR)
    trend_path = find_trend_file(BASE_DIR)

    print(f"Loading aquifer regime metrics from: {regime_path}")
    aq = normalize_aquifer_id(read_table(regime_path))

    print(f"Loading trend summary from: {trend_path}")
    tr = normalize_aquifer_id(read_table(trend_path))
    period_label = infer_period_label(trend_path, tr)
    tr = build_trend_fields(tr, period_label)

    keep = [
        "AQUIFER_ID",
        "trend_period",
        "trend_slope",
        "trend_p",
        "trend_significant",
        "trend_class_full",
        "trend_sign",
        "trend_binary_sig",
        "trend_binary_sign",
        "trend_binary_class",
        "trend_binary_source",
    ]
    tr_small = tr[keep].copy()

    merged = aq.merge(tr_small, on="AQUIFER_ID", how="inner")
    merged, threshold = build_regime_classes(merged)

    csv_path = PAPER3_DIR / "aquifer_trend_regime_comparison_revised.csv"
    xlsx_path = PAPER3_DIR / "aquifer_trend_regime_comparison_revised.xlsx"
    tsv_path = PAPER3_DIR / "aquifer_trend_regime_comparison_revised.tsv"
    txt_path = PAPER3_DIR / "aquifer_trend_regime_comparison_revised_summary.txt"

    merged.to_csv(csv_path, index=False)
    merged.to_excel(xlsx_path, index=False)
    merged.to_csv(tsv_path, sep="\t", index=False)
    write_summary(merged, regime_path, trend_path, txt_path, threshold, period_label)

    print("Saved:")
    print(csv_path)
    print(xlsx_path)
    print(tsv_path)
    print(txt_path)

if __name__ == "__main__":
    main()
