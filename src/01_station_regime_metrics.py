# -*- coding: utf-8 -*-
"""
Paper 3 – station regime metrics from station_anomalies_all

This script reads the QC-clean annual anomaly contract and computes station-scale
groundwater anomaly regime metrics for the third paper.

Primary outputs
---------------
./out_paper3_metrics/station_regime_metrics.csv
./out_paper3_metrics/station_regime_metrics.xlsx
./out_paper3_metrics/station_regime_metrics.tsv
./out_paper3_metrics/station_regime_metrics_summary.txt

Input search order
------------------
1) ./out_anomalies/station_anomalies_all.csv
2) ./out_anomalies/station_anomalies_all.zip
3) ./in_anomalies/station_anomalies_all.csv
4) ./in_anomalies/station_anomalies_all.zip
"""

from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

BASE_DIR = Path(r"D:/PythonCodes/GlobalGWDrought")
if not BASE_DIR.exists():
    BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "out_paper3_metrics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_ANOMS_MAIN = 10
MIN_ANOMS_ROBUST = 15

REGION_BOUNDS = {
    "US": {"lon_min": -130.0, "lon_max": -60.0, "lat_min": 20.0, "lat_max": 55.0},
    "Europe": {"lon_min": -15.0, "lon_max": 35.0, "lat_min": 30.0, "lat_max": 72.0},
}


def region_from_lonlat(lon: float, lat: float) -> str:
    try:
        lon = float(lon)
        lat = float(lat)
    except Exception:
        return "Other world"
    b = REGION_BOUNDS["US"]
    if b["lon_min"] <= lon <= b["lon_max"] and b["lat_min"] <= lat <= b["lat_max"]:
        return "US"
    b = REGION_BOUNDS["Europe"]
    if b["lon_min"] <= lon <= b["lon_max"] and b["lat_min"] <= lat <= b["lat_max"]:
        return "Europe"
    return "Other world"


def find_input_file(base_dir: Path) -> Path:
    candidates = [
        base_dir / "out_anomalies" / "station_anomalies_all.csv",
        base_dir / "out_anomalies" / "station_anomalies_all.zip",
        base_dir / "in_anomalies" / "station_anomalies_all.csv",
        base_dir / "in_anomalies" / "station_anomalies_all.zip",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Could not find station_anomalies_all in out_anomalies or in_anomalies (csv or zip).")


def load_station_anomalies(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with ZipFile(path, "r") as zf:
            csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csvs:
                raise FileNotFoundError(f"No CSV file found inside zip archive: {path}")
            with zf.open(csvs[0]) as f:
                df = pd.read_csv(f)
    else:
        df = pd.read_csv(path)

    required = {"StnID", "Year", "Lat", "Lon", "Anomaly"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input file is missing required columns: {sorted(missing)}")

    keep = ["StnID", "Year", "Lat", "Lon", "Anomaly"]
    if "SourceType" in df.columns:
        keep.append("SourceType")
    df = df[keep].copy()

    df["StnID"] = df["StnID"].astype(str)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Lat"] = pd.to_numeric(df["Lat"], errors="coerce")
    df["Lon"] = pd.to_numeric(df["Lon"], errors="coerce")
    df["Anomaly"] = pd.to_numeric(df["Anomaly"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Year", "Lat", "Lon", "Anomaly"]).copy()
    df["Year"] = df["Year"].astype(int)

    if "SourceType" not in df.columns:
        df["SourceType"] = "unknown"

    return df.sort_values(["StnID", "Year"]).reset_index(drop=True)


def sign_change_frequency(values: np.ndarray) -> float:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    vals = vals[vals != 0]
    if vals.size <= 1:
        return np.nan
    signs = np.sign(vals)
    changes = np.sum(signs[1:] != signs[:-1])
    return float(changes / (len(vals) - 1))


def negative_runs(values: np.ndarray) -> list:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    runs = []
    current = 0
    for v in vals:
        if v < 0:
            current += 1
        else:
            if current > 0:
                runs.append(current)
                current = 0
    if current > 0:
        runs.append(current)
    return runs


def source_regime(series: pd.Series) -> str:
    vals = sorted(set(str(x) for x in series.dropna().astype(str)))
    if not vals:
        return "unknown"
    if len(vals) == 1:
        return vals[0]
    return "mixed"


def compute_station_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stnid, g in df.groupby("StnID", sort=False):
        g = g.sort_values("Year").copy()
        a = g["Anomaly"].to_numpy(dtype=float)
        lat = float(g["Lat"].iloc[0])
        lon = float(g["Lon"].iloc[0])

        n_anom = int(len(g))
        n_neg = int(np.sum(a < 0))
        n_pos = int(np.sum(a > 0))
        n_zero = int(np.sum(a == 0))

        runs = negative_runs(a)
        max_neg_run = int(max(runs)) if runs else 0
        mean_neg_run = float(np.mean(runs)) if runs else 0.0

        frac_neg = float(n_neg / n_anom) if n_anom > 0 else np.nan
        scf = sign_change_frequency(a)

        sum_neg_abs = float(np.abs(a[a < 0]).sum()) if n_neg > 0 else 0.0
        sum_pos = float(a[a > 0].sum()) if n_pos > 0 else 0.0
        denom = sum_neg_abs + sum_pos
        neg_asym_ratio = float(sum_neg_abs / denom) if denom > 0 else np.nan

        rows.append({
            "StnID": stnid,
            "Lat": lat,
            "Lon": lon,
            "Region": region_from_lonlat(lon, lat),
            "SourceRegime": source_regime(g["SourceType"]),
            "first_year": int(g["Year"].min()),
            "last_year": int(g["Year"].max()),
            "n_anom": n_anom,
            "n_neg": n_neg,
            "n_pos": n_pos,
            "n_zero": n_zero,
            "max_neg_run": max_neg_run,
            "mean_neg_run": round(mean_neg_run, 6),
            "frac_neg": round(frac_neg, 6) if pd.notna(frac_neg) else np.nan,
            "sign_change_freq": round(scf, 6) if pd.notna(scf) else np.nan,
            "sum_neg_abs": round(sum_neg_abs, 6),
            "sum_pos": round(sum_pos, 6),
            "neg_asym_ratio": round(neg_asym_ratio, 6) if pd.notna(neg_asym_ratio) else np.nan,
            "eligible_main": int(n_anom >= MIN_ANOMS_MAIN),
            "eligible_robust": int(n_anom >= MIN_ANOMS_ROBUST),
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(
        ["eligible_main", "n_anom", "max_neg_run", "frac_neg"],
        ascending=[False, False, False, False]
    ).reset_index(drop=True)
    return out


def write_summary(df: pd.DataFrame, input_path: Path, out_path: Path) -> None:
    total = len(df)
    n_main = int(df["eligible_main"].sum())
    n_rob = int(df["eligible_robust"].sum())

    lines = [
        "Paper 3 – station regime metrics summary",
        "",
        f"Input file: {input_path}",
        f"Total stations: {total:,}",
        f"Eligible stations (n_anom >= {MIN_ANOMS_MAIN}): {n_main:,}",
        f"Eligible stations (n_anom >= {MIN_ANOMS_ROBUST}): {n_rob:,}",
        "",
        "Region counts:",
    ]
    for k, v in df["Region"].value_counts(dropna=False).to_dict().items():
        lines.append(f"  {k}: {v:,}")
    lines.extend(["", "Source regime counts:"])
    for k, v in df["SourceRegime"].value_counts(dropna=False).to_dict().items():
        lines.append(f"  {k}: {v:,}")
    lines.extend(["", "Main-metric medians among eligible_main stations:"])
    sub = df[df["eligible_main"] == 1].copy()
    if len(sub):
        for c in ["max_neg_run", "mean_neg_run", "frac_neg", "sign_change_freq", "neg_asym_ratio"]:
            lines.append(f"  {c}: {sub[c].median():.4f}")
    else:
        lines.append("  No stations satisfy the main threshold.")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    input_path = find_input_file(BASE_DIR)
    print(f"Loading station anomalies from: {input_path}")
    df = load_station_anomalies(input_path)
    print(f"Loaded rows: {len(df):,}")

    metrics = compute_station_metrics(df)

    csv_path = OUT_DIR / "station_regime_metrics.csv"
    xlsx_path = OUT_DIR / "station_regime_metrics.xlsx"
    tsv_path = OUT_DIR / "station_regime_metrics.tsv"
    txt_path = OUT_DIR / "station_regime_metrics_summary.txt"

    metrics.to_csv(csv_path, index=False)
    metrics.to_excel(xlsx_path, index=False)
    metrics.to_csv(tsv_path, sep="\t", index=False)
    write_summary(metrics, input_path, txt_path)

    print("Saved:")
    print(csv_path)
    print(xlsx_path)
    print(tsv_path)
    print(txt_path)


if __name__ == "__main__":
    main()
