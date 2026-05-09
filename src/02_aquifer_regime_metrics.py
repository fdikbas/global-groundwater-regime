# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import geopandas as gpd
    HAS_GPD = True
except Exception:
    HAS_GPD = False

BASE_DIR = Path(r"D:/PythonCodes/GlobalGWDrought")
if not BASE_DIR.exists():
    BASE_DIR = Path(__file__).resolve().parent

PAPER3_DIR = BASE_DIR / "out_paper3_metrics"
PAPER3_DIR.mkdir(parents=True, exist_ok=True)

MIN_STATIONS_MAIN = 5
MIN_STATIONS_ROBUST = 8

REGION_BOUNDS = {
    "US": {"lon_min": -130.0, "lon_max": -60.0, "lat_min": 20.0, "lat_max": 55.0},
    "Europe": {"lon_min": -15.0, "lon_max": 35.0, "lat_min": 30.0, "lat_max": 72.0},
}

def region_from_lonlat(lon, lat):
    try:
        lon = float(lon); lat = float(lat)
    except Exception:
        return "Other world"
    b = REGION_BOUNDS["US"]
    if b["lon_min"] <= lon <= b["lon_max"] and b["lat_min"] <= lat <= b["lat_max"]:
        return "US"
    b = REGION_BOUNDS["Europe"]
    if b["lon_min"] <= lon <= b["lon_max"] and b["lat_min"] <= lat <= b["lat_max"]:
        return "Europe"
    return "Other world"

def find_station_metrics_file(base_dir):
    candidates = [
        base_dir / "out_paper3_metrics" / "station_regime_metrics.csv",
        base_dir / "out_paper3_metrics" / "station_regime_metrics.xlsx",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Could not find station_regime_metrics.csv or station_regime_metrics.xlsx in ./out_paper3_metrics.")

def load_station_metrics(path):
    df = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)
    required = {"StnID", "Lat", "Lon", "n_anom", "max_neg_run", "mean_neg_run", "frac_neg", "sign_change_freq", "neg_asym_ratio"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"station_regime_metrics file is missing required columns: {sorted(missing)}")
    df["StnID"] = df["StnID"].astype(str)
    for c in ["Lat", "Lon", "n_anom", "max_neg_run", "mean_neg_run", "frac_neg", "sign_change_freq", "neg_asym_ratio"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "AQUIFER_ID" in df.columns:
        df["AQUIFER_ID"] = pd.to_numeric(df["AQUIFER_ID"], errors="coerce")
    return df

def try_attach_aquifer_from_decadal(base_dir, stn):
    candidates = [
        base_dir / "out_anomalies" / "station_decadal_stats_with_aquifer.csv",
        base_dir / "out_anomalies" / "station_decadal_stats.csv",
        base_dir / "in_anomalies" / "station_decadal_stats.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            dec = pd.read_csv(path)
        except Exception:
            continue
        if "StnID" not in dec.columns or "AQUIFER_ID" not in dec.columns:
            continue
        dec["StnID"] = dec["StnID"].astype(str)
        dec["AQUIFER_ID"] = pd.to_numeric(dec["AQUIFER_ID"], errors="coerce")
        dec = dec.dropna(subset=["AQUIFER_ID"]).copy()
        if dec.empty:
            continue
        mapper = dec[["StnID", "AQUIFER_ID"]].sort_values(["StnID", "AQUIFER_ID"]).drop_duplicates(subset=["StnID"], keep="first")
        out = stn.merge(mapper, on="StnID", how="left", suffixes=("", "_from_decadal"))
        if "AQUIFER_ID_from_decadal" in out.columns:
            if "AQUIFER_ID" not in out.columns:
                out = out.rename(columns={"AQUIFER_ID_from_decadal": "AQUIFER_ID"})
            else:
                out["AQUIFER_ID"] = out["AQUIFER_ID"].where(out["AQUIFER_ID"].notna(), out["AQUIFER_ID_from_decadal"])
                out = out.drop(columns=["AQUIFER_ID_from_decadal"])
        return out
    return stn

def try_attach_aquifer_from_spatial_join(base_dir, stn):
    shp_path = base_dir / "in_shapefile" / "jasechko_et_al_2024_aquifers.shp"
    if not shp_path.exists() or not HAS_GPD:
        return stn
    try:
        pts = stn.dropna(subset=["Lon", "Lat"]).copy()
        if pts.empty:
            return stn
        gpts = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts["Lon"].astype(float), pts["Lat"].astype(float)), crs="EPSG:4326")
        aq = gpd.read_file(shp_path)
        if aq.empty:
            return stn
        if aq.crs is None:
            aq = aq.set_crs("EPSG:4326")
        else:
            aq = aq.to_crs("EPSG:4326")
        aq = aq.reset_index().rename(columns={"index": "AQUIFER_ID"})
        aq = aq[["AQUIFER_ID", "geometry"]]
        try:
            joined = gpd.sjoin(gpts, aq, how="left", predicate="intersects")
        except TypeError:
            joined = gpd.sjoin(gpts, aq, how="left", op="intersects")
        if "AQUIFER_ID" not in joined.columns:
            return stn
        mapper = joined[["StnID", "AQUIFER_ID"]].dropna(subset=["AQUIFER_ID"]).sort_values(["StnID", "AQUIFER_ID"]).drop_duplicates(subset=["StnID"], keep="first")
        if mapper.empty:
            return stn
        out = stn.merge(mapper, on="StnID", how="left", suffixes=("", "_spatial"))
        if "AQUIFER_ID_spatial" in out.columns:
            if "AQUIFER_ID" not in out.columns:
                out = out.rename(columns={"AQUIFER_ID_spatial": "AQUIFER_ID"})
            else:
                out["AQUIFER_ID"] = out["AQUIFER_ID"].where(out["AQUIFER_ID"].notna(), out["AQUIFER_ID_spatial"])
                out = out.drop(columns=["AQUIFER_ID_spatial"])
        return out
    except Exception:
        return stn

def ensure_aquifer_ids(base_dir, stn):
    if "AQUIFER_ID" in stn.columns and stn["AQUIFER_ID"].notna().any():
        return stn
    out = try_attach_aquifer_from_decadal(base_dir, stn)
    if "AQUIFER_ID" in out.columns and out["AQUIFER_ID"].notna().any():
        return out
    return try_attach_aquifer_from_spatial_join(base_dir, out)

def source_regime_for_aquifer(series):
    vals = sorted(set(str(x) for x in series.dropna().astype(str)))
    if not vals:
        return "unknown"
    if len(vals) == 1:
        return vals[0]
    return "mixed"

def agg_median(x):
    x = pd.to_numeric(x, errors="coerce")
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan

def agg_iqr(x):
    x = pd.to_numeric(x, errors="coerce")
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    q25, q75 = np.percentile(x, [25, 75])
    return float(q75 - q25)

def compute_aquifer_metrics(stn):
    stn = stn.dropna(subset=["AQUIFER_ID"]).copy()
    stn["AQUIFER_ID"] = pd.to_numeric(stn["AQUIFER_ID"], errors="coerce")
    stn = stn.dropna(subset=["AQUIFER_ID"]).copy()
    stn["AQUIFER_ID"] = stn["AQUIFER_ID"].astype(int)
    rows = []
    for aqid, g in stn.groupby("AQUIFER_ID", sort=True):
        lon = float(pd.to_numeric(g["Lon"], errors="coerce").median())
        lat = float(pd.to_numeric(g["Lat"], errors="coerce").median())
        n_stations = int(len(g))
        n_main = int((pd.to_numeric(g.get("eligible_main", 0), errors="coerce").fillna(0) == 1).sum())
        n_robust = int((pd.to_numeric(g.get("eligible_robust", 0), errors="coerce").fillna(0) == 1).sum())
        rows.append({
            "AQUIFER_ID": int(aqid),
            "Lon": lon,
            "Lat": lat,
            "Region": region_from_lonlat(lon, lat),
            "SourceRegime": source_regime_for_aquifer(g.get("SourceRegime", pd.Series(dtype=object))),
            "n_stations": n_stations,
            "n_stations_main": n_main,
            "n_stations_robust": n_robust,
            "median_n_anom": round(agg_median(g["n_anom"]), 6),
            "median_max_neg_run": round(agg_median(g["max_neg_run"]), 6),
            "iqr_max_neg_run": round(agg_iqr(g["max_neg_run"]), 6),
            "median_mean_neg_run": round(agg_median(g["mean_neg_run"]), 6),
            "iqr_mean_neg_run": round(agg_iqr(g["mean_neg_run"]), 6),
            "median_frac_neg": round(agg_median(g["frac_neg"]), 6),
            "iqr_frac_neg": round(agg_iqr(g["frac_neg"]), 6),
            "median_sign_change_freq": round(agg_median(g["sign_change_freq"]), 6),
            "iqr_sign_change_freq": round(agg_iqr(g["sign_change_freq"]), 6),
            "median_neg_asym_ratio": round(agg_median(g["neg_asym_ratio"]), 6),
            "iqr_neg_asym_ratio": round(agg_iqr(g["neg_asym_ratio"]), 6),
            "eligible_main": int(n_stations >= MIN_STATIONS_MAIN),
            "eligible_robust": int(n_stations >= MIN_STATIONS_ROBUST),
        })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["eligible_main", "n_stations", "median_max_neg_run", "median_frac_neg"], ascending=[False, False, False, False]).reset_index(drop=True)
    return out

def write_summary(aq, input_path, out_path):
    lines = [
        "Paper 3 – aquifer regime metrics summary",
        "",
        f"Input station metrics file: {input_path}",
        f"Total aquifers: {len(aq):,}",
        f"Eligible aquifers (n_stations >= {MIN_STATIONS_MAIN}): {int(aq['eligible_main'].sum()):,}",
        f"Eligible aquifers (n_stations >= {MIN_STATIONS_ROBUST}): {int(aq['eligible_robust'].sum()):,}",
        "",
        "Region counts:",
    ]
    for k, v in aq["Region"].value_counts(dropna=False).to_dict().items():
        lines.append(f"  {k}: {v:,}")
    lines.extend(["", "Source regime counts:"])
    for k, v in aq["SourceRegime"].value_counts(dropna=False).to_dict().items():
        lines.append(f"  {k}: {v:,}")
    lines.extend(["", "Median aquifer metrics among eligible_main aquifers:"])
    sub = aq[aq["eligible_main"] == 1].copy()
    if len(sub):
        for c in ["median_max_neg_run", "median_mean_neg_run", "median_frac_neg", "median_sign_change_freq", "median_neg_asym_ratio"]:
            lines.append(f"  {c}: {sub[c].median():.4f}")
    else:
        lines.append("  No aquifers satisfy the main threshold.")
    out_path.write_text("\n".join(lines), encoding="utf-8")

def main():
    metrics_path = find_station_metrics_file(BASE_DIR)
    print(f"Loading station regime metrics from: {metrics_path}")
    stn = load_station_metrics(metrics_path)
    stn = ensure_aquifer_ids(BASE_DIR, stn)
    if "AQUIFER_ID" not in stn.columns or stn["AQUIFER_ID"].notna().sum() == 0:
        raise RuntimeError(
            "Could not attach AQUIFER_ID. Provide one of the following:\n"
            "1) station_regime_metrics with AQUIFER_ID,\n"
            "2) station_decadal_stats_with_aquifer.csv,\n"
            "3) station_decadal_stats.csv containing AQUIFER_ID,\n"
            "4) jasechko_et_al_2024_aquifers.shp for spatial join."
        )
    aq = compute_aquifer_metrics(stn)
    csv_path = PAPER3_DIR / "aquifer_regime_metrics.csv"
    xlsx_path = PAPER3_DIR / "aquifer_regime_metrics.xlsx"
    tsv_path = PAPER3_DIR / "aquifer_regime_metrics.tsv"
    txt_path = PAPER3_DIR / "aquifer_regime_metrics_summary.txt"
    aq.to_csv(csv_path, index=False)
    aq.to_excel(xlsx_path, index=False)
    aq.to_csv(tsv_path, sep="\t", index=False)
    write_summary(aq, metrics_path, txt_path)
    print("Saved:")
    print(csv_path)
    print(xlsx_path)
    print(tsv_path)
    print(txt_path)

if __name__ == "__main__":
    main()
