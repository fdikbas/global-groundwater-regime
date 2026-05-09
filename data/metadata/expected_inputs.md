# Expected inputs for `global-groundwater-regime`

This document describes the upstream files expected by the Paper 3 workflow.

## General note
The Paper 3 repository is designed to work from an already prepared annual groundwater anomaly archive and related aquifer-summary products. These upstream inputs are not bundled here by default because they may be large and may already exist in the local project workspace.

The scripts in `src/` assume that these files are available locally and that they are consistent with the annual anomaly framework described in the manuscript.

## Required upstream inputs

### 1. Station anomaly archive
Primary expected file:
- `station_anomalies_all.csv`

Accepted alternative:
- `station_anomalies_all.zip`

### Purpose
This file is the main station-scale anomaly input used to derive anomaly-regime metrics.

### Expected minimum columns
- `StnID`
- `Lat`
- `Lon`
- anomaly year field
- annual anomaly field

## 2. Station-to-aquifer linkage
Preferred input:
- `station_decadal_stats_with_aquifer.csv`

Accepted alternatives:
- `station_decadal_stats.csv`
- aquifer shapefile for spatial join fallback

### Expected minimum columns
- `StnID`
- `AQUIFER_ID`

## 3. Aquifer trend summary
Preferred input:
- `aquifer_trend_summary_1990_2020.csv`

Accepted alternatives:
- `aquifer_trend_summary_1990_2020.xlsx`
- `aquifer_trend_summary.csv`
- `aquifer_trend_summary.xlsx`
- `aquifer_trend_summary_1960_1989.csv`
- `aquifer_trend_summary_1900_1959.csv`

### Expected minimum columns
- `AQUIFER_ID`
- `sen_slope`
- `mk_p`
- `trend_class`
- `trend_sign`

## 4. Optional aquifer polygon shapefile
Optional fallback input:
- `jasechko_et_al_2024_aquifers.shp`

## Expected script order
1. `01_station_regime_metrics.py`
2. `02_aquifer_regime_metrics.py`
3. `03_aquifer_trend_regime_comparison_revised.py`
4. `04_figure1_conceptual.py`
5. `05_figure2_metric_maps.py`
6. `06_figure3_trend_regime_summary_revised.py`
7. `07_figure4_regime_space_revised.py`

## Recommended local path logic
A typical local structure is:

```text
D:/PythonCodes/GlobalGWDrought/
├── out_anomalies/
├── out_paper3_metrics/
├── out_paper3_figure_designs/
└── in_shapefile/
```

If a different local structure is used, update the `BASE_DIR` and related paths in the scripts accordingly.
