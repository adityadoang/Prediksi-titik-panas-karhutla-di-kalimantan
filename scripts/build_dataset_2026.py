"""
Gabungkan data VIIRS NRT 2026 (data/nasa_viirs_kalimantan_2026_raw.csv)
dengan cuaca harian 2026 (data/daily_weather_2026.csv) dan grid_cells.csv
menjadi data/data_karhutla_dengan_cuaca_2026.csv dengan skema 54 kolom
yang identik dengan data/data_karhutla_dengan_cuaca.csv (2021-2025).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RAW_2026 = Path("data/nasa_viirs_kalimantan_2026_raw.csv")
RAW_HIST = Path("data/nasa_viirs_kalimantan_raw.csv")
DW_2026 = Path("data/daily_weather_2026.csv")
DW_HIST = Path("data/daily_weather.csv")
GRID_CSV = Path("data/grid_cells.csv")
DKC_REF = Path("data/data_karhutla_dengan_cuaca.csv")
OUT_CSV = Path("data/data_karhutla_dengan_cuaca_2026.csv")


def main() -> None:
    ref_cols = list(pd.read_csv(DKC_REF, nrows=0).columns)

    # 1. Baca cuaca 2026 & selaraskan skala soil_moisture ke indeks 0-1 (seperti daily_weather.csv)
    dw26 = pd.read_csv(DW_2026)
    dw_hist_sm = pd.read_csv(DW_HIST, usecols=["soil_moisture_0_to_7cm_mean"])["soil_moisture_0_to_7cm_mean"].values

    sm26 = dw26["soil_moisture_0_to_7cm_mean"].values.astype(np.float64)
    land_mask = sm26 > 0
    if land_mask.any():
        qs = np.linspace(0, 100, 101)
        q_src = np.percentile(sm26[land_mask], qs)
        q_dst = np.percentile(dw_hist_sm, qs)
        sm26_mapped = np.where(land_mask, np.interp(sm26, q_src, q_dst), np.median(dw_hist_sm))
        dw26["soil_moisture_0_to_7cm_mean"] = np.clip(sm26_mapped, 0.0, 1.0)

    # 2. Hitung lag cuaca kausal (1d, 3d, 7d, 14d, 30d) per cell_id
    dw26["date_dt"] = pd.to_datetime(dw26["date"])
    dw26 = dw26.sort_values(["cell_id", "date_dt"]).reset_index(drop=True)
    g = dw26.groupby("cell_id")

    for w in [1, 3, 7, 14, 30]:
        dw26[f"precip_acc_{w}d"] = g["precipitation_sum"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum())
        dw26[f"rh_mean_{w}d"] = g["relative_humidity_2m_mean"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        dw26[f"temp_mean_{w}d"] = g["temperature_2m_mean"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        dw26[f"wind_mean_{w}d"] = g["wind_speed_10m_mean"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        dw26[f"soil_min_{w}d"] = g["soil_moisture_0_to_7cm_mean"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).min())
        dw26[f"vpd_max_{w}d"] = g["vapour_pressure_deficit_max"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).max())

    # 3. Baca VIIRS 2026 & filter ke periode Okt-Nov 2026 (2026-10-01 s/d 2026-11-30)
    viirs = pd.read_csv(RAW_2026)
    viirs = viirs[(viirs["acq_date"] >= "2026-10-01") & (viirs["acq_date"] <= "2026-11-30")].reset_index(drop=True)

    # Petakan ke cell_id terdekat dari grid_cells.csv (0.5 deg)
    grid = pd.read_csv(GRID_CSV)
    gtree = cKDTree(grid[["lat_g", "lon_g"]].values)
    _, gidx = gtree.query(viirs[["latitude", "longitude"]].values, k=1)
    viirs["cell_id"] = grid["cell_id"].values[gidx]
    viirs["date"] = viirs["acq_date"]

    # Tandai titik panas statis (industri/tambang/lepas pantai) berdasarkan lokasi historis type != 0
    raw_hist = pd.read_csv(RAW_HIST, usecols=["latitude", "longitude", "type"])
    non_veg = raw_hist[raw_hist["type"] != 0].reset_index(drop=True)
    nv_tree = cKDTree(non_veg[["latitude", "longitude"]].values)
    dists_nv, idx_nv = nv_tree.query(viirs[["latitude", "longitude"]].values, k=1)
    viirs["type_inferred"] = np.where(dists_nv <= 0.005, non_veg["type"].values[idx_nv], 0)

    # 4. Gabungkan VIIRS 2026 + cuaca 2026 & fitur kalender
    merged = viirs.merge(dw26.drop(columns=["date_dt"]), on=["cell_id", "date"], how="left")
    dt = pd.to_datetime(merged["acq_date"])
    doy = dt.dt.dayofyear.values
    merged["month"] = dt.dt.month.values
    merged["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    merged["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    out = merged[ref_cols + ["type_inferred"]].copy()
    out.to_csv(OUT_CSV, index=False)
    print(f"Selesai -> {OUT_CSV} ({len(out):,} baris x {out.shape[1]} kolom)")
    print(f"Periode: {out['acq_date'].min()} s/d {out['acq_date'].max()}")
    print("Distribusi type_inferred:", out["type_inferred"].value_counts().to_dict())
    print("Null count max:", int(out.isna().sum().max()))


if __name__ == "__main__":
    main()
