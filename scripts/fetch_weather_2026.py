"""
Tarik data cuaca harian 2026 dari NASA POWER (MERRA-2) -- SUMBER YANG SAMA
dengan data latih 2021-2025 (data/daily_weather.csv).

Kenapa diganti (revisi 2 Des 2026):
Versi sebelumnya mengambil cuaca 2026 dari Open-Meteo (ERA5), padahal
daily_weather.csv 2021-2025 berasal dari NASA POWER. Definisi variabelnya beda:
  - vapour_pressure_deficit_max: POWER = rumus Tetens dari T2M_MAX & RH2M harian,
    Open-Meteo = maksimum VPD per jam  -> median Okt 2026 1,86 kPa vs 0,57 kPa
    di Okt 2023 (El Nino), padahal bukan berarti 2026 tiga kali lebih kering.
  - soil_moisture: POWER GWETTOP = indeks kebasahan 0-1, Open-Meteo = m3/m3.
  - temperature_2m_max & angin juga bergeser (+1,9 C dan +80%).
Model yang dilatih dengan skala POWER jadi menerima input yang skalanya lain.

Parameter, satuan, dan rumus di bawah disalin persis dari fetch_weather.py
milik pipeline 2021-2025 (cabang perbaikan-evaluasi / datamentah).

Rentang: 1 Agu - 30 Nov 2026 (padding 31 hari untuk fitur lag 30 hari karena
VIIRS 2026 sekarang mulai 31 Agu). Tanggal di ujung yang belum tersedia di
POWER (nilai -999) otomatis dibuang.

Jalankan dari root repo:  python -u scripts/fetch_weather_2026.py
Lalu:                     python -u scripts/build_dataset_2026.py
Output: data/daily_weather_2026.csv (skema kolom identik dengan daily_weather.csv)
"""

import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

GRID_CSV = Path("data/grid_cells.csv")
OUT_CSV = Path("data/daily_weather_2026.csv")

START_DATE = "20260801"
END_DATE = "20261130"
MAX_WORKERS = 4
PARAMETERS = "T2M,T2M_MAX,RH2M,PRECTOTCORR,WS10M,WS10M_MAX,GWETTOP"
URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

COLS = [
    "cell_id",
    "date",
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "soil_moisture_0_to_7cm_mean",
    "vapour_pressure_deficit_max",
]


def fetch_cell(cell_id: int, lat: float, lon: float) -> pd.DataFrame:
    params = {
        "parameters": PARAMETERS,
        "community": "AG",
        "longitude": f"{lon:.2f}",
        "latitude": f"{lat:.2f}",
        "start": START_DATE,
        "end": END_DATE,
        "format": "CSV",
    }
    last_err = None
    for attempt in range(5):
        try:
            r = requests.get(URL, params=params, timeout=60)
            if r.status_code == 200:
                lines = r.text.splitlines()
                header_idx = next(i for i, ln in enumerate(lines) if ln.startswith("YEAR,DOY,"))
                df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])))
                df = df.replace(-999, np.nan)
                df["date"] = pd.to_datetime(
                    df["YEAR"].astype(str) + df["DOY"].astype(str).str.zfill(3), format="%Y%j"
                ).dt.strftime("%Y-%m-%d")
                df["cell_id"] = cell_id
                df["temperature_2m_mean"] = df["T2M"]
                df["temperature_2m_max"] = df["T2M_MAX"]
                df["relative_humidity_2m_mean"] = df["RH2M"]
                df["precipitation_sum"] = df["PRECTOTCORR"]
                df["wind_speed_10m_mean"] = df["WS10M"] * 3.6      # m/s -> km/jam (sama dengan 2021-2025)
                df["wind_speed_10m_max"] = df["WS10M_MAX"] * 3.6
                df["soil_moisture_0_to_7cm_mean"] = df["GWETTOP"]  # indeks kebasahan 0-1
                # VPD (kPa) dengan rumus Tetens memakai T2M_MAX & RH2M (sama dengan 2021-2025)
                es = 0.6108 * np.exp((17.27 * df["T2M_MAX"]) / (df["T2M_MAX"] + 237.3))
                df["vapour_pressure_deficit_max"] = es * (1.0 - df["RH2M"] / 100.0)
                return df[COLS]
            last_err = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001 - coba ulang untuk semua error jaringan
            last_err = str(e)
        time.sleep(2**attempt)
    raise RuntimeError(f"Sel {cell_id} gagal setelah 5 percobaan: {last_err}")


def main() -> None:
    grid = pd.read_csv(GRID_CSV)
    chunks: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(fetch_cell, int(r.cell_id), float(r.lat_g), float(r.lon_g)): int(r.cell_id)
            for r in grid.itertuples(index=False)
        }
        for i, fut in enumerate(as_completed(futures), 1):
            chunks.append(fut.result())
            if i % 20 == 0 or i == len(futures):
                print(f"{i}/{len(futures)} sel selesai", flush=True)

    out = pd.concat(chunks, ignore_index=True).sort_values(["cell_id", "date"]).reset_index(drop=True)

    # Buang tanggal di ujung yang belum tersedia di POWER (masih -999 / NaN)
    lengkap = out.groupby("date")[COLS[2:]].apply(lambda d: d.notna().all().all())
    if not lengkap.all():
        tgl_akhir = lengkap[lengkap].index.max()
        print(f"Data POWER belum lengkap setelah {tgl_akhir} -> tanggal sesudahnya dibuang")
        out = out[out["date"] <= tgl_akhir]
    n_nan = int(out[COLS[2:]].isna().sum().sum())
    if n_nan:
        print(f"Peringatan: masih ada {n_nan} nilai kosong di tengah periode")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(
        f"Selesai -> {OUT_CSV} ({len(out):,} baris, {out['cell_id'].nunique()} sel, "
        f"{out['date'].min()} s/d {out['date'].max()})"
    )


if __name__ == "__main__":
    main()
