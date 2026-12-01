"""
Tarik data cuaca harian ERA5 via Open-Meteo Archive API untuk periode
1 Sep - 30 Nov 2026 (Okt-Nov 2026 + 30 hari padding untuk fitur lag)
menggunakan grid 0.5 derajat yang sama dengan data/grid_cells.csv.

Output: data/daily_weather_2026.csv (skema kolom identik dengan daily_weather.csv)
"""

import io
import time
from pathlib import Path

import pandas as pd
import requests

GRID_CSV = Path("data/grid_cells.csv")
OUT_CSV = Path("data/daily_weather_2026.csv")

START_DATE = "2026-09-01"
END_DATE = "2026-11-30"
BATCH_SIZE = 50

DAILY_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "soil_moisture_0_to_7cm_mean",
    "vapour_pressure_deficit_max",
]

URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_batch(lats: list[str], lons: list[str], session: requests.Session) -> str:
    """Ambil data cuaca harian batch koordinat dari Open-Meteo Archive API."""
    params = {
        "latitude": ",".join(lats),
        "longitude": ",".join(lons),
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_VARS),
        "format": "csv",
    }
    last_err = None
    for attempt in range(6):
        try:
            r = session.get(URL, params=params, timeout=60)
            if r.status_code == 200:
                return r.text
            last_err = f"HTTP {r.status_code}: {r.text[:120]}"
        except requests.RequestException as e:
            last_err = str(e)
        wait = 60 if "429" in str(last_err) else 2**attempt
        print(f"  retry dalam {wait}s ({last_err})")
        time.sleep(wait)
    raise RuntimeError(f"Gagal setelah 6 percobaan: {last_err}")


def parse_open_meteo_csv(csv_text: str, cell_ids: list[int]) -> pd.DataFrame:
    """Parse output CSV Open-Meteo (lewati header metadata) dan petakan cell_id."""
    lines = csv_text.splitlines()
    header_idx = next(i for i, ln in enumerate(lines) if ln.startswith("location_id,time,") or ln.startswith("time,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])))

    # Hapus satuan di nama kolom, mis. "temperature_2m_mean (°C)" -> "temperature_2m_mean"
    df.columns = [c.split(" (")[0].strip() for c in df.columns]
    if "location_id" in df.columns:
        df["cell_id"] = df["location_id"].astype(int).map(lambda i: cell_ids[i])
    else:
        df["cell_id"] = cell_ids[0]

    df = df.rename(columns={"time": "date"})
    cols = ["cell_id", "date"] + DAILY_VARS
    return df[cols]


def main() -> None:
    grid = pd.read_csv(GRID_CSV)
    session = requests.Session()
    chunks: list[pd.DataFrame] = []
    n_batches = (len(grid) + BATCH_SIZE - 1) // BATCH_SIZE

    for b in range(n_batches):
        sub = grid.iloc[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]
        lats = sub["lat_g"].map(lambda v: f"{v:.2f}").tolist()
        lons = sub["lon_g"].map(lambda v: f"{v:.2f}").tolist()
        cids = sub["cell_id"].astype(int).tolist()

        print(f"Batch {b + 1}/{n_batches} ({len(sub)} sel)...")
        txt = fetch_batch(lats, lons, session)
        chunks.append(parse_open_meteo_csv(txt, cids))
        time.sleep(0.5)

    out = pd.concat(chunks, ignore_index=True).sort_values(["cell_id", "date"]).reset_index(drop=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"Selesai -> {OUT_CSV} ({len(out):,} baris, {out['cell_id'].nunique()} sel, {out['date'].min()} s/d {out['date'].max()})")


if __name__ == "__main__":
    main()
