"""
Tarik data hotspot VIIRS S-NPP (Near Real-Time) untuk Kalimantan
periode 31 Agu - 1 Nov 2026 (Oktober 2026 + 31 hari padding) menggunakan
NASA FIRMS Area API.

PENTING - satelit Suomi-NPP sudah berhenti:
NOAA/NASA menghentikan pengiriman semua data Suomi-NPP pada 2 November 2026
pukul 13:00 UTC. Itu sebabnya data 2026 berhenti di 2 Nov (hari itu hanya
24 titik). Mengambil ulang sampai 30 Nov dari VIIRS_SNPP_NRT TIDAK akan
menambah data. Pengganti resminya adalah VIIRS di NOAA-20 dan NOAA-21
(sensor identik, resolusi 375 m sama): ganti SOURCE ke "VIIRS_NOAA20_NRT"
atau "VIIRS_NOAA21_NRT" untuk data setelah 1 Nov 2026. Model dilatih dengan
data S-NPP 2021-2025, jadi untuk konsistensi uji 2026 tetap memakai S-NPP
sampai 1 Nov; data NOAA-20 sebaiknya dipakai sebagai uji lintas-satelit
terpisah (atau latih ulang dengan VIIRS_NOAA20_SP 2021-2025).

Revisi 2 Des 2026: padding dinaikkan dari 7 ke 31 hari karena early warning
memakai fitur histori api sampai 30 hari (fire_roll_30d, fire_days_30d) dan
model FRP memakai past_14d_cnt.

Jalankan dengan environment variable FIRMS_MAP_KEY:
    $env:FIRMS_MAP_KEY="<MAP_KEY>"; python -u scripts/fetch_viirs_2026.py

Output: data/nasa_viirs_kalimantan_2026_raw.csv
"""

import io
import os
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

OUT_CSV = Path("data/nasa_viirs_kalimantan_2026_raw.csv")
SOURCE = "VIIRS_SNPP_NRT"
BBOX = "108.7,-4.25,119.5,4.45"  # Kalimantan (selaras dengan raw 2021-2025)

START_DATE = date(2026, 8, 31)
END_DATE = date(2026, 11, 1)  # hari penuh terakhir S-NPP (berhenti 2 Nov 2026 13:00 UTC)
STEP_DAYS = 5  # Batas maksimum per request API FIRMS (1..5 hari)


def main() -> None:
    map_key = os.environ.get("FIRMS_MAP_KEY", "").strip()
    if not map_key:
        raise RuntimeError("Environment variable FIRMS_MAP_KEY belum diset.")

    chunks: list[pd.DataFrame] = []
    cur = START_DATE

    while cur <= END_DATE:
        days = min(STEP_DAYS, (END_DATE - cur).days + 1)
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/{SOURCE}/{BBOX}/{days}/{cur.isoformat()}"
        print(f"Fetching {cur.isoformat()} ({days} hari)...", flush=True)

        for attempt in range(5):
            try:
                r = requests.get(url, headers={"Connection": "close"}, timeout=30)
                if r.status_code == 200 and r.text.startswith("latitude,"):
                    df_c = pd.read_csv(io.StringIO(r.text))
                    chunks.append(df_c)
                    print(f"  -> {len(df_c):,} baris", flush=True)
                    break
                err = f"status={r.status_code} ({r.text[:80].strip()})"
            except requests.RequestException as e:
                err = str(e)
            wait = 2 ** attempt
            print(f"  retry {wait}s ({err})", flush=True)
            time.sleep(wait)
        else:
            raise RuntimeError(f"Gagal mengambil data mulai {cur.isoformat()}")

        cur += timedelta(days=days)
        time.sleep(0.5)

    out = pd.concat(chunks, ignore_index=True).drop_duplicates().reset_index(drop=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"Selesai -> {OUT_CSV} ({len(out):,} baris, {out['acq_date'].min()} s/d {out['acq_date'].max()})", flush=True)


if __name__ == "__main__":
    main()
