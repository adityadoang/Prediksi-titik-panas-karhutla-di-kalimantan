"""
Scraping data tambahan untuk proyek prediksi karhutla Kalimantan (2 Des 2026).

Jalankan dari ROOT repo (folder yang berisi projek_jst_karhutla.ipynb):

    pip install requests pandas numpy scipy geopandas pyogrio shapely rasterio
    $env:FIRMS_MAP_KEY="<MAP_KEY>"          # PowerShell. Jangan tulis MAP_KEY di file / commit ke GitHub!
    python -u scripts/scrape_data_tambahan.py                      # semua langkah
    python -u scripts/scrape_data_tambahan.py --langkah gambut lahan fitur   # sebagian langkah

Bisa dihentikan dan dijalankan ulang: hasil per-potongan disimpan di data/cache/
sehingga yang sudah selesai tidak diunduh lagi.

Langkah (urutan default):
  snpp2026   VIIRS Suomi-NPP 31 Agt - 1 Nov 2026 (padding 30 hari), digabung dengan file lama
               -> data/nasa_viirs_kalimantan_2026_raw.csv
  cuaca2026  Cuaca harian 2026 dari NASA POWER (sumber = data latih)   -> scripts/fetch_weather_2026.py
  bangun2026 Gabungkan titik api 2026 + cuaca                          -> scripts/build_dataset_2026.py
  noaa20     VIIRS NOAA-20 (sensor identik dengan S-NPP, yang berhenti 2 Nov 2026):
               2021-2025 (Standard Processing) -> data/nasa_viirs_kalimantan_noaa20_raw.csv
               31 Agt - 30 Nov 2026 (NRT)      -> data/nasa_viirs_kalimantan_noaa20_2026_raw.csv
  bangun_noaa20  Gabungkan NOAA-20 + cuaca NASA POWER (skema sama dengan data latih)
               -> data/data_karhutla_noaa20_dengan_cuaca.csv, data/data_karhutla_noaa20_dengan_cuaca_2026.csv
  gambut     PEATMAP (Xu dkk. 2018, CC BY 4.0, ~27 MB)                  -> data/gambut_kalimantan.gpkg
  lahan      ESA WorldCover 10 m 2021 v200 (CC BY 4.0): hanya tile 3x3 derajat yang berisi titik api
               (cache di data/cache/worldcover, bisa beberapa GB)
  fitur      Fitur lokasi per titik api: gambut (0/1), jarak ke gambut (km), kelas tutupan lahan di titik,
             dan proporsi tiap kelas dalam jendela ~310 m (selebar piksel VIIRS 375 m)
               -> data/fitur_lahan_titik.csv  (kunci: lat_r, lon_r = latitude/longitude dibulatkan 5 desimal)

Sumber & lisensi:
  - NASA FIRMS (VIIRS_NOAA20_SP / VIIRS_NOAA20_NRT), butuh FIRMS_MAP_KEY.
  - PEATMAP: Xu, J., Morris, P.J., Liu, J., Holden, J. (2017). University of Leeds. https://doi.org/10.5518/252
  - ESA WorldCover 10 m 2021 v200: https://doi.org/10.5281/zenodo.7254221
    "(c) ESA WorldCover project / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium"
"""

from __future__ import annotations

import argparse
import io
import math
import os
import re
import runpy
import sys
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA = Path("data")
CACHE = DATA / "cache"
BBOX = "108.7,-4.25,119.5,4.45"  # Kalimantan (sama dengan data 2021-2025)
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = -4.25, 4.45, 108.7, 119.5
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/{bbox}/{days}/{start}"
PEATMAP_URL = "https://archive.researchdata.leeds.ac.uk/251/5/Asia.zip"
WC_BUCKET = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
WC_PREFIX = "v200/2021/map/"
WC_KELAS = {10: "pohon", 20: "semak", 30: "rumput", 40: "pertanian", 50: "terbangun",
            60: "lahan_terbuka", 80: "air", 90: "lahan_basah", 95: "mangrove"}
WC_SETENGAH_JENDELA = 15  # 31 x 31 piksel 10 m = ~310 m
SESI = requests.Session()
SESI.headers.update({"User-Agent": "karhutla-kalimantan-jst/1.0"})


def log(msg: str) -> None:
    print(msg, flush=True)


def jalankan_script(nama: str) -> None:
    path = Path("scripts") / nama
    log(f"\n=== Menjalankan {path} ===")
    runpy.run_path(str(path), run_name="__main__")


# ----------------------------------------------------------------------------- FIRMS NOAA-20
def _ambil_firms(key: str, src: str, mulai: date, hari: int) -> pd.DataFrame | None:
    """Satu request FIRMS area API. None = gagal permanen untuk sumber ini."""
    url = FIRMS_URL.format(key=key, src=src, bbox=BBOX, days=hari, start=mulai.isoformat())
    for percobaan in range(6):
        try:
            r = SESI.get(url, timeout=60)
            teks = r.text
            if r.status_code == 200 and teks.startswith("latitude,"):
                return pd.read_csv(io.StringIO(teks))
            if "Invalid MAP_KEY" in teks or "Invalid API call" in teks:
                raise RuntimeError(f"FIRMS menolak MAP_KEY / permintaan: {teks[:120].strip()}")
            if "transaction limit" in teks.lower():
                log("  batas transaksi FIRMS tercapai -> tunggu 10 menit")
                time.sleep(600)
                continue
            if "Invalid" in teks and src in teks:
                return None  # sumber tidak tersedia untuk tanggal ini
            err = f"status={r.status_code} ({teks[:100].strip()})"
        except requests.RequestException as e:
            err = str(e)
        jeda = min(60, 2 ** percobaan)
        log(f"  coba lagi dalam {jeda}s ({err})")
        time.sleep(jeda)
    raise RuntimeError(f"Gagal mengambil {src} mulai {mulai}")


def unduh_firms(key: str, sumber: list[str], mulai: date, akhir: date, out_csv: Path, langkah_hari: int = 5) -> None:
    """Unduh FIRMS per 5 hari dengan cache. Kalau sumber pertama kosong, coba sumber berikutnya (SP <-> NRT)."""
    cache = CACHE / "firms"
    cache.mkdir(parents=True, exist_ok=True)
    potongan, cur = [], mulai
    n_total = math.ceil(((akhir - mulai).days + 1) / langkah_hari)
    i = 0
    while cur <= akhir:
        i += 1
        hari = min(langkah_hari, (akhir - cur).days + 1)
        f_cache = cache / f"{'_'.join(sumber)}_{cur.isoformat()}_{hari}.csv"
        if f_cache.exists():
            df = pd.read_csv(f_cache)
        else:
            df = None
            for src in sumber:
                df = _ambil_firms(key, src, cur, hari)
                if df is not None and len(df):
                    df["sumber_firms"] = src
                    break
            if df is None:
                df = pd.DataFrame()
            df.to_csv(f_cache, index=False)
            time.sleep(0.4)
        potongan.append(df)
        if i % 20 == 0 or i == n_total:
            log(f"  {i}/{n_total} potongan ({cur.isoformat()}) | baris terakhir: {len(df):,}")
        cur += timedelta(days=hari)
    potongan = [p for p in potongan if len(p)]
    out = pd.concat(potongan, ignore_index=True).drop_duplicates().reset_index(drop=True)
    out = out.sort_values(["acq_date", "acq_time"]).reset_index(drop=True)
    out.to_csv(out_csv, index=False)
    log(f"Selesai -> {out_csv} ({len(out):,} baris, {out['acq_date'].min()} s/d {out['acq_date'].max()})")


def langkah_snpp2026() -> None:
    """S-NPP 31 Agt - 1 Nov 2026 (padding 30 hari). Digabung dengan file lama supaya tidak ada titik yang hilang."""
    key = os.environ.get("FIRMS_MAP_KEY", "").strip()
    if not key:
        raise RuntimeError("Set dulu environment variable FIRMS_MAP_KEY (lihat petunjuk di atas file ini).")
    log("\n=== Suomi-NPP 31 Agt - 1 Nov 2026 (berhenti 2 Nov 2026 13:00 UTC) ===")
    target = DATA / "nasa_viirs_kalimantan_2026_raw.csv"
    baru = DATA / "cache" / "snpp_2026_baru.csv"
    baru.parent.mkdir(parents=True, exist_ok=True)
    unduh_firms(key, ["VIIRS_SNPP_NRT", "VIIRS_SNPP_SP"], date(2026, 8, 31), date(2026, 11, 1), baru)
    df = pd.read_csv(baru)
    if target.exists():
        lama = pd.read_csv(target)
        df = pd.concat([lama, df], ignore_index=True)
    df = df.drop_duplicates(["latitude", "longitude", "acq_date", "acq_time"]).sort_values(["acq_date", "acq_time"])
    df.to_csv(target, index=False)
    log(f"Selesai -> {target} ({len(df):,} baris, {df['acq_date'].min()} s/d {df['acq_date'].max()})")


def langkah_noaa20() -> None:
    key = os.environ.get("FIRMS_MAP_KEY", "").strip()
    if not key:
        raise RuntimeError("Set dulu environment variable FIRMS_MAP_KEY (lihat petunjuk di atas file ini).")
    log("\n=== NOAA-20 2021-2025 (Standard Processing) ===")
    unduh_firms(key, ["VIIRS_NOAA20_SP", "VIIRS_NOAA20_NRT"], date(2021, 1, 1), date(2025, 12, 31),
                DATA / "nasa_viirs_kalimantan_noaa20_raw.csv")
    log("\n=== NOAA-20 31 Agt - 30 Nov 2026 (NRT) ===")
    unduh_firms(key, ["VIIRS_NOAA20_NRT", "VIIRS_NOAA20_SP"], date(2026, 8, 31), date(2026, 11, 30),
                DATA / "nasa_viirs_kalimantan_noaa20_2026_raw.csv")


# ----------------------------------------------------------------------------- gabung NOAA-20 + cuaca
def _lag_cuaca(dw: pd.DataFrame) -> pd.DataFrame:
    """Lag cuaca kausal 1/3/7/14/30 hari per sel (sama dengan pipeline data latih & build_dataset_2026.py)."""
    dw = dw.copy()
    dw["date_dt"] = pd.to_datetime(dw["date"])
    dw = dw.sort_values(["cell_id", "date_dt"]).reset_index(drop=True)
    g = dw.groupby("cell_id")
    for w in [1, 3, 7, 14, 30]:
        dw[f"precip_acc_{w}d"] = g["precipitation_sum"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum())
        dw[f"rh_mean_{w}d"] = g["relative_humidity_2m_mean"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        dw[f"temp_mean_{w}d"] = g["temperature_2m_mean"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        dw[f"wind_mean_{w}d"] = g["wind_speed_10m_mean"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        dw[f"soil_min_{w}d"] = g["soil_moisture_0_to_7cm_mean"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).min())
        dw[f"vpd_max_{w}d"] = g["vapour_pressure_deficit_max"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).max())
    return dw.drop(columns=["date_dt"])


def _gabung_cuaca(raw_csv: Path, dw_csv: Path, out_csv: Path) -> None:
    from scipy.spatial import cKDTree

    ref_cols = list(pd.read_csv(DATA / "data_karhutla_dengan_cuaca.csv", nrows=0).columns)
    dw = _lag_cuaca(pd.read_csv(dw_csv))
    v = pd.read_csv(raw_csv)
    v = v[(v["acq_date"] >= dw["date"].min()) & (v["acq_date"] <= dw["date"].max())].reset_index(drop=True)
    grid = pd.read_csv(DATA / "grid_cells.csv")
    _, gidx = cKDTree(grid[["lat_g", "lon_g"]].values).query(v[["latitude", "longitude"]].values, k=1)
    v["cell_id"] = grid["cell_id"].values[gidx]
    v["date"] = v["acq_date"]
    extra = []
    if "type" in v.columns and v["type"].notna().any():
        extra.append("type")
    else:  # NRT tidak punya kolom type: tandai titik statis dari lokasi historis non-vegetasi (S-NPP 2021-2025)
        hist = pd.read_csv(DATA / "nasa_viirs_kalimantan_raw.csv", usecols=["latitude", "longitude", "type"])
        nv = hist[hist["type"] != 0].reset_index(drop=True)
        d, j = cKDTree(nv[["latitude", "longitude"]].values).query(v[["latitude", "longitude"]].values, k=1)
        v["type_inferred"] = np.where(d <= 0.005, nv["type"].values[j], 0)
        extra.append("type_inferred")
    m = v.merge(dw, on=["cell_id", "date"], how="left")
    dt = pd.to_datetime(m["acq_date"])
    doy = dt.dt.dayofyear.values
    m["month"] = dt.dt.month.values
    m["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    m["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out = m[ref_cols + extra + (["satellite"] if "satellite" in m.columns else [])]
    out.to_csv(out_csv, index=False)
    log(f"Selesai -> {out_csv} ({len(out):,} baris, sel tanpa cuaca: {int(out['temperature_2m_mean'].isna().sum()):,})")


def langkah_bangun_noaa20() -> None:
    log("\n=== Gabung NOAA-20 + cuaca NASA POWER ===")
    _gabung_cuaca(DATA / "nasa_viirs_kalimantan_noaa20_raw.csv", DATA / "daily_weather.csv",
                  DATA / "data_karhutla_noaa20_dengan_cuaca.csv")
    dw26 = pd.read_csv(DATA / "daily_weather_2026.csv", nrows=50000)
    if dw26["soil_moisture_0_to_7cm_mean"].max() <= 0.75:
        log("PERINGATAN: daily_weather_2026.csv masih Open-Meteo (bukan NASA POWER). Jalankan langkah cuaca2026 dulu.")
    _gabung_cuaca(DATA / "nasa_viirs_kalimantan_noaa20_2026_raw.csv", DATA / "daily_weather_2026.csv",
                  DATA / "data_karhutla_noaa20_dengan_cuaca_2026.csv")


# ----------------------------------------------------------------------------- unduh berkas besar
def unduh(url: str, tujuan: Path) -> Path:
    if tujuan.exists() and tujuan.stat().st_size > 0:
        return tujuan
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    tmp = tujuan.with_suffix(tujuan.suffix + ".part")
    for percobaan in range(5):
        try:
            with SESI.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0))
                n, t0 = 0, time.time()
                with open(tmp, "wb") as f:
                    for blok in r.iter_content(chunk_size=1 << 20):
                        f.write(blok)
                        n += len(blok)
                        if time.time() - t0 > 15:
                            log(f"  {tujuan.name}: {n / 1e6:,.0f} / {total / 1e6:,.0f} MB")
                            t0 = time.time()
            tmp.replace(tujuan)
            return tujuan
        except requests.RequestException as e:
            log(f"  unduh gagal ({e}), coba lagi")
            time.sleep(2 ** percobaan)
    raise RuntimeError(f"Gagal mengunduh {url}")


# ----------------------------------------------------------------------------- gambut (PEATMAP)
def langkah_gambut() -> None:
    import geopandas as gpd

    log("\n=== PEATMAP (gambut) ===")
    zip_path = unduh(PEATMAP_URL, CACHE / "peatmap" / "Asia.zip")
    folder = CACHE / "peatmap" / "Asia"
    if not folder.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(folder)
    shps = sorted(folder.rglob("*.shp"))
    if not shps:
        raise RuntimeError(f"Tidak ada .shp di {zip_path}")
    bagian = []
    from pyproj import CRS, Transformer
    from shapely.geometry import box

    for shp in shps:
        crs = gpd.read_file(shp, rows=1).crs or CRS.from_epsg(4326)
        if CRS(crs).is_geographic:
            bbox = (LON_MIN, LAT_MIN, LON_MAX, LAT_MAX)
        else:  # bbox harus dalam CRS file
            tr = Transformer.from_crs(4326, crs, always_xy=True)
            xs, ys = tr.transform([LON_MIN, LON_MAX, LON_MIN, LON_MAX], [LAT_MIN, LAT_MIN, LAT_MAX, LAT_MAX])
            bbox = (min(xs), min(ys), max(xs), max(ys))
        g = gpd.read_file(shp, bbox=bbox)
        if g.crs is None:
            g = g.set_crs(4326)
        g = g.to_crs(4326)
        # PEATMAP Asia Tenggara = satu multipoligon raksasa: pecah jadi poligon-poligon kecil, ambil yang di
        # kotak Kalimantan saja, baru diperbaiki & dipotong (jauh lebih cepat daripada memproses satu bentuk raksasa)
        g = g.explode(index_parts=False, ignore_index=True)
        bb = g.geometry.bounds
        g = g[(bb.maxx >= LON_MIN) & (bb.minx <= LON_MAX) & (bb.maxy >= LAT_MIN) & (bb.miny <= LAT_MAX)].copy()
        g["geometry"] = g.geometry.make_valid()
        g = g.explode(index_parts=False, ignore_index=True)
        g = g[g.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        g = gpd.clip(g, box(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX))
        if len(g):
            bagian.append(g[["geometry"]].assign(sumber=shp.stem))
            log(f"  {shp.name}: {len(g):,} poligon di Kalimantan")
    if not bagian:
        raise RuntimeError("PEATMAP tidak berisi poligon di kotak Kalimantan - cek isi zip")
    gambut = pd.concat(bagian, ignore_index=True)
    gambut = gpd.GeoDataFrame(gambut, geometry="geometry", crs=4326)
    out = DATA / "gambut_kalimantan.gpkg"
    gambut.to_file(out, layer="gambut", driver="GPKG")
    luas = gambut.to_crs(6933).area.sum() / 1e6
    log(f"Selesai -> {out} ({len(gambut):,} poligon, luas ~{luas:,.0f} km2)")


# ----------------------------------------------------------------------------- titik unik
def titik_unik() -> pd.DataFrame:
    sumber = ["data_karhutla_dengan_cuaca.csv", "data_karhutla_dengan_cuaca_2026.csv",
              "data_karhutla_noaa20_dengan_cuaca.csv", "data_karhutla_noaa20_dengan_cuaca_2026.csv"]
    bagian = []
    for nama in sumber:
        p = DATA / nama
        if p.exists():
            d = pd.read_csv(p, usecols=["latitude", "longitude"])
            bagian.append(d)
            log(f"  {nama}: {len(d):,} titik")
    if not bagian:
        raise RuntimeError("Tidak ada file data_karhutla_*dengan_cuaca*.csv di folder data/")
    t = pd.concat(bagian, ignore_index=True)
    t["lat_r"] = t["latitude"].round(5)
    t["lon_r"] = t["longitude"].round(5)
    t = t.drop_duplicates(["lat_r", "lon_r"])[["lat_r", "lon_r"]].reset_index(drop=True)
    log(f"  lokasi unik: {len(t):,}")
    return t


# ----------------------------------------------------------------------------- tutupan lahan (WorldCover)
def _daftar_tile_worldcover() -> dict[str, str]:
    """Daftar key S3 publik WorldCover v200 (tanpa login). Return {kode_tile: url}."""
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": WC_PREFIX, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = SESI.get(WC_BUCKET + "/", params=params, timeout=60)
        r.raise_for_status()
        keys += re.findall(r"<Key>([^<]+_Map\.tif)</Key>", r.text)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
        if not m:
            break
        token = m.group(1)
    tiles = {}
    for k in keys:
        m = re.search(r"_([NS]\d{2}[EW]\d{3})_Map\.tif$", k)
        if m:
            tiles[m.group(1)] = f"{WC_BUCKET}/{k}"
    log(f"  WorldCover: {len(tiles):,} tile tersedia di bucket")
    return tiles


def _kode_tile(lat0: int, lon0: int) -> str:
    return f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}"


def _sampel_tile(tif: Path, lat: np.ndarray, lon: np.ndarray, hasil: dict[str, np.ndarray], sudah: np.ndarray) -> int:
    """Isi kelas di titik & proporsi kelas dalam jendela 31x31 piksel untuk titik di dalam tile."""
    import rasterio
    from rasterio.windows import Window

    n_isi = 0
    h = WC_SETENGAH_JENDELA
    with rasterio.open(tif) as src:
        b = src.bounds
        di_dalam = (~sudah) & (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top)
        idx = np.where(di_dalam)[0]
        if not len(idx):
            return 0
        rows, cols = rasterio.transform.rowcol(src.transform, lon[idx], lat[idx])
        rows, cols = np.asarray(rows), np.asarray(cols)
        blok = 2048
        kunci = (rows // blok) * 100000 + (cols // blok)
        for k in np.unique(kunci):
            sel = np.where(kunci == k)[0]
            r0 = max(0, (rows[sel].min() // blok) * blok - h)
            c0 = max(0, (cols[sel].min() // blok) * blok - h)
            r1 = min(src.height, (rows[sel].min() // blok + 1) * blok + h)
            c1 = min(src.width, (cols[sel].min() // blok + 1) * blok + h)
            arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
            rr, cc = rows[sel] - r0, cols[sel] - c0
            tgt = idx[sel]
            hasil["lc_kelas"][tgt] = arr[rr, cc]
            # integral image per kelas -> jumlah piksel dalam jendela (dipotong di tepi blok)
            ra, rb = np.clip(rr - h, 0, arr.shape[0]), np.clip(rr + h + 1, 0, arr.shape[0])
            ca, cb = np.clip(cc - h, 0, arr.shape[1]), np.clip(cc + h + 1, 0, arr.shape[1])
            luas = (rb - ra) * (cb - ca)
            for kode, nama in WC_KELAS.items():
                ii = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.int32)
                ii[1:, 1:] = np.cumsum(np.cumsum(arr == kode, axis=0, dtype=np.int32), axis=1)
                s = ii[rb, cb] - ii[ra, cb] - ii[rb, ca] + ii[ra, ca]
                hasil[f"lc_{nama}"][tgt] = s / np.maximum(luas, 1)
            n_isi += len(sel)
        sudah[idx] = True
    return n_isi


def langkah_lahan(titik: pd.DataFrame | None = None) -> pd.DataFrame:
    log("\n=== ESA WorldCover 2021 (tutupan lahan) ===")
    titik = titik_unik() if titik is None else titik
    lat, lon = titik["lat_r"].values, titik["lon_r"].values
    hasil = {"lc_kelas": np.zeros(len(titik), dtype=np.int16)}
    for nama in WC_KELAS.values():
        hasil[f"lc_{nama}"] = np.full(len(titik), np.nan, dtype=np.float32)
    sudah = np.zeros(len(titik), dtype=bool)
    tersedia = _daftar_tile_worldcover()
    # Nama tile = sudut barat-daya 3x3 derajat. Kalau ternyata berbeda, putaran kedua memakai sudut barat-laut.
    for putaran, pembulatan in enumerate([np.floor, np.ceil]):
        sisa = ~sudah
        if not sisa.any():
            break
        lat0 = (pembulatan(lat[sisa] / 3) * 3).astype(int)
        lon0 = (np.floor(lon[sisa] / 3) * 3).astype(int)
        kode = list(dict.fromkeys(_kode_tile(a, b) for a, b in zip(lat0, lon0)))
        log(f"  putaran {putaran + 1}: {len(kode)} tile kandidat untuk {sisa.sum():,} titik")
        for kd in kode:
            if kd not in tersedia:
                log(f"  tile {kd} tidak ada di bucket (laut?) - dilewati")
                continue
            tif = unduh(tersedia[kd], CACHE / "worldcover" / Path(tersedia[kd]).name)
            n = _sampel_tile(tif, lat, lon, hasil, sudah)
            log(f"  {kd}: {n:,} titik diisi")
    log(f"  cakupan WorldCover: {sudah.mean():.2%} titik")
    out = titik.copy()
    for k, v in hasil.items():
        out[k] = v
    return out


# ----------------------------------------------------------------------------- fitur lokasi
def langkah_fitur() -> None:
    import geopandas as gpd

    log("\n=== Fitur lokasi per titik api ===")
    titik = titik_unik()
    gpkg = DATA / "gambut_kalimantan.gpkg"
    if gpkg.exists():
        gambut = gpd.read_file(gpkg, layer="gambut").to_crs(3395)
        pts = gpd.GeoDataFrame(titik[["lat_r", "lon_r"]],
                               geometry=gpd.points_from_xy(titik["lon_r"], titik["lat_r"]), crs=4326).to_crs(3395)
        dekat = gpd.sjoin_nearest(pts, gambut[["geometry"]], how="left", max_distance=50_000, distance_col="jarak_m")
        dekat = dekat[~dekat.index.duplicated()]
        jarak = dekat["jarak_m"].reindex(pts.index).fillna(50_000).values
        titik["gambut"] = (jarak <= 1.0).astype(np.int8)
        titik["jarak_gambut_km"] = np.round(jarak / 1000.0, 3)
        log(f"  titik di lahan gambut: {titik['gambut'].mean():.1%}")
    else:
        log("  (lewati gambut: data/gambut_kalimantan.gpkg belum ada, jalankan langkah gambut)")
    try:
        lc = langkah_lahan(titik[["lat_r", "lon_r"]])
        titik = titik.merge(lc, on=["lat_r", "lon_r"], how="left")
    except ImportError:
        log("  (lewati tutupan lahan: rasterio belum terpasang)")
    out = DATA / "fitur_lahan_titik.csv"
    titik.to_csv(out, index=False)
    log(f"Selesai -> {out} ({len(titik):,} lokasi, kolom: {list(titik.columns)})")


LANGKAH = {
    "snpp2026": langkah_snpp2026,
    "cuaca2026": lambda: jalankan_script("fetch_weather_2026.py"),
    "bangun2026": lambda: jalankan_script("build_dataset_2026.py"),
    "noaa20": langkah_noaa20,
    "bangun_noaa20": langkah_bangun_noaa20,
    "gambut": langkah_gambut,
    "fitur": langkah_fitur,  # termasuk tutupan lahan (WorldCover)
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langkah", nargs="+", choices=list(LANGKAH) + ["lahan"], default=list(LANGKAH),
                    help="langkah yang dijalankan (default: semua, berurutan)")
    args = ap.parse_args()
    if not Path("projek_jst_karhutla.ipynb").exists():
        sys.exit("Jalankan dari root repo (folder yang berisi projek_jst_karhutla.ipynb).")
    t0 = time.time()
    for nama in args.langkah:
        t = time.time()
        if nama == "lahan":
            hasil = langkah_lahan()
            hasil.to_csv(DATA / "fitur_tutupan_lahan_titik.csv", index=False)
        else:
            LANGKAH[nama]()
        log(f"[{nama}] selesai dalam {(time.time() - t) / 60:.1f} menit")
    log(f"\nSemua langkah selesai dalam {(time.time() - t0) / 60:.1f} menit.")


if __name__ == "__main__":
    main()
