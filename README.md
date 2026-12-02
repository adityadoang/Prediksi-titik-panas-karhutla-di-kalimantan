# Prediksi Intensitas Kebakaran Hutan Kalimantan (Fire Radiative Power) Menggunakan JST *TabResNet-PLR*, GBDT, dan *Hybrid Ensemble*

> **Revisi 2 Des 2026 (branch `xai-dan-perbaikan`).** Audit update data 2026 + *forecast*, perbaikan evaluasi, dan penambahan **Explainable AI**. Ringkasnya:
> 1. Cuaca 2026 sebelumnya dari Open-Meteo (ERA5), sedangkan data latih 2021–2025 dari NASA POWER. Definisinya beda (VPD Okt 2026 1,86 kPa vs 0,57 kPa di Okt 2023). `scripts/fetch_weather_2026.py` sekarang memakai NASA POWER, dan notebook mengecek konsistensi ini di Bagian 2B.
> 2. Data VIIRS 2026 berhenti di 2 Nov karena **satelit Suomi-NPP berhenti mengirim data 2 Nov 2026 13:00 UTC** (penggantinya NOAA-20/NOAA-21). Hari yang tidak lengkap (2 Nov, 24 titik) otomatis dibuang. Dataset 2026 kini menyimpan *padding* sejak 24 Sep agar fitur histori api di awal Oktober benar.
> 3. `cum_prior_cell02` (kumulatif sejak 2021, tidak stasioner) diganti `past_14d_cnt`. Bug `nbr_gauss_ti4/ti5` = 0 K untuk titik tanpa tetangga (21% data) diperbaiki; bug ini ditemukan lewat PDP.
> 4. Grafik & analisis per band memakai **Pass-Group Split**, dan **bobot ensemble dipilih dari validasi**.
> 5. **Bagian 8D — XAI:** *permutation importance*, SHAP global & lokal, PDP/ICE, LIME (JST), dan SHAP untuk *early warning*.

## 1. Audit Data di Folder `data/` (Dataset Baru 2021–2025 vs Sisa Data Lama)

Folder `data/` berisi dataset baru multi-tahun (2021–2025) beserta beberapa berkas sisa eksperimen lama (Oktober–November 2026). Hasil audit kelayakan tiap berkas:

| Berkas | Baris × Kolom | Cakupan Periode | Status | Catatan Teknis |
|---|---:|---|---|---|
| `nasa_viirs_kalimantan_raw.csv` | 193.106 × 15 | 2021-01-01 s/d 2025-12-31 | **Dipakai (setelah cleaning)** | Sumber utama VIIRS 375m. Wajib difilter ke `type == 0` (kebakaran vegetasi: 184.457 baris), membuang **8.130 titik sumber statis industri/tambang (`type=2`)**, **519 titik lepas pantai (`type=3`)**, **7 baris `frp = 0`**, dan **2 outlier ekstrem (`frp >= 500`, maks 943,38 MW)** → **184.448 baris bersih**. |
| `data_karhutla_dengan_cuaca.csv` | 193.106 × 54 | 2021-01-01 s/d 2025-12-31 | **Dipakai sebagian** | Kolom `type` terhapus sehingga harus diselaraskan ulang dengan `nasa_viirs_kalimantan_raw.csv`. Selain itu, 38 kolom lag cuaca mentah (1d/3d/7d/14d/30d) sangat kolinear dan memicu *overfitting* tanggal kebakaran jika dipakai semua tanpa kurasi. |
| `daily_weather.csv` | 410.397 × 10 | 2020-12-01 s/d 2025-12-31 | **Dipakai** | **NASA POWER (MERRA-2)**. Resolusi kasar (**0,5° ≈ 55 km**, agregat harian). `soil_moisture_0_to_7cm_mean` berskala indeks kebasahan 0–1 (median 0,910), berbeda satuan dari ERA5 volumetrik (`m³/m³`). |
| `grid_cells.csv` | 221 × 4 | 221 sel (0,5°) | **Dipakai** | Referensi koordinat grid cuaca 0,5° (`n_points` masih menghitung `type=2,3`). |
| `data_karhutla_kalimantan_cleaned.csv` | 35.826 × 9 | Okt–Nov 2026 | **Tidak dipakai** | Berasal dari dataset lama (15 hari); tidak cocok dengan `nasa_viirs_kalimantan_raw.csv` baru. |
| `hourly_weather.csv` | 850.080 × 9 | 2026-10-11 s/d 2026-11-02 | **Tidak dipakai** | Grid 0,1° untuk periode Okt–Nov 2026; **0% irisan tanggal** dengan data 2021–2025. |
| `nasa_viirs_kalimantan_2026_raw.csv` | 111.795 × 14 | 2026-09-24 s/d 2026-11-02 | **Uji 2026** | VIIRS S-NPP NRT. **Suomi-NPP berhenti mengirim data 2 Nov 2026 13:00 UTC**, jadi 2 Nov hanya 24 titik dan otomatis dibuang; data setelahnya harus dari NOAA-20/NOAA-21 (sensor identik). Ambil ulang 31 Agt–1 Nov untuk padding 30 hari. |
| `daily_weather_2026.csv` | 20.111 × 10 | 2026-09-01 s/d 2026-11-30 | **Uji 2026 (perlu diganti)** | Masih Open-Meteo ERA5, berbeda sumber dengan data latih. Ambil ulang dengan `scripts/fetch_weather_2026.py` (NASA POWER). |
| `data_karhutla_dengan_cuaca_2026.csv` | 111.795 × 55 | 2026-09-24 s/d 2026-11-02 | **Uji 2026** | Keluaran `scripts/build_dataset_2026.py`. Sebelum 1 Okt = *padding* fitur; evaluasi 1 Okt–1 Nov (95.609 titik vegetasi). |

---

## 2. Temuan Kunci Fisika Sensor & Rekayasa 160 Fitur

1. **Saturasi & *Fold-Over* Kanal I-4 VIIRS**:
   - **6.342 baris (3,28%)** mengalami saturasi pada `bright_ti4 == 367,0 K` sehingga tidak lagi mencerminkan kenaikan FRP.
   - **58 baris** mengalami *pixel fold-over* (`bright_ti4 == 208,0 K` pada api ekstrem dengan FRP 67–286 MW) — dipetakan ulang ke `380 K` + flag `is_fold`.
2. **Replikasi FRP dari Kanal M-13 (750m)**:
   - **44,2% piksel** `type=0` berbagi nilai FRP persis sama dengan piksel tetangga pada sapuan satelit (*overpass*) yang sama karena NASA menghitung FRP pada piksel M-13 750m.
   - Rekayasa fitur **`cKDTree` per `pass_id`** ($K=5$ tetangga terdekat, agregasi multi-skala `0,005°–0,15°`, *footprint* dinamis M-band, jarak ke piksel saturasi terdekat `dist_nearest_sat`, dan suhu ekses terhadap latar lokal `excess_ti5`) memberikan lonjakan akurasi terbesar.
3. **Persistensi Kausal & Cuaca Terkurasi**:
   - Fitur historis kausal (`past_1d_cnt`, `past_3d_cnt`, `past_7d_cnt`, `past_14d_cnt`) dihitung ketat sebelum tanggal `t` tanpa target. *(Revisi: `cum_prior_cell02` diganti karena nilai kumulatifnya terus naik dari 2021 ke 2025 dan mulai lagi dari nol di 2026.)*
   - Fitur cuaca dikurasi ke variabel non-redundan + anomali 30 hari (`temp_anom_30d`, `rh_anom_30d`, `vpd_anom_30d`, `diurnal_temp`, `wind_gust_diff`) tanpa `day_idx`.

![Matriks Korelasi Fitur](outputs/matriks_korelasi_fitur.png)

---

## 3. Arsitektur JST Baru (`TabResNet-PLR`) & Eksplorasi Metode Alternatif

### Peningkatan JST:
- **`QuantileTransformer(output_distribution='normal')`**: menstabilkan fitur hitung dan jarak yang sangat *skewed*.
- **Per-Feature PLR Embeddings** (*Periodic + Linear + SiLU*, Gorishniy et al. 2022): membantu jaringan syaraf menangkap batas tajam (seperti saturasi `367 K` dan klaster spasial).
- **SwiGLU Residual Blocks (`TabResNet-PLR`)** + `CosineAnnealingLR` + 2-seed bagging.
- **Loss Tanpa Bias `expm1`**: kombinasi **Tweedie Deviance Loss ($p=1,40$)** dan **Composite Loss** ($\text{MSE}_{\log1p} + 0,015 \cdot \text{SmoothL1}_{\text{MW}}$).

### Metode Alternatif & Hybrid Ensemble:
- **LightGBM Tweedie ($p=1,40$)**, **XGBoost Tweedie ($p=1,40$)**, **CatBoost Tweedie ($p=1,40$)**.
- **Hybrid Ensemble (JST `TabResNet-PLR` + GBDT Trio)**: bobot Tweedie/Composite di dalam JST dan bobot JST/GBDT **dipilih dari MSE data validasi** (grid 0–1, langkah 0,05), bukan angka tetap. Pada Pass-Group terpilih JST 0,65 / GBDT 0,35.

---

## 4. Hasil Evaluasi

Angka di bawah berasal dari eksekusi penuh `projek_jst_karhutla.ipynb` (`MODE_CEPAT = False`, CPU 2 core, ±98 menit) pada **184.448 sampel bersih** 2021–2025. Run GPU bisa sedikit berbeda karena urutan bilangan acak berbeda.

### 4.1 Pass-Group Split — protokol utama (uji 34.631 titik, tidak ada *overpass* yang sama di latih & uji)

| Model | MSE | RMSE (MW) | MAE (MW) | R² | Acc Mitigasi (%) | Critical Recall (%) |
|---|---:|---:|---:|---:|---:|---:|
| JST Lama (8 fitur dasar + Isotonic) | 143,62 | 11,98 | 5,81 | 0,173 | 65,97 | 36,23 |
| JST Lama (23 fitur lama + Isotonic) | 122,66 | 11,08 | 5,35 | 0,294 | 65,13 | 35,51 |
| JST Baru: `PLR-ResNet` Tweedie (2-seed) | 95,16 | 9,76 | 4,38 | 0,452 | 73,35 | **53,23** |
| JST Baru: Pure Neural Blend | 93,42 | 9,67 | 4,21 | 0,462 | 74,59 | 50,35 |
| GBDT Trio Average (LGB + XGB + CB) | 91,17 | 9,55 | 4,18 | 0,475 | 74,07 | 46,93 |
| **Hybrid Ensemble (JST 0,65 + GBDT 0,35)** | **90,09** | **9,49** | **4,15** | **0,481** | 74,54 | 49,74 |

### 4.2 Pembanding: Random Split & Temporal Split

| Model | Random MSE | Random R² | Temporal 2025 MSE | Temporal 2025 R² |
|---|---:|---:|---:|---:|
| JST Lama (23 fitur lama + Isotonic) | 134,75 | 0,284 | — | — |
| JST Baru: Pure Neural Blend | 93,33 | 0,504 | 130,97 | 0,364 |
| GBDT Trio Average | 92,49 | 0,509 | **119,47** | **0,420** |
| Hybrid Ensemble (bobot validasi) | **90,67** | **0,518** | 120,95 | 0,413 |

Random Split sedikit lebih optimis (R² 0,518 vs 0,481) karena kebocoran antar piksel satu *overpass*. Di Temporal 2025, setelah bobot dipilih dari validasi 2024, GBDT Trio sedikit lebih baik daripada Hybrid. Skor JST Tweedie temporal juga berubah antar-run (121,6 di run GPU sebelumnya vs 135,5 di sini), jadi sebaiknya dipakai lebih banyak seed.

### 4.3 Uji kejadian terkini: Oktober 2026 (latih ≤2024, validasi 2025)

| Model | MSE | R² | Acc Mitigasi (%) | Critical Recall (%) |
|---|---:|---:|---:|---:|
| JST Baru: PLR-ResNet Tweedie | 65,50 | 0,565 | 85,61 | 42,91 |
| GBDT Trio Average | 65,79 | 0,563 | 85,27 | 51,99 |
| **Hybrid Ensemble** | **64,03** | **0,575** | 85,67 | 48,28 |

n = 95.609 titik (1 Okt–1 Nov). *Baseline* "semua LOW" sudah benar 78,4% karena 2026 didominasi titik kecil (64% deteksi malam, median FRP 3,3 MW). Cuaca 2026 belum dari sumber yang sama (lihat Bagian 2B notebook).

### 4.4 *Early warning* kemunculan titik api (panel 221 sel × hari, uji Oktober 2026)

| Tugas | Model | ROC-AUC | PR-AUC | Recall | Presisi | Prevalensi uji |
|---|---|---:|---:|---:|---:|---:|
| Besok (t+1) | Hybrid JST + LightGBM | 0,884 | 0,832 | 0,891 | 0,666 | 40,4% |
| Besok (t+1) | *Baseline* persistensi | 0,778 | 0,646 | 0,743 | 0,729 | 40,4% |
| 3 hari (t+1..t+3) | LightGBM | 0,903 | 0,922 | 0,954 | 0,740 | 57,4% |

Prevalensi di validasi 2025 hanya 7,3% (t+1), jadi Oktober 2026 adalah kondisi yang jauh lebih "panas" daripada data latih.

![Evaluasi Model](outputs/hasil_evaluasi_jst.png)

---

## 5. *Explainable AI* (Bagian 8D notebook)

| Metode | Pertanyaan yang dijawab | Gambar |
|---|---|---|
| *Permutation importance* (per fitur & per grup) | Fitur apa yang paling dipakai JST? | `outputs/xai_importance_global.png` |
| SHAP *GradientExplainer* (global) | Ke arah mana tiap fitur mendorong prediksi? | `outputs/xai_shap_beeswarm.png` |
| SHAP *waterfall* (lokal) | Kenapa titik ini CRITICAL / kenapa meleset? | `outputs/xai_shap_lokal_*.png` |
| PDP + ICE | Bentuk hubungan fitur → prediksi | `outputs/xai_pdp_ice.png` |
| LIME | Pembanding penjelasan lokal SHAP | `outputs/xai_lime_critical.png` |
| SHAP *TreeExplainer* | Apa yang dipakai model *early warning*? | `outputs/xai_early_warning_shap.png` |

Temuan utama:
- **JST FRP terutama memakai suhu kanal I-5 piksel di sekitar titik api** (footprint M-band 750 m & radius 0,5–16 km), bukan cuaca. Mengacak grup tetangga menaikkan MSE 57–98%, cuaca hanya +6,9%, histori api +0,8%. Ini konsisten dengan fisika: FRP dihitung di piksel M-13 750 m, dan I-5 tidak jenuh seperti I-4.
- **Permutasi dan SHAP konsisten** (Spearman peringkat grup 0,83). Arahnya masuk akal: I-5 tetangga lebih panas dan piksel lebih lebar (`scan`) → FRP lebih tinggi, sedangkan latar sekitar yang panas → FRP lebih rendah.
- **Api ekstrem yang meleset** (197,8 MW diprediksi 8,2 MW) tidak punya satu pun fitur dengan kontribusi besar: dari input 375 m, titik itu terlihat biasa. Data yang hilang (radiansi M-13) adalah penyebab utama galat ekstrem.
- **LIME vs SHAP** untuk satu titik CRITICAL: 6 dari 10 fitur teratas sama, tetapi R² lokal LIME hanya 0,35, sehingga SHAP dipakai sebagai penjelasan utama.
- ***Early warning* 79% mengandalkan histori api** (`days_since_fire`, api di sel tetangga). Cuaca menyumbang 16%, dengan hujan sebagai faktor terbesar. Model kuat untuk api yang berlanjut/merembet, tetapi lemah untuk api baru.

![SHAP JST](outputs/xai_shap_beeswarm.png)

---

## 6. Apakah Datanya Sudah Cukup?

**Belum sepenuhnya cukup** untuk menembus akurasi tinggi (*R² > 0,70*) pada segmen ekstrem (`CRITICAL >= 20 MW`):
- Hanya **1% sampel galat terburuk (346 titik uji Pass-Group)** menyumbang **59,4% dari total MSE** (top 5% menyumbang **82,4% MSE**).
- Titik api terisolasi dengan `bright_ti4 = 337,06 K` dan `bright_ti5 = 293,06 K` tanpa tetangga (`cnt_018 = 0`) tetap dapat mencatat `FRP = 391,12 MW` karena FRP VIIRS diturunkan dari **kanal M-13 dual-gain 750m** yang tidak tersedia pada berkas CSV FIRMS.
- Data yang sangat dibutuhkan untuk pengembangan berikutnya:
  1. **Radiansi/suhu kanal M-13 (750m)** atau sub-pixel fire area/temperature dari produk VIIRS Level-2 (`VNP14IMG`).
  2. **Peta tutupan lahan, kedalaman gambut, dan NDVI/EVI** untuk membedakan kebakaran gambut (*smoldering*) vs semak/hutan terbuka.
  3. **Cuaca resolusi lebih tinggi (ERA5-Land 0,1° per jam)** yang diselaraskan ke jam akuisisi satelit (`acq_time`) untuk seluruh rentang 2021–2025.

---

## 7. Cara Menjalankan

```powershell
pip install -r requirements.txt

# (1) Perbarui data 2026 (butuh internet; FIRMS_MAP_KEY dari https://firms.modaps.eosdis.nasa.gov/api/map_key/)
$env:FIRMS_MAP_KEY="<MAP_KEY>"; python -u scripts/fetch_viirs_2026.py   # 31 Agt - 1 Nov 2026 (S-NPP berhenti 2 Nov 2026)
python -u scripts/fetch_weather_2026.py                                  # NASA POWER, sama dengan data latih
python -u scripts/build_dataset_2026.py

# (2) Jalankan notebook (GPU disarankan; ~15-20 menit di GPU, ~1,5-2 jam di CPU)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 projek_jst_karhutla.ipynb
```

Untuk sekadar mengecek kode berjalan (misalnya di laptop tanpa GPU), set environment variable `MODE_CEPAT=1` sebelum menjalankan notebook: epoch & iterasi dipangkas (±17 menit di CPU), dan angkanya **tidak untuk dilaporkan**.

---

## 8. Data Tambahan (scraping)

Semua data tambahan diambil dengan satu script. Jalankan dari root repo:

```powershell
pip install requests pandas numpy scipy geopandas pyogrio shapely rasterio
$env:FIRMS_MAP_KEY="<MAP_KEY>"     # isi di terminal saja, JANGAN ditulis di file / di-commit
python -u scripts/scrape_data_tambahan.py
```

| Langkah | Isi | Output |
|---|---|---|
| `snpp2026` | VIIRS Suomi-NPP 31 Agt–1 Nov 2026 (padding 30 hari; S-NPP berhenti 2 Nov 2026) | `data/nasa_viirs_kalimantan_2026_raw.csv` |
| `cuaca2026`, `bangun2026` | Cuaca 2026 dari NASA POWER + gabung ulang dataset 2026 | `data/daily_weather_2026.csv`, `data/data_karhutla_dengan_cuaca_2026.csv` |
| `noaa20`, `bangun_noaa20` | VIIRS NOAA-20 (pengganti S-NPP, sensor identik) 2021–2025 + 2026, digabung dengan cuaca | `data/data_karhutla_noaa20_dengan_cuaca*.csv` |
| `gambut` | PEATMAP (Xu dkk. 2018, CC BY 4.0) | `data/gambut_kalimantan.gpkg` |
| `fitur` | Per lokasi titik api: gambut (0/1), jarak ke gambut, kelas & proporsi tutupan lahan ESA WorldCover 2021 dalam ~310 m | `data/fitur_lahan_titik.csv` |

Script bisa dihentikan lalu dijalankan ulang (hasil per potongan disimpan di `data/cache/`, sudah di-`.gitignore`). Unduhan WorldCover bisa mencapai beberapa GB. Untuk menjalankan sebagian: `python -u scripts/scrape_data_tambahan.py --langkah gambut fitur`.

Belum termasuk karena butuh akun: indeks bahaya kebakaran (FWI/Drought Code) dari Copernicus CEMS (akun Copernicus + API key), dan tutupan lahan tahunan MapBiomas Indonesia (Google Earth Engine).
