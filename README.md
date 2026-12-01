# Prediksi Intensitas Kebakaran Hutan Kalimantan (Fire Radiative Power) Menggunakan JST *TabResNet-PLR*, GBDT, dan *Hybrid Ensemble*

## 1. Audit Data di Folder `data/` (Dataset Baru 2021–2025 vs Sisa Data Lama)

Folder `data/` berisi dataset baru multi-tahun (2021–2025) beserta beberapa berkas sisa eksperimen lama (Oktober–November 2026). Hasil audit kelayakan tiap berkas:

| Berkas | Baris × Kolom | Cakupan Periode | Status | Catatan Teknis |
|---|---:|---|---|---|
| `nasa_viirs_kalimantan_raw.csv` | 193.106 × 15 | 2021-01-01 s/d 2025-12-31 | **Dipakai (setelah cleaning)** | Sumber utama VIIRS 375m. Wajib difilter ke `type == 0` (kebakaran vegetasi: 184.457 baris), membuang **8.130 titik sumber statis industri/tambang (`type=2`)**, **519 titik lepas pantai (`type=3`)**, **7 baris `frp = 0`**, dan **2 outlier ekstrem (`frp >= 500`, maks 943,38 MW)** → **184.448 baris bersih**. |
| `data_karhutla_dengan_cuaca.csv` | 193.106 × 54 | 2021-01-01 s/d 2025-12-31 | **Dipakai sebagian** | Kolom `type` terhapus sehingga harus diselaraskan ulang dengan `nasa_viirs_kalimantan_raw.csv`. Selain itu, 38 kolom lag cuaca mentah (1d/3d/7d/14d/30d) sangat kolinear dan memicu *overfitting* tanggal kebakaran jika dipakai semua tanpa kurasi. |
| `daily_weather.csv` | 410.397 × 10 | 2020-12-01 s/d 2025-12-31 | **Dipakai terbatas** | Resolusi kasar (**0,5° ≈ 55 km**, agregat harian). `soil_moisture_0_to_7cm_mean` berskala indeks kebasahan 0–1 (median 0,910), berbeda satuan dari ERA5 volumetrik (`m³/m³`). |
| `grid_cells.csv` | 221 × 4 | 221 sel (0,5°) | **Dipakai** | Referensi koordinat grid cuaca 0,5° (`n_points` masih menghitung `type=2,3`). |
| `data_karhutla_kalimantan_cleaned.csv` | 35.826 × 9 | Okt–Nov 2026 | **Tidak dipakai** | Berasal dari dataset lama (15 hari); tidak cocok dengan `nasa_viirs_kalimantan_raw.csv` baru. |
| `hourly_weather.csv` | 850.080 × 9 | 2026-10-11 s/d 2026-11-02 | **Tidak dipakai** | Grid 0,1° untuk periode Okt–Nov 2026; **0% irisan tanggal** dengan data 2021–2025. |

---

## 2. Temuan Kunci Fisika Sensor & Rekayasa 160 Fitur

1. **Saturasi & *Fold-Over* Kanal I-4 VIIRS**:
   - **6.342 baris (3,28%)** mengalami saturasi pada `bright_ti4 == 367,0 K` sehingga tidak lagi mencerminkan kenaikan FRP.
   - **58 baris** mengalami *pixel fold-over* (`bright_ti4 == 208,0 K` pada api ekstrem dengan FRP 67–286 MW) — dipetakan ulang ke `380 K` + flag `is_fold`.
2. **Replikasi FRP dari Kanal M-13 (750m)**:
   - **44,2% piksel** `type=0` berbagi nilai FRP persis sama dengan piksel tetangga pada sapuan satelit (*overpass*) yang sama karena NASA menghitung FRP pada piksel M-13 750m.
   - Rekayasa fitur **`cKDTree` per `pass_id`** ($K=5$ tetangga terdekat, agregasi multi-skala `0,005°–0,15°`, *footprint* dinamis M-band, jarak ke piksel saturasi terdekat `dist_nearest_sat`, dan suhu ekses terhadap latar lokal `excess_ti5`) memberikan lonjakan akurasi terbesar.
3. **Persistensi Kausal & Cuaca Terkurasi**:
   - Fitur historis kausal (`past_1d_cnt`, `past_3d_cnt`, `past_7d_cnt`, `cum_prior_cell02`) dihitung ketat sebelum tanggal `t` tanpa target.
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
- **Hybrid Ensemble (40% JST `TabResNet-PLR` + 60% GBDT Trio)**: `0.22 PLR_Tw + 0.18 PLR_Cmp + 0.20 LGB + 0.22 XGB + 0.18 CB`.

---

## 4. Hasil Evaluasi di 3 Protokol Pengujian

Seluruh angka dieksekusi langsung di [`projek_jst_karhutla.ipynb`](file:///c:/vibing/projek_jst_karhutla.ipynb) pada **184.448 sampel bersih** (`type == 0`, `0 < frp < 500`):

### 4.1 Random Split (64% Train / 16% Val / 20% Test = 36.890 sampel)

| Model | MSE | RMSE (MW) | MAE (MW) | R² | Acc Mitigasi (%) | Critical Recall (%) |
|---|---:|---:|---:|---:|---:|---:|
| JST Lama (8 fitur dasar + Isotonic) | 134,316 | 11,590 | 5,204 | 0,2865 | 66,13% | 30,98% |
| JST Lama (23 fitur lama + Isotonic) | 130,509 | 11,424 | 5,103 | 0,3067 | 64,57% | 30,34% |
| JST Baru: `PLR-ResNet Tweedie` (2-seed) | 94,888 | 9,741 | 4,122 | 0,4959 | 74,61% | **50,21%** |
| JST Baru: Pure Neural Blend | 94,068 | 9,699 | 4,003 | 0,5003 | 75,46% | 48,96% |
| LightGBM Tweedie ($p=1,40$) | 92,938 | 9,640 | **3,824** | 0,5063 | **76,73%** | 46,64% |
| GBDT Trio Average (LGB + XGB + CB) | 92,339 | 9,609 | 3,842 | 0,5095 | 76,50% | 47,91% |
| **Hybrid Ensemble (40% PLR-ResNet + 60% GBDT)** | **90,364** | **9,506** | 3,844 | **0,5200** | 76,44% | 48,85% |

### 4.2 Pass-Group Split (Bebas Kebocoran *Overpass* yang Sama) & Temporal Split (Test Tahun 2025)

| Model | Pass-Group MSE | Pass-Group R² | Temporal 2025 MSE | Temporal 2025 R² |
|---|---:|---:|---:|---:|
| JST Lama (8 fitur dasar + Isotonic) | 139,946 | 0,1944 | — | — |
| JST Lama (23 fitur lama + Isotonic) | 123,343 | 0,2900 | — | — |
| JST Baru: Pure Neural Blend (`TabResNet-PLR`) | 94,123 | 0,4582 | 120,612 | 0,4142 |
| GBDT Trio Average (LGB + XGB + CB) | 91,053 | 0,4759 | 120,542 | 0,4145 |
| **Hybrid Ensemble (40% PLR-ResNet + 60% GBDT)** | **89,651** | **0,4839** | **116,664** | **0,4334** |

![Evaluasi Model](outputs/hasil_evaluasi_jst.png)

---

## 5. Apakah Datanya Sudah Cukup?

**Belum sepenuhnya cukup** untuk menembus akurasi tinggi (*R² > 0,70*) pada segmen ekstrem (`CRITICAL >= 20 MW`):
- Hanya **1% sampel galat terburuk (368 titik uji)** menyumbang **64,6% dari total MSE** (top 5% menyumbang **86,1% MSE**).
- Titik api terisolasi dengan `bright_ti4 = 337,06 K` dan `bright_ti5 = 293,06 K` tanpa tetangga (`cnt_018 = 0`) tetap dapat mencatat `FRP = 391,12 MW` karena FRP VIIRS diturunkan dari **kanal M-13 dual-gain 750m** yang tidak tersedia pada berkas CSV FIRMS.
- Data yang sangat dibutuhkan untuk pengembangan berikutnya:
  1. **Radiansi/suhu kanal M-13 (750m)** atau sub-pixel fire area/temperature dari produk VIIRS Level-2 (`VNP14IMG`).
  2. **Peta tutupan lahan, kedalaman gambut, dan NDVI/EVI** untuk membedakan kebakaran gambut (*smoldering*) vs semak/hutan terbuka.
  3. **Cuaca resolusi lebih tinggi (ERA5-Land 0,1° per jam)** yang diselaraskan ke jam akuisisi satelit (`acq_time`) untuk seluruh rentang 2021–2025.

---

## 6. Cara Menjalankan

```powershell
python experiments/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 projek_jst_karhutla.ipynb
```
