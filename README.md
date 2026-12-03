# Sistem Peringatan Dini & Prioritas Pemadaman Karhutla Kalimantan

Proyek ini adalah **sistem komputer cerdas (AI)** yang belajar dari **data satelit panas (NASA VIIRS), cuaca harian, dan peta lahan gambut/tutupan lahan** di Kalimantan selama **5 tahun (2021–2025)**, lalu diuji langsung pada kejadian kebakaran hutan dan lahan (karhutla) nyata **September–November 2026**.

---

## Bagaimana Cara Kerjanya? (2 Langkah Utama)

1. **Langkah 1 — Peringatan Dini: *"Besok di mana yang rawan terbakar?"***
   - Dengan melihat kondisi cuaca (suhu panas, kekeringan tanah, angin, dan berapa hari tidak hujan) serta riwayat titik api di wilayah tersebut dan sekitarnya, sistem menebak wilayah mana yang berpotensi muncul api **1 hingga 3 hari ke depan**.
   - **Hasil uji kejadian nyata 2026:** Dari 10 wilayah yang benar-benar terbakar, sistem berhasil **mendeteksi lebih dari 9 wilayah sebelumnya (92%–95%)**, dengan skor ketepatan peringatan dini (**ROC-AUC**) **`0,88` (besok)** dan **`0,90` (3 hari ke depan)**.

2. **Langkah 2 — Prioritas Pemadaman: *"Jika sudah ada api, seberapa parah dan siapa yang harus turun?"***
   - Saat satelit menangkap titik panas (dari satelit **Suomi-NPP** dan **NOAA-20**), sistem memperkirakan kekuatan apinya (*Fire Radiative Power* / FRP dalam satuan MW) lalu mengelompokkannya ke 3 tingkat tindakan:
     - **Ringan (`< 8 MW`):** Cukup dipantau lewat satelit.
     - **Sedang (`8–20 MW`):** Turunkan tim pemadam darat (Manggala Agni).
     - **Bahaya / Kritis (`>= 20 MW`):** Prioritaskan pemadaman udara (*water bombing* helikopter).
   - **Hasil uji kejadian nyata 2026:** Sekitar **83%–85% titik api** berhasil dikelompokkan tingkat bahayanya dengan tepat, dan deteksi api kritis ($\ge 20$ MW) meningkat hingga **`55,5%`** setelah menggabungkan data satelit **NOAA-20** dan **peta gambut/tutupan lahan**.

---

## Ringkasan Grafik & Temuan Utama

- **[Evaluasi Model Utama](outputs/hasil_evaluasi_jst.png):** Memperlihatkan penurunan kesalahan model baru (`TabResNet-PLR` & Model Gabungan) dibanding model lama, serta tingkat ketepatan pada tiap kategori bahaya.
- **[Hubungan Faktor Cuaca & Api](outputs/matriks_korelasi_fitur.png):** Menunjukkan faktor mana yang paling berhubungan dengan besarnya api.
- **[Faktor Paling Berpengaruh (XAI)](outputs/xai_importance_global.png):** Membuka "kotak hitam" AI untuk memastikan model benar-benar belajar pola alam yang masuk akal (suhu titik api, energi panas sekitar, kekeringan udara, dan lahan gambut), bukan menebak acak.
- **[Peringatan Dini Besok (XAI)](outputs/xai_early_warning_shap.png):** Faktor penentu peringatan kebakaran 1 hari sebelumnya.

---

## Keterbatasan yang Perlu Diketahui

1. **Terhalang awan & sensor mentok:** Saat cuaca mendung/berasap tebal atau api sangat panas hingga sensor satelit mentok di batas `367 K`, sekitar 1% api paling ekstrem masih sulit ditebak tepat.
2. **Alarm palsu pada peringatan dini:** Untuk menjaga agar kebakaran besar tidak terlewat (*Recall* 92%), sekitar 3–4 dari 10 peringatan dini kadang tidak berujung kebakaran (*Precision* 62%).

---

## Struktur Folder Projek

```text
.
├── projek_jst_karhutla.ipynb   # Notebook utama (pengolahan data, pemodelan, evaluasi 2026, XAI & kesimpulan)
├── requirements.txt            # Daftar library Python yang dibutuhkan
├── data/                       # Data satelit VIIRS (SNPP & NOAA-20), cuaca harian (2021–2026), & peta gambut
├── outputs/                    # Gambar grafik evaluasi, XAI (SHAP/LIME), & tabel ringkasan hasil
└── scripts/                    # Skrip bantu untuk menarik data satelit 2026, cuaca, gambut, & penggabungan data
```
