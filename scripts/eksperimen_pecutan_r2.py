"""Eksperimen "pecutan" R²: seberapa jauh R² prediksi FRP bisa naik secara jujur?

Dijalankan dari root repo (butuh data LFS sudah terunduh):

    python -u scripts/eksperimen_pecutan_r2.py                  # 1 seed (42), ±10 menit di CPU
    python -u scripts/eksperimen_pecutan_r2.py --seeds 42 7 2026

Fitur dibangun dengan sel notebook `projek_jst_karhutla.ipynb` yang sama persis
(setup, audit, pembersihan SNPP + NOAA-20, rekayasa 173 fitur), lalu LightGBM
dengan hiperparameter notebook dilatih pada beberapa skenario:

  A1  pass-group split, tanpa 12 fitur gambut & tutupan lahan (161 fitur)
  A2  pass-group split, + gambut & tutupan lahan (173 fitur)
  C   pass-group split, 173 fitur, objective L2 (langsung meminimalkan MSE)
  B   date-group split (semua overpass S-NPP & NOAA-20 di hari yang sama
      ikut satu sisi), 173 fitur
  B0  date-group split, 161 fitur
  T1/T2 temporal split (latih <=2023, validasi 2024, uji 2025), 161 vs 173 fitur
      (hanya untuk seed pertama)

Metrik: R² (skala MW, sama dengan notebook), R² skala log1p, MSE, porsi MSE
dari 1% galat terbesar, dan R² setelah prediksi per titik DIJUMLAHKAN per
klaster api (sel 0,05° ≈ 5,5 km per overpass) dan per sel 0,5° per overpass,
dibandingkan baseline naif "jumlah titik × rata-rata FRP data latih".

Output: outputs/pecutan_r2_eksperimen.csv, outputs/pecutan_r2_ringkasan.csv,
outputs/pecutan_r2_agregat.csv
"""
import argparse
import json
import os
import time

import matplotlib

matplotlib.use('Agg')
import numpy as np
import pandas as pd

NB = 'projek_jst_karhutla.ipynb'
PENANDA_SEL = [
    ('setup', ['import lightgbm as lgb', 'SEED =']),
    ('audit', ["raw = pd.read_csv('data/nasa_viirs_kalimantan_raw.csv')"]),
    ('pembersihan', ["data_karhutla_noaa20_dengan_cuaca.csv", "pass_id"]),
    ('fitur', ['def build_features_160']),
]


def jalankan_sel_notebook(ns):
    nb = json.load(open(NB, encoding='utf-8'))
    sel = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    for nama, penanda in PENANDA_SEL:
        cocok = [s for s in sel if all(p in s for p in penanda)]
        if len(cocok) != 1:
            raise RuntimeError(f'Sel "{nama}" tidak ditemukan tunggal di {NB} ({len(cocok)} cocok)')
        t = time.time()
        exec(compile(cocok[0], f'notebook:{nama}', 'exec'), ns)
        print(f'[notebook] sel {nama} selesai ({time.time() - t:.0f}s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42])
    args = ap.parse_args()

    os.environ.setdefault('MODE_CEPAT', '0')
    ns = {'display': lambda x, *a, **k: print(x.head(5).to_string() if hasattr(x, 'head') else x)}
    jalankan_sel_notebook(ns)

    import lightgbm as lgb
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import GroupShuffleSplit

    X, y, meta = ns['X_np'], ns['y'], ns['df_meta']
    fitur = np.array(ns['feat_names'])
    lahan = set(ns['LAND_COLS_12'])
    idx_173 = np.arange(X.shape[1])
    idx_161 = np.array([i for i, f in enumerate(fitur) if f not in lahan])
    print(f'X: {X.shape} | fitur tanpa lahan: {len(idx_161)}', flush=True)

    def split_grup(grup, seed):
        idx = np.arange(len(y))
        g1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        itf, ite = next(g1.split(idx, y, groups=grup))
        g2 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        a, b = next(g2.split(itf, y[itf], groups=grup[itf]))
        return itf[a], itf[b], ite

    def latih(kolom, itr, iva, seed, objective):
        kw = dict(objective=objective, n_estimators=2500, learning_rate=0.04, num_leaves=127,
                  min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                  reg_alpha=1.0, reg_lambda=5.0, random_state=seed, n_jobs=-1, verbose=-1)
        if objective == 'tweedie':
            kw['tweedie_variance_power'] = 1.40
        m = lgb.LGBMRegressor(**kw)
        m.fit(X[itr][:, kolom], y[itr], eval_set=[(X[iva][:, kolom], y[iva])],
              callbacks=[lgb.early_stopping(60, verbose=False)])
        return m

    def agregat(ite, p, itr, label, seed):
        rata_latih = y[itr].mean()
        d = pd.DataFrame({'y': y[ite], 'p': p, 'ps': meta['pass_id'].values[ite],
                          'lat': meta['latitude'].values[ite], 'lon': meta['longitude'].values[ite]})
        out = []
        for tingkat, res in [('klaster api 0,05° per overpass', 0.05), ('sel 0,5° per overpass', 0.5)]:
            d['g'] = np.floor(d['lat'] / res).astype(int) * 100000 + np.floor(d['lon'] / res).astype(int)
            g = d.groupby(['ps', 'g']).agg(y=('y', 'sum'), p=('p', 'sum'), n=('y', 'size'))
            out.append(dict(eksperimen=label, seed=seed, tingkat=tingkat, n_kelompok=len(g),
                            R2_model=r2_score(g['y'], g['p']),
                            R2_baseline_jumlah_titik=r2_score(g['y'], g['n'] * rata_latih)))
        return out

    baris, baris_agg = [], []
    yr = meta['year'].values
    for k, seed in enumerate(args.seeds):
        sp_pass = split_grup(meta['pass_id'].values, seed)
        sp_tgl = split_grup(meta['acq_date'].values, seed)
        skenario = [
            ('A1 pass-group, tanpa lahan', idx_161, sp_pass, 'tweedie'),
            ('A2 pass-group, + gambut & lahan', idx_173, sp_pass, 'tweedie'),
            ('C pass-group, + lahan, objective L2', idx_173, sp_pass, 'regression'),
            ('B date-group, + lahan', idx_173, sp_tgl, 'tweedie'),
            ('B0 date-group, tanpa lahan', idx_161, sp_tgl, 'tweedie'),
        ]
        if k == 0:
            sp_temp = (np.where(yr <= 2023)[0], np.where(yr == 2024)[0], np.where(yr == 2025)[0])
            skenario += [('T1 temporal 2025, tanpa lahan', idx_161, sp_temp, 'tweedie'),
                         ('T2 temporal 2025, + lahan', idx_173, sp_temp, 'tweedie')]
        for label, kolom, (itr, iva, ite), obj in skenario:
            t = time.time()
            m = latih(kolom, itr, iva, seed, obj)
            p = np.clip(m.predict(X[ite][:, kolom]), 0, None)
            e2 = np.sort((y[ite] - p) ** 2)[::-1]
            n1 = max(int(0.01 * len(e2)), 1)
            r = dict(eksperimen=label, seed=seed, n_fitur=len(kolom), n_uji=len(ite),
                     iterasi=m.best_iteration_, R2=r2_score(y[ite], p),
                     R2_log=r2_score(np.log1p(y[ite]), np.log1p(p)),
                     MSE=mean_squared_error(y[ite], p),
                     porsi_MSE_1persen_terburuk=e2[:n1].sum() / e2.sum(),
                     R2_jika_1persen_terburuk_tepat=1 - (e2[n1:].sum() / len(e2)) / np.var(y[ite]),
                     detik=round(time.time() - t))
            baris.append(r)
            print({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()}, flush=True)
            if label.startswith(('A2', 'B ', 'T2')):
                baris_agg += agregat(ite, p, itr, label, seed)

    os.makedirs('outputs', exist_ok=True)
    df = pd.DataFrame(baris)
    df.to_csv('outputs/pecutan_r2_eksperimen.csv', index=False)
    ring = df.groupby('eksperimen', sort=False).agg(
        n_seed=('seed', 'size'), R2_rata=('R2', 'mean'), R2_sd=('R2', 'std'),
        R2_log_rata=('R2_log', 'mean'), porsi_MSE_1persen=('porsi_MSE_1persen_terburuk', 'mean'))
    ring.to_csv('outputs/pecutan_r2_ringkasan.csv')
    agg = pd.DataFrame(baris_agg)
    agg.to_csv('outputs/pecutan_r2_agregat.csv', index=False)
    print('\n=== RINGKASAN ===')
    print(ring.round(4).to_string())
    print(agg.groupby(['eksperimen', 'tingkat'], sort=False)[['R2_model', 'R2_baseline_jumlah_titik']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
