"""Evaluasi visual model dengan Yellowbrick: jangan cuma percaya satu angka skor.

Dijalankan dari root repo (butuh data LFS dan `pip install yellowbrick`):

    python -u scripts/evaluasi_yellowbrick.py                 # ±14 menit di CPU 2 core
    python -u scripts/evaluasi_yellowbrick.py --lc-dari-csv   # ±3 menit: learning curve dibaca dari CSV

Fitur dibangun dengan sel notebook `projek_jst_karhutla.ipynb` yang sama (lewat
`scripts/eksperimen_pecutan_r2.py`). Model yang dievaluasi adalah LightGBM dengan
hiperparameter notebook:

Tahap 2, prediksi FRP per titik (173 fitur, split pass-group seed 42):
  a. PredictionError  FRP aktual vs prediksi di data uji
  b. ResidualsPlot    galat vs prediksi, data latih dan uji
  c. LearningCurve    R² vs jumlah data latih (3 lipatan GroupKFold per overpass):
                      apakah menambah data masih menaikkan R²?
Tahap 1, early warning besok (t+1) (latih <=2024, validasi 2025, uji Okt-Nov 2026):
  d. ConfusionMatrix       pada ambang F1 terbaik di validasi 2025 (sama dengan notebook)
  e. ClassificationReport  precision / recall / F1 per kelas
  f. PrecisionRecallCurve  dengan Average Precision
  g. ROCAUC

Output: outputs/yb_regresi_frp.png, outputs/yb_early_warning.png,
outputs/yb_learning_curve.csv, outputs/yb_ringkasan.csv
"""
import argparse
import json
import os
import sys
import time

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eksperimen_pecutan_r2 import NB, jalankan_sel_notebook  # noqa: E402

FONT = dict(base=9, kecil=8, tick=7)
LC_CSV = 'outputs/yb_learning_curve.csv'


def gaya_plot():
    plt.rcParams.update({
        'font.size': FONT['base'], 'axes.titlesize': FONT['base'], 'axes.labelsize': FONT['base'],
        'legend.fontsize': FONT['kecil'], 'xtick.labelsize': FONT['tick'], 'ytick.labelsize': FONT['tick'],
        'axes.titlelocation': 'left', 'axes.titleweight': 'normal', 'legend.frameon': False,
        'savefig.dpi': 200, 'savefig.bbox': 'tight',
    })


def jalankan_early_warning_lgbm(ns):
    """Sel 8C notebook sampai LightGBM t+1 selesai dilatih (JST ForecastResNet dilewati)."""
    nb = json.load(open(NB, encoding='utf-8'))
    sel = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    for penanda in ('def hari_terakhir_lengkap',):
        cocok = [s for s in sel if penanda in s]
        assert len(cocok) == 1, f'sel dengan "{penanda}" tidak tunggal'
        exec(compile(cocok[0], 'notebook:2B', 'exec'), ns)
    cocok = [s for s in sel if 'def build_panel_ew' in s]
    assert len(cocok) == 1, 'sel early warning tidak ditemukan'
    potong = 'p1_va_jst, p1_te_jst = train_forecast_resnet'
    assert potong in cocok[0], 'penanda potong sel early warning tidak ditemukan'
    t = time.time()
    exec(compile(cocok[0].split(potong)[0], 'notebook:8C', 'exec'), ns)
    print(f'[notebook] early warning LightGBM t+1 selesai ({time.time() - t:.0f}s)', flush=True)


def main(kembalikan_gambar=False, lc_dari_csv=False):
    os.environ.setdefault('MODE_CEPAT', '0')
    ns = {'display': lambda x, *a, **k: print(x.head(5).to_string() if hasattr(x, 'head') else x)}
    jalankan_sel_notebook(ns)

    import lightgbm as lgb
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.metrics import (average_precision_score, f1_score, precision_score, r2_score,
                                 recall_score, roc_auc_score)
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    from yellowbrick.classifier import ROCAUC, ClassificationReport, ConfusionMatrix, PrecisionRecallCurve
    from yellowbrick.model_selection import LearningCurve
    from yellowbrick.regressor import PredictionError, ResidualsPlot
    gaya_plot()  # setelah import yellowbrick, yang memasang gayanya sendiri

    t0 = time.time()
    X, y, meta, SEED = ns['X_np'], ns['y'], ns['df_meta'], ns['SEED']
    grup = meta['pass_id'].values
    idx = np.arange(len(y))
    itf, ite = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(idx, y, groups=grup))
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(itf, y[itf], groups=grup[itf]))
    itr, iva = itf[a], itf[b]

    param = dict(objective='tweedie', tweedie_variance_power=1.40, learning_rate=0.04, num_leaves=127,
                 min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                 reg_alpha=1.0, reg_lambda=5.0, random_state=SEED, n_jobs=-1, verbose=-1)
    reg = lgb.LGBMRegressor(n_estimators=2500, **param)
    reg.fit(X[itr], y[itr], eval_set=[(X[iva], y[iva])], callbacks=[lgb.early_stopping(60, verbose=False)])
    reg._estimator_type = 'regressor'  # yellowbrick 1.5 membaca atribut lama ini (scikit-learn >= 1.6 menghapusnya)
    p_te = np.clip(reg.predict(X[ite]), 0, None)
    r2_uji = r2_score(y[ite], p_te)
    print(f'Regresi FRP: iterasi {reg.best_iteration_}, R² uji pass-group {r2_uji:.4f}', flush=True)

    # (c) learning curve: 3 lipatan GroupKFold per overpass, jumlah pohon tetap = iterasi terbaik di atas
    if lc_dari_csv and os.path.exists(LC_CSV):
        tabel_lc = pd.read_csv(LC_CSV)
        print(f'Learning curve dibaca dari {LC_CSV}', flush=True)
    else:
        t = time.time()
        lipatan = list(GroupKFold(n_splits=3).split(X, y, groups=grup))
        est_lc = lgb.LGBMRegressor(n_estimators=reg.best_iteration_, **param)
        est_lc._estimator_type = 'regressor'
        fig_lc, ax_lc = plt.subplots()
        lc = LearningCurve(est_lc, cv=lipatan, scoring='r2', train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
                           shuffle=True, random_state=SEED, n_jobs=1, ax=ax_lc)
        print('Learning curve: 5 ukuran data x 3 lipatan = 15 kali latih...', flush=True)
        import joblib
        with joblib.parallel_config(backend='sequential'):  # paralel (loky) di laptop 2 core justru jauh lebih lambat
            lc.fit(X, y)
        plt.close(fig_lc)
        tabel_lc = pd.DataFrame({'n_latih': lc.train_sizes_, 'R2_latih_rata': lc.train_scores_.mean(1),
                                 'R2_latih_sd': lc.train_scores_.std(1), 'R2_validasi_rata': lc.test_scores_.mean(1),
                                 'R2_validasi_sd': lc.test_scores_.std(1)})
    print(f'Learning curve ({time.time() - t0:.0f}s sejak awal)\n{tabel_lc.round(4).to_string()}', flush=True)

    # Tahap 1: early warning t+1
    jalankan_early_warning_lgbm(ns)
    clf = ns['lgb_ew1']
    clf._estimator_type = 'classifier'
    y_va1, y_te1 = ns['y_va1'].astype(int), ns['y_te1'].astype(int)
    p_va1, p_te1 = ns['p1_va_lgb'], ns['p1_te_lgb']
    X_va_ew, X_te_ew = ns['X_va_ew'], ns['X_te_ew']
    thr = max(np.linspace(0.15, 0.7, 23), key=lambda t_: f1_score(y_va1, p_va1 >= t_))  # sama dengan notebook

    class DenganAmbang(BaseEstimator, ClassifierMixin):
        """Membungkus model terlatih supaya predict() memakai ambang dari validasi, bukan 0,5."""
        _estimator_type = 'classifier'

        def __init__(self, model=None, ambang=0.5):
            self.model, self.ambang = model, ambang
            self.classes_ = np.array([0, 1])

        def fit(self, X_, y_=None):
            return self

        def predict_proba(self, X_):
            return self.model.predict_proba(X_)

        def predict(self, X_):
            return (self.model.predict_proba(X_)[:, 1] >= self.ambang).astype(int)

    clf_thr = DenganAmbang(clf, thr)
    kelas = ['tidak ada api', 'ada api']
    pred_te = (p_te1 >= thr).astype(int)
    tp = int(((pred_te == 1) & (y_te1 == 1)).sum()); fp = int(((pred_te == 1) & (y_te1 == 0)).sum())
    fn = int(((pred_te == 0) & (y_te1 == 1)).sum()); tn = int(((pred_te == 0) & (y_te1 == 0)).sum())
    ringkas = pd.DataFrame([
        dict(bagian='regresi FRP', metrik='R2 uji pass-group (seed 42)', nilai=r2_uji),
        dict(bagian='regresi FRP', metrik='R2 validasi learning curve pada 10% data latih', nilai=tabel_lc['R2_validasi_rata'].iloc[0]),
        dict(bagian='regresi FRP', metrik='R2 validasi learning curve pada 100% data latih', nilai=tabel_lc['R2_validasi_rata'].iloc[-1]),
        dict(bagian='early warning t+1', metrik='ambang (F1 terbaik validasi 2025)', nilai=thr),
        dict(bagian='early warning t+1', metrik='prevalensi uji 2026', nilai=y_te1.mean()),
        dict(bagian='early warning t+1', metrik='precision', nilai=precision_score(y_te1, pred_te)),
        dict(bagian='early warning t+1', metrik='recall', nilai=recall_score(y_te1, pred_te)),
        dict(bagian='early warning t+1', metrik='F1', nilai=f1_score(y_te1, pred_te)),
        dict(bagian='early warning t+1', metrik='Average Precision (PR-AUC)', nilai=average_precision_score(y_te1, p_te1)),
        dict(bagian='early warning t+1', metrik='ROC-AUC', nilai=roc_auc_score(y_te1, p_te1)),
        dict(bagian='early warning t+1', metrik='TP / FP / FN / TN', nilai=f'{tp} / {fp} / {fn} / {tn}'),
    ])
    print(ringkas.to_string(), flush=True)

    # ---------- Gambar 1: regresi FRP ----------
    fig1 = plt.figure(figsize=(7.2, 6.4))
    gs = fig1.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.5, wspace=0.38)
    ax_a, ax_b, ax_c = fig1.add_subplot(gs[0, 0]), fig1.add_subplot(gs[0, 1]), fig1.add_subplot(gs[1, :])

    pe = PredictionError(reg, is_fitted=True, ax=ax_a, bestfit=False, identity=True, alpha=0.15)
    pe.score(X[ite], y[ite]); pe.finalize()
    for kol in ax_a.collections:
        kol.set_sizes([3])
    ax_a.set_xscale('log'); ax_a.set_yscale('log')
    bawah = 0.8 * min(y[ite].min(), p_te.min())
    ax_a.set_xlim(bawah, 600); ax_a.set_ylim(bawah, 600)
    ax_a.set_xlabel('FRP aktual (MW)'); ax_a.set_ylabel('FRP prediksi (MW)')
    ax_a.set_title(f'a  Api besar diprediksi terlalu kecil (R² uji {r2_uji:.2f})'.replace('.', ','))
    if ax_a.get_legend() is not None:
        ax_a.get_legend().remove()
    ax_a.text(0.97, 0.04, 'garis putus = prediksi sempurna', transform=ax_a.transAxes, ha='right', va='bottom',
              fontsize=FONT['kecil'], color='0.35')

    rng = np.random.RandomState(SEED)
    i_lat = rng.choice(itr, size=min(20000, len(itr)), replace=False)
    rp = ResidualsPlot(reg, is_fitted=True, ax=ax_b, hist=True, qqplot=False, train_alpha=0.15, test_alpha=0.15)
    rp.fit(X[i_lat], y[i_lat]); rp.score(X[ite], y[ite]); rp.finalize()
    for kol in ax_b.collections:
        kol.set_sizes([3])
    r2_latih = r2_score(y[i_lat], np.clip(reg.predict(X[i_lat]), 0, None))
    if ax_b.get_legend() is not None:
        ax_b.get_legend().remove()
    ax_b.set_xscale('log')
    # yellowbrick menghitung galat = prediksi - aktual: di bawah nol = api diprediksi terlalu kecil
    ax_b.set_xlabel('FRP prediksi (MW)'); ax_b.set_ylabel('galat = prediksi - aktual (MW)')
    ax_b.set_title('b  Galat besar = api besar yang terlewat')
    warna_lat, warna_uji = rp.colors['train_point'], rp.colors['test_point']
    ax_b.text(0.04, 0.97, f'latih (sampel): R² {r2_latih:.2f}'.replace('.', ','), color=warna_lat,
              transform=ax_b.transAxes, fontsize=FONT['kecil'], va='top')
    ax_b.text(0.04, 0.89, f'uji: R² {r2_uji:.2f}'.replace('.', ','), color=warna_uji,
              transform=ax_b.transAxes, fontsize=FONT['kecil'], va='top')
    for ax_h in fig1.axes:
        if ax_h not in (ax_a, ax_b, ax_c) and ax_h.get_xlabel() == 'Distribution':
            ax_h.set_xlabel('jumlah titik')

    x_lc = tabel_lc['n_latih'].values / 1000
    for kol, warna, nama in [('R2_latih', '#1f77b4', 'latih'), ('R2_validasi', '#2ca02c', 'validasi (overpass baru)')]:
        m_, s_ = tabel_lc[f'{kol}_rata'].values, tabel_lc[f'{kol}_sd'].values
        ax_c.plot(x_lc, m_, 'o-', color=warna, lw=1.5, ms=4)
        ax_c.fill_between(x_lc, m_ - s_, m_ + s_, color=warna, alpha=0.2, lw=0)
        ax_c.text(x_lc[-1] * 1.02, m_[-1], nama, color=warna, va='center', fontsize=FONT['kecil'])
    ax_c.set_xlim(0, x_lc[-1] * 1.32)
    ax_c.set_xlabel('jumlah titik latih (ribu)'); ax_c.set_ylabel('R²')
    v_ = tabel_lc['R2_validasi_rata'].values
    ax_c.set_title(f'c  Kurva validasi mulai datar: 75% → 100% data latih hanya menambah R² {v_[-1] - v_[-2]:+.3f}'.replace('.', ','))
    ax_c.spines[['top', 'right']].set_visible(False)

    # ---------- Gambar 2: early warning t+1 ----------
    fig2, axs = plt.subplots(2, 2, figsize=(7.2, 6.4))
    plt.subplots_adjust(hspace=0.45, wspace=0.5)
    cm = ConfusionMatrix(clf_thr, is_fitted=True, classes=kelas, ax=axs[0, 0])
    cm.score(X_te_ew, y_te1); cm.finalize()
    axs[0, 0].set_xlabel('prediksi'); axs[0, 0].set_ylabel('aktual')
    plt.setp(axs[0, 0].get_xticklabels(), rotation=0, ha='center')
    rec = recall_score(y_te1, pred_te)
    axs[0, 0].set_title(f'a  {rec:.0%} api besok tertangkap (ambang {thr:.2f})'.replace('.', ','))
    cr = ClassificationReport(clf_thr, is_fitted=True, classes=kelas, support=False, ax=axs[0, 1])
    cr.score(X_te_ew, y_te1); cr.finalize()
    plt.setp(axs[0, 1].get_xticklabels(), rotation=0, ha='center')
    axs[0, 1].set_title('b  Recall tinggi, precision sedang')
    prc = PrecisionRecallCurve(clf, is_fitted=True, ax=axs[1, 0], iso_f1_curves=False)
    prc.fit(X_va_ew, y_va1); prc.score(X_te_ew, y_te1); prc.finalize()
    if axs[1, 0].get_legend() is not None:
        axs[1, 0].get_legend().remove()
    ap = average_precision_score(y_te1, p_te1)
    axs[1, 0].set_title(f'c  Average precision {ap:.2f} (tebak acak = {y_te1.mean():.2f})'.replace('.', ','))
    axs[1, 0].text(0.04, 0.06, 'garis putus = average precision', transform=axs[1, 0].transAxes,
                   fontsize=FONT['kecil'], color='0.35')
    roc = ROCAUC(clf, is_fitted=True, classes=kelas, binary=True, ax=axs[1, 1])
    roc.fit(X_va_ew, y_va1); roc.score(X_te_ew, y_te1); roc.finalize()
    if axs[1, 1].get_legend() is not None:
        axs[1, 1].get_legend().remove()
    axs[1, 1].set_xlabel('rasio alarm palsu (FPR)'); axs[1, 1].set_ylabel('rasio api tertangkap (TPR)')
    axs[1, 1].set_title(f'd  ROC-AUC {roc_auc_score(y_te1, p_te1):.2f}'.replace('.', ','))

    os.makedirs('outputs', exist_ok=True)
    fig1.savefig('outputs/yb_regresi_frp.png')
    fig2.savefig('outputs/yb_early_warning.png')
    tabel_lc.to_csv('outputs/yb_learning_curve.csv', index=False)
    ringkas.to_csv('outputs/yb_ringkasan.csv', index=False)
    print('tersimpan: outputs/yb_regresi_frp.png, outputs/yb_early_warning.png, outputs/yb_learning_curve.csv, outputs/yb_ringkasan.csv')
    if kembalikan_gambar:
        return fig1, fig2
    plt.close('all')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--lc-dari-csv', action='store_true', help=f'pakai learning curve yang sudah ada di {LC_CSV}')
    main(lc_dari_csv=ap.parse_args().lc_dari_csv)
