"""Figuras y diagnósticos (semilla 201 de prueba para las figuras; diagnósticos agregados en 201-205)."""
import sys, json, pickle
sys.path.insert(0, 'src')
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import chi2
from sam_e3.experiment import run_one
from sam_e3.io import SCEN
plt.rcParams.update({'font.size': 8.5, 'axes.grid': True, 'grid.alpha': .25, 'axes.spines.top': False, 'axes.spines.right': False})
cfg = json.load(open('configs/config.json'))
C = {'truth': '#222222', 'KF': '#1f77b4', 'PF': '#d95f02', 'air': '#999999'}
keep = pickle.load(open('results/keep_test.pkl', 'rb'))
names = {'nominal': 'Nominal (puerta conocida)', 'puerta_oculta': 'Puerta oculta', 'perdida': 'Pérdida de datos 10 min (h 6)', 'falla': 'Falla de refrigeración 2 h (h 4)'}
fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.5), sharex=True, sharey=True)
for a, sc in zip(ax.ravel(), SCEN):
    meas, tr, res = keep[sc]; h = tr['t'] / 3600
    kf, pf = res['KF']['out'], res['PF1000']['out']
    a.plot(h, meas['z'][:, 0], color=C['air'], lw=.3, alpha=.35)
    a.fill_between(h, kf['lo'], kf['hi'], color=C['KF'], alpha=.35, lw=0)
    a.fill_between(h, pf['lo'], pf['hi'], color=C['PF'], alpha=.55, lw=0)
    a.plot(h, tr['Tp'], color=C['truth'], lw=1.3)
    if sc == 'perdida': a.axvspan(6, 6 + 10 / 60, color='r', alpha=.25, lw=0)
    if sc == 'falla': a.axvspan(4, 6, color='r', alpha=.08, lw=0)
    a.set_title(names[sc], fontsize=9); a.set_ylim(-26.3, -22.5)
    if sc in ('nominal', 'puerta_oculta'): pass
    if sc in ('nominal', 'perdida'): a.set_ylabel('$T$ (°C)')
    if sc in ('perdida', 'falla'): a.set_xlabel('t (h)')
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
hd = [Line2D([0], [0], color=C['truth'], lw=1.3), Patch(color=C['KF'], alpha=.45), Patch(color=C['PF'], alpha=.65), Line2D([0], [0], color=C['air'], lw=.8)]
fig.legend(hd, ['$T_p$ verdadera', 'KF, IC 95 %', 'PF 1000, IC 95 %', 'lectura RTD del aire'], loc='upper center', ncol=4, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig('results/figs/fig_tp.pdf'); plt.close(fig)

# Diagnósticos: KF (innovaciones, sd de Tp, NIS) y PF (Neff, remuestreos)
meas, tr, res = keep['nominal']; h = tr['t'] / 3600; kf = res['KF']['out']
fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.2))
z = kf['inn'][:, 0] / kf['innsd'][:, 0]
ax[0].plot(h, z, lw=.3, color=C['KF']); ax[0].axhline(1.96, c='k', lw=.5); ax[0].axhline(-1.96, c='k', lw=.5); ax[0].set_title('KF: innovación RTD norm.', fontsize=8); ax[0].set_xlabel('t (h)')
for j, (lab, ls) in enumerate((('$T_a$', 0), ('$T_p$', 1), ('$T_w$', 2))):
    ax[1].semilogy(h, np.sqrt(kf['P'][:, j, j]), label=lab, lw=.8)
ax[1].set_title('KF: $\\sqrt{P^+_{jj}}$ (°C)'); ax[1].legend(frameon=False, fontsize=7, loc='center right'); ax[1].set_xlabel('t (h)')
for N, c in (('PF200', '#e6ab02'), ('PF1000', C['PF'])):
    o = res[N]['out']; ax[2].plot(h, o['neff'] / int(N[2:]), lw=.35, color=c, label=f'{N[2:]} part.')
ax[2].axhline(.5, c='k', lw=.5, ls='--'); ax[2].set_title('PF: $N_{ef}/N$'); ax[2].set_ylim(0.1,1.0); ax[2].set_xlabel('t (h)')
for N, c in (('PF200', '#e6ab02'), ('PF1000', C['PF'])):
    o = res[N]['out']; ax[3].plot(h, np.cumsum(o['resampled']), color=c, lw=.8, label=N)
ax[3].set_title('PF: remuestreos'); ax[3].legend(frameon=False, fontsize=7, loc='upper left'); ax[3].set_xlabel('t (h)')
fig.tight_layout(w_pad=1.2); fig.savefig('results/figs/fig_diag.pdf'); plt.close(fig)

# Diagnósticos numéricos agregados (semillas de prueba 201-205)
out = {}
for sc in SCEN:
    nis, ac, ratio, dkf = [], [], [], []
    nrs = {200: [], 1000: []}; nef = {200: [], 1000: []}
    for s in range(201, 206):
        meas, tr, res = run_one('data', sc, s, cfg)
        kf = res['KF']['out']; m = ~np.isnan(kf['nis']); nis.append((kf['nis'][m].mean(), m.sum()))
        zz = kf['inn'][:, 0] / kf['innsd'][:, 0]; a_, b_ = zz[:-1], zz[1:]; ok = ~np.isnan(a_) & ~np.isnan(b_)
        ac.append(np.corrcoef(a_[ok], b_[ok])[0, 1])
        for N in (200, 1000):
            o = res[f'PF{N}']['out']; nrs[N].append(o['resampled'].sum()); nef[N].append(np.mean(o['neff']) / N)
            dkf.append((N, np.sqrt(np.mean((o['mean'] - kf['mean']) ** 2))))
            if N == 1000: ratio.append(np.mean((o['hi'] - o['lo'])) / np.mean(kf['hi'] - kf['lo']))
    out[sc] = dict(nis_mean=float(np.mean([a for a, _ in nis])), lag1=float(np.mean(ac)),
                   resamples={N: float(np.mean(v)) for N, v in nrs.items()}, neff_frac={N: float(np.mean(v)) for N, v in nef.items()},
                   rmse_pf_kf={N: float(np.mean([d for n_, d in dkf if n_ == N])) for N in (200, 1000)}, width_ratio_pf1000_kf=float(np.mean(ratio)))
json.dump(out, open('results/diagnosticos.json', 'w'), indent=1); print(json.dumps(out, indent=1))
