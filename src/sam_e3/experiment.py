"""Orquesta: carga mediciones -> filtros -> (solo aquí) verdad -> métricas."""
import time
import numpy as np
from .io import load_measurements, load_truth
from .kf import kalman
from .pf import particle_filter
from .metrics import stable_mask, interval_metrics, alarm_metrics

Z975 = 1.959964
STRESS_LIM = (-50., -23.5)   # umbral ficticio de ESTRÉS (no normativo) para ejercitar alarmas, ver informe


def run_one(data_dir, scenario, seed, cfg, pf_sizes=(200, 1000), pf_seed=0, with_pf=True):
    meas = load_measurements(data_dir, scenario, seed)
    known = scenario == 'nominal'
    mode = 'known' if known else 'closed'
    res = {}
    t0 = time.perf_counter(); kf = kalman(meas, cfg, mode); res['KF'] = dict(out=kf, cost=(time.perf_counter() - t0) / len(meas['t']))
    sd = np.sqrt(kf['P'][:, 1, 1]); kf['mean'] = kf['x'][:, 1]; kf['lo'] = kf['mean'] - Z975 * sd; kf['hi'] = kf['mean'] + Z975 * sd
    if with_pf:
        for N in pf_sizes:
            t0 = time.perf_counter()
            pf = particle_filter(meas, cfg, N=N, door_mode=mode, seed=pf_seed + seed)
            res[f'PF{N}'] = dict(out=pf, cost=(time.perf_counter() - t0) / len(meas['t']))
            pf['mean'] = pf['x'][:, 1]
    tr = load_truth(data_dir, scenario, seed)           # evaluación
    return meas, tr, res


def score(meas, tr, res, cfg, alarm_lim=(-50., -15.)):
    t = tr['t']; stable = stable_mask(tr['door'], t); allm = np.ones(len(t), bool)
    rows = {}
    for name, r in res.items():
        o = r['out']
        for lab, m in (('estable', stable), ('todo', allm)):
            d = interval_metrics(o['mean'], o['lo'], o['hi'], tr['Tp'], m)
            rows[(name, lab)] = d
        rows[(name, 'alarma')] = alarm_metrics(o['lo'], o['hi'], tr['Tp'], t, alarm_lim)
        rows[(name, 'alarma_estres')] = alarm_metrics(o['lo'], o['hi'], tr['Tp'], t, STRESS_LIM)
        rows[(name, 'cost')] = r['cost']; rows[(name, 'nfail')] = o['nfail'] + o.get('nfallback', 0)
    # ingenuo: lectura individual de aire (RTD) como Tp
    z = meas['z'][:, 0].copy(); ok = ~np.isnan(z); sig = np.sqrt(cfg['R_diag'][0])
    lo = z - Z975 * sig; hi = z + Z975 * sig
    for lab, m in (('estable', stable), ('todo', allm)):
        mm = m & ok
        rows[('Aire RTD', lab)] = interval_metrics(z, lo, hi, tr['Tp'], mm)
    return rows
