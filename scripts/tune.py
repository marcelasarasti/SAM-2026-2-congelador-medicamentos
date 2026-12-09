"""Sintonía de Q SOLO con semillas de desarrollo 101-105 (KF; el PF hereda exactamente la misma Q, R, P0, x0).
Criterio: menor ancho medio con cobertura estable agrupada >= 0.95 (promedio de las 5 semillas)."""
import sys, json, itertools
sys.path.insert(0, 'src')
import numpy as np
from sam_e3.io import load_measurements, load_truth
from sam_e3.kf import kalman
from sam_e3.metrics import stable_mask, interval_metrics
cfg = json.load(open('configs/config.json')); DEV = range(101, 106)
cache = {}
def get(sc, s):
    if (sc, s) not in cache:
        cache[(sc, s)] = (load_measurements('data', sc, s), load_truth('data', sc, s))
    return cache[(sc, s)]
def evaluate(q, sc, mode):
    c = dict(cfg); 
    if mode == 'known': c['Q_diag'] = q
    else: c['Q_diag_hidden'] = q
    cov, wid, rm = [], [], []
    for s in DEV:
        m, tr = get(sc, s); kf = kalman(m, c, mode); sd = np.sqrt(kf['P'][:, 1, 1])
        d = interval_metrics(kf['x'][:, 1], kf['x'][:, 1] - 1.96 * sd, kf['x'][:, 1] + 1.96 * sd, tr['Tp'], stable_mask(tr['door'], tr['t']))
        cov.append(d['cover']); wid.append(d['width']); rm.append(d['rmse'])
    return np.mean(cov), np.mean(wid), np.mean(rm)
grid_qa = [0.01, 0.02, 0.03, 0.05, 0.1]; grid_qp = [1e-6, 2e-6, 3e-6, 5e-6, 1e-5, 2e-5]; grid_qw = [1e-5, 1e-4]
rows = []
for mode, scs in (('known', ['nominal']), ('closed', ['puerta_oculta', 'perdida', 'falla'])):
    best = None
    for qa, qp, qw in itertools.product(grid_qa, grid_qp, grid_qw):
        r = [evaluate([qa, qp, qw], sc, mode) for sc in scs]
        cov = np.mean([x[0] for x in r]); wid = np.mean([x[1] for x in r]); rm = np.mean([x[2] for x in r])
        rows.append((mode, qa, qp, qw, cov, wid, rm))
        if cov >= 0.95 and (best is None or wid < best[5]): best = (mode, qa, qp, qw, cov, wid, rm)
    print('MEJOR', mode, best)
import csv
with open('results/tuning_dev.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['modo', 'qa', 'qp', 'qw', 'cobertura_estable', 'ancho', 'rmse']); w.writerows(rows)
