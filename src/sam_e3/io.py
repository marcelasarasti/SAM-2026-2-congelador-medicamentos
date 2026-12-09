"""Lectura de CSV. SEPARACIÓN: `load_measurements` es lo único que ven los estimadores;
`load_truth` solo lo usa evaluate/metrics (Tp verdadero y puerta real jamás entran a un filtro)."""
import csv
from pathlib import Path
import numpy as np

SCEN = ['nominal', 'puerta_oculta', 'perdida', 'falla']


def _f(s):
    return np.nan if s == '' else float(s)


def load_measurements(data_dir, scenario, seed):
    with open(Path(data_dir) / f'{scenario}_{seed}_mediciones.csv') as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([_f(r['t_s']) for r in rows]); q = np.array([_f(r['q_frio_W']) for r in rows])
    te = np.array([_f(r['T_amb_C']) for r in rows])
    z = np.array([[_f(r['T_RTD_C']), _f(r['T_NTC_C']), _f(r['T_pared_C'])] for r in rows])
    door = np.array([_f(r['puerta_conocida']) for r in rows])   # NaN si la puerta está oculta
    return dict(t=t, q=q, te=te, z=z, door=door)


def load_truth(data_dir, scenario, seed):
    with open(Path(data_dir) / f'{scenario}_{seed}_verdad.csv') as fh:
        rows = list(csv.DictReader(fh))
    a = np.array([[float(r[k]) for k in ('t_s', 'T_aire_C', 'T_producto_C', 'T_pared_C', 'puerta_real')] for r in rows])
    return dict(t=a[:, 0], Ta=a[:, 1], Tp=a[:, 2], Tw=a[:, 3], door=a[:, 4])
