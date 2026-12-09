"""Evaluación (usa la verdad). Intervalos, cobertura, estabilidad y clasificación de alarma."""
import numpy as np

LIM = (-50., -15.)


def stable_mask(door_true, t, minutes=10):
    """Operación estable: puerta cerrada durante al menos `minutes` min consecutivos (incluye el arranque)."""
    dt = t[1] - t[0]; need = int(round(minutes * 60 / dt)); m = np.zeros(len(t), bool); run = need
    for k in range(len(t)):
        run = 0 if door_true[k] == 1 else run + 1
        m[k] = run >= need
    return m


def interval_metrics(est, lo, hi, truth, mask):
    e = (est - truth)[mask]
    w = (hi - lo)[mask]; cov = ((lo <= truth) & (truth <= hi))[mask]
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(np.mean(e)), width=float(np.mean(w)),
                cover=float(np.mean(cov)), meets=float(np.mean(w <= 2.0)), n=int(mask.sum()))


def classify(lo, hi, lim=LIM):
    """0 dentro, 1 fuera confirmado, 2 indeterminado."""
    c = np.full(len(lo), 2, int)
    c[(lo >= lim[0]) & (hi <= lim[1])] = 0
    c[(hi < lim[0]) | (lo > lim[1])] = 1
    return c


def alarm_metrics(lo, hi, tp_true, t, lim=LIM):
    """Con verdad: dentro / fuera. Falsa alarma = 'fuera confirmado' con verdad dentro (o 'indeterminado'
    contado aparte); omisión = verdad fuera y estimador 'dentro'; demora = primera muestra 'fuera/indeterminado'
    menos primera muestra con verdad fuera."""
    c = classify(lo, hi, lim)
    out_true = (tp_true < lim[0]) | (tp_true > lim[1])
    fa = int(np.sum((c == 1) & ~out_true)); ind = int(np.sum((c == 2) & ~out_true))
    om = int(np.sum((c == 0) & out_true))
    delay = np.nan
    if out_true.any():
        k0 = np.argmax(out_true); alarm = np.where((c != 0) & (np.arange(len(c)) >= k0))[0]
        delay = float(t[alarm[0]] - t[k0]) if len(alarm) else np.inf
    return dict(false_alarms=fa, indeterminate=ind, omissions=om, delay=delay, truth_out=int(out_true.sum()))
