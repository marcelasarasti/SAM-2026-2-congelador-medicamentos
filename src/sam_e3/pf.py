"""Filtro de partículas bootstrap: mismo modelo, mismas mediciones, misma Q, R, x0, P0 que el KF."""
import numpy as np
from .model import H, discretize


def wquantile(v, w, qs):
    i = np.argsort(v); v, w = v[i], w[i]
    c = np.cumsum(w) - 0.5 * w; c /= w.sum()
    return np.interp(qs, c, v)


def systematic_resample(w, rng):
    N = len(w); pos = (rng.random() + np.arange(N)) / N
    cs = np.cumsum(w); cs[-1] = 1.0
    return np.searchsorted(cs, pos)


def particle_filter(meas, cfg, N=1000, door_mode='known', seed=0):
    rng = np.random.default_rng(seed)
    t, q, te, z = meas['t'], meas['q'], meas['te'], meas['z']
    n = len(t); dt = float(t[1] - t[0])
    Fc, Bc = discretize(0., dt); Fo, Bo = discretize(1., dt)
    Qd = np.array(cfg['Q_diag'] if door_mode == 'known' else cfg['Q_diag_hidden'])
    sq = np.sqrt(Qd); Rd = np.array(cfg['R_diag']); P0 = np.array(cfg['P0_diag'])
    X = np.array(cfg['x0']) + rng.standard_normal((N, 3)) * np.sqrt(P0)
    logw = np.full(N, -np.log(N))
    mean = np.zeros((n, 3)); lo = np.zeros(n); hi = np.zeros(n); sd_p = np.zeros(n)
    neff = np.zeros(n); resamp = np.zeros(n, bool); nfail = 0; nfallback = 0; ncov = np.zeros((n, 3, 3))
    for k in range(n):
        if k > 0:
            d = meas['door'][k - 1] if door_mode == 'known' else 0.
            F, B = (Fo, Bo) if d == 1. else (Fc, Bc)
            X = X @ F.T + B @ np.array([q[k - 1], te[k - 1]]) + rng.standard_normal((N, 3)) * sq
        ok = ~np.isnan(z[k])
        if ok.any():
            r = z[k, ok] - X @ H[ok].T                        # (N, m)
            ll = -0.5 * np.sum(r ** 2 / Rd[ok] + np.log(2 * np.pi * Rd[ok]), axis=1)
            lw = logw + ll
            m = lw.max()
            if not np.isfinite(m):                            # verosimilitudes nulas / NaN -> reinicio uniforme
                nfallback += 1; lw = np.full(N, -np.log(N))
            else:
                lw = lw - m                                   # resta del máximo (estabilidad numérica)
            w = np.exp(lw); s = w.sum(); w /= s
            logw = np.log(np.maximum(w, 1e-300))
        else:
            w = np.exp(logw - logw.max()); w /= w.sum()       # sin datos: conservar pesos
        neff[k] = 1.0 / np.sum(w ** 2)
        mean[k] = w @ X
        c = X - mean[k]; ncov[k] = (c * w[:, None]).T @ c
        qq = wquantile(X[:, 1], w, [0.025, 0.975]); lo[k], hi[k] = qq
        if not np.isfinite(mean[k]).all(): nfail += 1
        if ok.any() and neff[k] < N / 2:                      # remuestreo sistemático tras estimar
            idx = systematic_resample(w, rng); X = X[idx]; logw = np.full(N, -np.log(N)); resamp[k] = True
        else:
            logw = np.log(np.maximum(w, 1e-300))
    return dict(x=mean, lo=lo, hi=hi, neff=neff, resampled=resamp, nfail=nfail, nfallback=nfallback, P=ncov)
