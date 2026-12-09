"""Filtro de Kalman lineal con forma de Joseph; resuelve sistemas con `solve` (sin invertir S)."""
import numpy as np
from .model import H, X0_NOM, discretize


def kalman(meas, cfg, door_mode='auto'):
    """Devuelve dict con x+ (n,3), P+ (n,3,3), innovaciones, S, mask de canales.
    door_mode: 'known' usa meas['door']; 'closed' usa siempre modo cerrado nominal."""
    t, q, te, z = meas['t'], meas['q'], meas['te'], meas['z']
    n = len(t); dt = float(t[1] - t[0])
    Fc, Bc = discretize(0., dt); Fo, Bo = discretize(1., dt)
    Q = np.diag(cfg['Q_diag']) if door_mode == 'known' else np.diag(cfg['Q_diag_hidden'])
    Rfull = np.diag(cfg['R_diag'])
    x = np.array(cfg['x0'], float); P = np.diag(cfg['P0_diag']).astype(float)
    X = np.zeros((n, 3)); PP = np.zeros((n, 3, 3)); NIS = np.full(n, np.nan)
    INN = np.full((n, 3), np.nan); SD = np.full((n, 3), np.nan); nfail = 0
    X[0] = x; PP[0] = P  # k=0: estado inicial conocido; primera medición se asimila abajo
    for k in range(n):
        if k > 0:
            d = meas['door'][k - 1] if door_mode == 'known' else 0.
            F, B = (Fo, Bo) if d == 1. else (Fc, Bc)
            x = F @ x + B @ np.array([q[k - 1], te[k - 1]])
            P = F @ P @ F.T + Q
        ok = ~np.isnan(z[k])
        if ok.any():
            Hk = H[ok]; Rk = Rfull[np.ix_(ok, ok)]
            e = z[k, ok] - Hk @ x; S = Hk @ P @ Hk.T + Rk
            try:
                SinvHP = np.linalg.solve(S, Hk @ P)      # S^{-1} H P ; K = (SinvHP)^T
                K = SinvHP.T
                NIS[k] = e @ np.linalg.solve(S, e)
            except np.linalg.LinAlgError:
                nfail += 1; K = np.zeros((3, ok.sum()))
            x = x + K @ e
            IKH = np.eye(3) - K @ Hk
            P = IKH @ P @ IKH.T + K @ Rk @ K.T
            INN[k, ok] = e; SD[k, ok] = np.sqrt(np.diag(S))
        if not (np.isfinite(x).all() and np.isfinite(P).all()):
            nfail += 1
        X[k] = x; PP[k] = P
    return dict(x=X, P=PP, nis=NIS, inn=INN, innsd=SD, nfail=nfail)
