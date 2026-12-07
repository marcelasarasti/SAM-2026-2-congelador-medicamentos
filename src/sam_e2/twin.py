"""Gemelo digital (separata, secciones 1-2). Vectorizado sobre M realizaciones.
Estados x=[Ta,Tp,Tw], entradas u=[qc,Te]. Discretización exacta por modo de puerta (Van Loan, sin invertir A)
o RK4 para comprobación. Termostato ideal: ON si Ta>=-24, OFF si Ta<=-26, histéresis entre umbrales."""
import numpy as np
from scipy.linalg import expm

NOM = dict(Ca=6000., Cp=60000., Cw=30000., Gaw=8., Gap=3., Gwe=0.8, Gs=0.15, Gd=12.)
X0 = np.array([-25., -25., -20.45]); Q_ON = 250.; T_ON, T_OFF = -24., -26.
H12 = 12 * 3600.


def sample_realizations(seed, M, hours=12.):
    """Una realización = todo lo que se sortea UNA vez por trayectoria (separata, sección 3) + aperturas.
    El ruido por muestra se genera aparte (chain.py) con otro flujo de semillas."""
    rng = np.random.default_rng(seed)
    u = lambda lo, hi, shape=(M,): rng.uniform(lo, hi, shape)
    R = {k: v * u(.9, 1.1) for k, v in NOM.items()}           # C y G: ±10 %
    R['Te'] = u(23., 27.)
    R['bias'] = u(-.3, .3, (M, 3))                              # sesgo por canal [RTD, NTC, pared]
    R['R0'] = 100. * u(.999, 1.001); R['alpha'] = .00385 * u(.995, 1.005)
    R['R25'] = 1e4 * u(.999, 1.001); R['beta'] = 3950. * u(.995, 1.005)
    doors = []
    for m in range(M):
        t = rng.exponential(3600 / .5); lst = []
        while t < hours * 3600:
            end = t + rng.uniform(20, 90); lst.append((t, end)); t = end + rng.exponential(3600 / .5)
        doors.append(lst)
    R['doors'] = doors; R['M'] = M; R['seed'] = seed
    return R


def nominal_realization():
    R = {k: np.array([v]) for k, v in NOM.items()}
    R.update(Te=np.array([25.]), bias=np.zeros((1, 3)), R0=np.array([100.]), alpha=np.array([.00385]),
             R25=np.array([1e4]), beta=np.array([3950.]), doors=[[]], M=1, seed=0)
    return R


def mats(R, d, Gs_scale=1.0):
    """A(d), B(d) por realización: (M,3,3), (M,3,2)."""
    M = R['M']; g = R['Gs'] * Gs_scale + R['Gd'] * d
    Ca, Cp, Cw, Gaw, Gap, Gwe = (R[k] for k in ('Ca', 'Cp', 'Cw', 'Gaw', 'Gap', 'Gwe'))
    A = np.zeros((M, 3, 3)); B = np.zeros((M, 3, 2))
    A[:, 0, 0] = -(Gaw + Gap + g) / Ca; A[:, 0, 1] = Gap / Ca; A[:, 0, 2] = Gaw / Ca
    A[:, 1, 0] = Gap / Cp; A[:, 1, 1] = -Gap / Cp
    A[:, 2, 0] = Gaw / Cw; A[:, 2, 2] = -(Gwe + Gaw) / Cw
    B[:, 0, 0] = -1. / Ca; B[:, 0, 1] = g / Ca; B[:, 2, 1] = Gwe / Cw
    return A, B


def discretize(R, d, dt, Gs_scale=1.0):
    A, B = mats(R, d, Gs_scale); M = R['M']
    Mx = np.zeros((M, 5, 5)); Mx[:, :3, :3] = A; Mx[:, :3, 3:] = B
    E = expm(Mx * dt)
    return E[:, :3, :3], E[:, :3, 3:]


def door_grid(R, dt, n, manual=None):
    D = np.zeros((n, R['M']), bool)
    for m, lst in enumerate(R['doors']):
        for a, b in lst:
            D[int(np.ceil(a / dt)):int(np.ceil(b / dt)), m] = True
    if manual is not None:                                      # lista de (inicio,fin) en s para todas
        for a, b in manual: D[int(np.ceil(a / dt)):int(np.ceil(b / dt)), :] = True
    return D


def simulate(R, dt=1., hours=12., rec=10., fail=None, q_override=None, Gs_scale=1.0, x0=None,
             manual=None, no_random_doors=False, method='exact', on0=False, q_fun=None):
    """Devuelve dict t (K,), x (K,M,3), q (K,M), door (K,M). fail=(t0,t1) anula qc."""
    M = R['M']; n = int(round(hours * 3600 / dt)); every = int(round(rec / dt))
    R_ = dict(R)
    if no_random_doors: R_['doors'] = [[] for _ in range(M)]
    D = door_grid(R_, dt, n, manual)
    F0, B0 = discretize(R, 0., dt, Gs_scale); F1, B1 = discretize(R, 1., dt, Gs_scale)
    x = np.tile(X0 if x0 is None else np.asarray(x0, float), (M, 1)); on = np.full(M, on0)
    K = n // every + 1; X = np.zeros((K, M, 3)); Qh = np.zeros((K, M)); Dh = np.zeros((K, M), bool)
    for k in range(n + 1):
        t = k * dt
        on = np.where(x[:, 0] >= T_ON, True, np.where(x[:, 0] <= T_OFF, False, on))
        q = np.where(on, Q_ON, 0.) if q_override is None else np.full(M, q_override, float)
        if q_fun is not None: q = np.full(M, q_fun(t), float)
        if fail is not None and fail[0] <= t < fail[1]: q = np.zeros(M)
        if k % every == 0:
            i = k // every; X[i] = x; Qh[i] = q; Dh[i] = D[min(k, n - 1)]
        if k == n: break
        d = D[k]; u = np.stack([q, R['Te']], axis=1)
        if method == 'exact':
            x0_ = np.einsum('mij,mj->mi', F0, x) + np.einsum('mij,mj->mi', B0, u)
            x1_ = np.einsum('mij,mj->mi', F1, x) + np.einsum('mij,mj->mi', B1, u)
            x = np.where(d[:, None], x1_, x0_)
        else:                                                   # RK4 con el modo de puerta fijo en el paso
            A0, Bc0 = mats(R, 0., Gs_scale); A1, Bc1 = mats(R, 1., Gs_scale)
            A = np.where(d[:, None, None], A1, A0); Bm = np.where(d[:, None, None], Bc1, Bc0)
            f = lambda y: np.einsum('mij,mj->mi', A, y) + np.einsum('mij,mj->mi', Bm, u)
            k1 = f(x); k2 = f(x + dt * k1 / 2); k3 = f(x + dt * k2 / 2); k4 = f(x + dt * k3)
            x = x + dt * k1 if method == 'euler' else x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return dict(t=np.arange(K) * rec, x=X, q=Qh, door=Dh)
