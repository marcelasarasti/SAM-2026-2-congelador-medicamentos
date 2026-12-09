"""Pruebas de los filtros: cada paso por separado y la consistencia KF-PF en el caso lineal gaussiano."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from sam_e3.model import discretize, simulate_model, H
from sam_e3.kf import kalman
from sam_e3.pf import particle_filter, systematic_resample

CFG = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'configs', 'config.json')))


def synth(n=240, dt=10., seed=3, q0=60.):
    rng = np.random.default_rng(seed)
    q = np.full(n, q0); te = np.full(n, 25.); door = np.zeros(n)
    x = simulate_model(CFG['x0'], q, 25., door, dt)
    z = x @ H.T + rng.standard_normal((len(x), 3)) * np.sqrt(CFG['R_diag'])
    return dict(t=np.arange(len(x)) * dt, q=np.r_[q, q[-1]][:len(x)], te=np.r_[te, te[-1]][:len(x)], z=z, door=np.zeros(len(x))), x


def test_kf_un_paso_coincide_con_formulas():
    meas, _ = synth(n=3); meas['z'] = meas['z'][:2]; meas['t'] = meas['t'][:2]; meas['q'] = meas['q'][:2]; meas['te'] = meas['te'][:2]; meas['door'] = meas['door'][:2]
    out = kalman(meas, CFG, 'known')
    F, B = discretize(0., 10.)
    P0 = np.diag(CFG['P0_diag']); R = np.diag(CFG['R_diag']); Q = np.diag(CFG['Q_diag'])
    # k=0: se asimila z_0 con x0, P0
    S = H @ P0 @ H.T + R; K = P0 @ H.T @ np.linalg.inv(S); x0 = np.array(CFG['x0']) + K @ (meas['z'][0] - H @ np.array(CFG['x0']))
    P0p = (np.eye(3) - K @ H) @ P0
    assert np.allclose(out['x'][0], x0) and np.allclose(out['P'][0], P0p)
    xm = F @ x0 + B @ np.array([meas['q'][0], meas['te'][0]]); Pm = F @ P0p @ F.T + Q
    S = H @ Pm @ H.T + R; K = Pm @ H.T @ np.linalg.inv(S); x1 = xm + K @ (meas['z'][1] - H @ xm)
    assert np.allclose(out['x'][1], x1, atol=1e-10)


def test_joseph_simetrica_y_definida_positiva():
    meas, _ = synth()
    P = kalman(meas, CFG, 'known')['P']
    assert np.allclose(P, np.swapaxes(P, 1, 2), atol=1e-12)
    assert (np.linalg.eigvalsh(P) > -1e-12).all()


def test_sin_mediciones_solo_predice():
    meas, x = synth(n=60); meas['z'] = np.full_like(meas['z'], np.nan)
    out = kalman(meas, CFG, 'known')
    ref = simulate_model(CFG['x0'], meas['q'][:-1], 25., meas['door'][:-1], 10.)
    assert np.allclose(out['x'], ref, atol=1e-9) and out['nfail'] == 0
    assert (np.diff(out['P'][:, 0, 0]) >= -1e-12).all()      # la covarianza no disminuye sin datos


def test_canal_faltante_omite_su_fila():
    meas, _ = synth(n=40); z = meas['z'].copy(); z[:, 1] = np.nan; meas['z'] = z
    a = kalman(meas, CFG, 'known')
    cfg2 = dict(CFG); cfg2['R_diag'] = [CFG['R_diag'][0], 1e12, CFG['R_diag'][2]]
    meas2 = dict(meas); meas2['z'] = np.where(np.isnan(z), 0., z)
    b = kalman(meas2, cfg2, 'known')                          # canal con varianza enorme ≈ canal ausente
    assert np.allclose(a['x'], b['x'], atol=1e-4)


def test_pf_log_pesos_estable_con_medicion_lejana():
    meas, _ = synth(n=30); meas['z'] = meas['z'] + 1e4
    out = particle_filter(meas, CFG, N=200, door_mode='known', seed=1)
    assert np.isfinite(out['x']).all() and out['nfail'] == 0


def test_remuestreo_sistematico_respeta_pesos():
    rng = np.random.default_rng(0); w = rng.random(500); w /= w.sum()
    idx = systematic_resample(w, rng); c = np.bincount(idx, minlength=len(w))
    assert c.sum() == len(w) and np.all(np.abs(c - len(w) * w) < 1.0 + 1e-9)   # propiedad de la sistemática


def test_pf_sin_datos_conserva_pesos_y_no_remuestrea():
    meas, _ = synth(n=40); meas['z'] = np.full_like(meas['z'], np.nan)
    out = particle_filter(meas, CFG, N=300, door_mode='known', seed=2)
    assert not out['resampled'].any() and np.allclose(out['neff'], 300)


def test_pf_cercano_al_kf_en_caso_lineal_gaussiano():
    meas, _ = synth(n=240)
    kf = kalman(meas, CFG, 'known')['x'][:, 1]
    pf = particle_filter(meas, CFG, N=20000, door_mode='known', seed=5)['x'][:, 1]
    assert np.sqrt(np.mean((kf - pf) ** 2)) < 0.05
