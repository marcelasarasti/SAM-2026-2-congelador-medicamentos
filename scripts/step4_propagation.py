"""Paso 4: Σy ≈ J Σθ J^T (local) vs Monte Carlo de la cadena completa en condición estable (T=-25 °C, sin calibrar)."""
import sys, json
sys.path.insert(0, 'src')
import numpy as np
out = {}; T0 = -25.; VR = 3.3; NB = 65535
def f_rtd(th, T=T0):            # th = [R0, alpha, bias, v, e_adc(cuentas)]
    R0, al, b, v, e = th; R = R0 * (1 + al * (T + b + v)); n = NB * R / (100 + R) + e; r = n / NB
    Rr = 100 * r / (1 - r); return (Rr / 100 - 1) / .00385
def f_ntc(th, T=T0):            # th = [R25, beta, bias, v, e_adc]
    R25, be, b, v, e = th; R = R25 * np.exp(be * (1 / (T + b + v + 273.15) - 1 / 298.15)); n = NB * R / (1e5 + R) + e; r = n / NB
    Rr = 1e5 * r / (1 - r); return 1 / (1 / 298.15 + np.log(Rr / 1e4) / 3950) - 273.15
def f_wall(th, T=-20.45):       # th = [bias, v]
    return T + th[0] + th[1]
nom = {'rtd': [100., .00385, 0., 0., 0.], 'ntc': [1e4, 3950., 0., 0., 0.], 'wall': [0., 0.]}
def var_theta(kind, k=1.):
    if kind == 'rtd': tol = [.001 * 100, .005 * .00385, .3, None, None]; sd_noise = .15
    if kind == 'ntc': tol = [.001 * 1e4, .005 * 3950, .3, None, None]; sd_noise = .35
    if kind == 'wall': return np.array([(.3 * k) ** 2 / 3, .2 ** 2])
    v = [(t * k) ** 2 / 3 for t in tol[:3]] + [sd_noise ** 2, 1. / 12]   # uniforme ±a -> a²/3; cuantización ±½ cuenta -> 1/12
    return np.array(v)
def jac(f, th0, h_rel=1e-6):
    th0 = np.array(th0, float); J = np.zeros(len(th0)); f0 = f(th0)
    for i in range(len(th0)):
        h = max(abs(th0[i]), 1.) * 1e-6 if th0[i] != 0 else 1e-6
        a = th0.copy(); b = th0.copy(); a[i] += h; b[i] -= h; J[i] = (f(a) - f(b)) / (2 * h)
    return J
def draw(kind, n, rng, k=1.):
    if kind == 'rtd': return np.stack([100 * (1 + rng.uniform(-.001 * k, .001 * k, n)), .00385 * (1 + rng.uniform(-.005 * k, .005 * k, n)), rng.uniform(-.3 * k, .3 * k, n), rng.normal(0, .15, n), np.zeros(n)], 1)
    if kind == 'ntc': return np.stack([1e4 * (1 + rng.uniform(-.001 * k, .001 * k, n)), 3950 * (1 + rng.uniform(-.005 * k, .005 * k, n)), rng.uniform(-.3 * k, .3 * k, n), rng.normal(0, .35, n), np.zeros(n)], 1)
    return np.stack([rng.uniform(-.3 * k, .3 * k, n), rng.normal(0, .2, n)], 1)
def mc(kind, k, n=400000, seed=0):
    global T0
    """Cadena completa con redondeo del ADC real (no el término lineal 1/12)."""
    rng = np.random.default_rng(seed); th = draw(kind, n, rng, k)
    if kind == 'wall': return f_wall(th.T) - (-20.45)
    if kind == 'rtd':
        R = th[:, 0] * (1 + th[:, 1] * (T0 + th[:, 2] + th[:, 3])); r = np.clip(np.round(NB * R / (100 + R)), 0, NB) / NB; Rr = 100 * r / (1 - r)
        return (Rr / 100 - 1) / .00385 - T0
    R = th[:, 0] * np.exp(th[:, 1] * (1 / (T0 + th[:, 2] + th[:, 3] + 273.15) - 1 / 298.15)); r = np.clip(np.round(NB * R / (1e5 + R)), 0, NB) / NB; Rr = 1e5 * r / (1 - r)
    return 1 / (1 / 298.15 + np.log(Rr / 1e4) / 3950) - 273.15 - T0
tab = {}
for kind, f in (('rtd', f_rtd), ('ntc', f_ntc), ('wall', f_wall)):
    J = jac(f, nom[kind]); S = var_theta(kind, 1.); var_a = float((J ** 2 * S).sum())
    e = mc(kind, 1.); tab[kind] = dict(J=[float(x) for x in J], contrib_var=[float(x) for x in J ** 2 * S], sd_analitica=float(np.sqrt(var_a)), sd_mc=float(e.std()),
                                       media_mc=float(e.mean()), dif_rel_sd_pct=float(100 * (np.sqrt(var_a) / e.std() - 1)),
                                       ancho95_analitico=float(2 * 1.96 * np.sqrt(var_a)), ancho95_mc=float(np.percentile(e, 97.5) - np.percentile(e, 2.5)))
out['tabla'] = tab
# Régimen de validez: se multiplican las tolerancias sistemáticas (R0/R25, α/β, sesgo) por k, el ruido no cambia
reg = {}
for kind, f in (('rtd', f_rtd), ('ntc', f_ntc)):
    reg[kind] = []
    for k in (1, 5, 10, 20, 40):
        J = jac(f, nom[kind]); var_a = float((J ** 2 * var_theta(kind, k)).sum()); e = mc(kind, k, n=200000, seed=1)
        reg[kind].append(dict(k=k, sd_analitica=float(np.sqrt(var_a)), sd_mc=float(e.std()), dif_pct=float(100 * (np.sqrt(var_a) / e.std() - 1)), sesgo_mc=float(e.mean()),
                              tol_alpha_pct=float(.5 * k)))
out['regimen'] = reg

# Validez frente a la temperatura de operación: Jacobiana local en cada T vs la Jacobiana fijada en -25 °C, y MC a esa T
vt = {}
for kind, f in (('rtd', f_rtd), ('ntc', f_ntc)):
    vt[kind] = []
    J25 = jac(lambda th: f(th, -25.), nom[kind]); sd25 = float(np.sqrt((J25 ** 2 * var_theta(kind, 1.)).sum()))
    for T in (-40., -30., -25., -20., -10.):
        J = jac(lambda th, T=T: f(th, T), nom[kind]); sd_loc = float(np.sqrt((J ** 2 * var_theta(kind, 1.)).sum()))
        T0 = T; e = mc(kind, 1., n=200000, seed=3)
        vt[kind].append(dict(T=T, sd_local=sd_loc, sd_J_fija_m25=sd25, sd_mc=float(e.std())))
out['vs_temperatura'] = vt
json.dump(out, open('results/step4_propagation.json', 'w'), indent=1); print(json.dumps(out, indent=1))
