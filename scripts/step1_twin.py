"""Pasos 1-2: gemelo sin sensores, pruebas físicas, paso 1 s vs 0,5 s, puerta manual y aleatoria."""
import sys, json
sys.path.insert(0, 'src')
import numpy as np
from sam_e2.twin import *
R = nominal_realization(); out = {}
# 1) balance: equilibrio con todo igual al ambiente y qc=0
s = simulate(R, hours=2, x0=[25, 25, 25], q_override=0., no_random_doors=True); out['equilibrio_maxdev'] = float(np.abs(s['x'] - 25).max())
# 2) calentamiento sin extracción / enfriamiento con extracción continua / retardo del producto
off = simulate(R, hours=4, q_override=0., no_random_doors=True); on = simulate(R, hours=4, q_override=250., no_random_doors=True)
out['off_dTa_4h'] = float(off['x'][-1, 0, 0] - X0[0]); out['off_dTp_4h'] = float(off['x'][-1, 0, 1] - X0[1])
out['on_dTa_4h'] = float(on['x'][-1, 0, 0] - X0[0]); out['on_dTp_4h'] = float(on['x'][-1, 0, 1] - X0[1])
mid = simulate(R, hours=4, q_override=100., no_random_doors=True); out['mayor_extraccion_enfria_mas'] = bool(on['x'][-1, 0, 0] < mid['x'][-1, 0, 0] < off['x'][-1, 0, 0])
out['calienta_sin_extraccion'] = bool((np.diff(off['x'][:, 0, 0]) > 0).all())
# retardo: tiempo en que Ta y Tp suben 1 K tras apagar
t = off['t'] / 60; ta = off['x'][:, 0, 0] - X0[0]; tp = off['x'][:, 0, 1] - X0[1]
out['t_1K_aire_min'] = float(t[np.argmax(ta >= 1)]); out['t_1K_prod_min'] = float(t[np.argmax(tp >= 1)]) if (tp >= 1).any() else None
# 3) convergencia del paso. (a) lazo abierto: onda cuadrada de extracción con conmutaciones en segundos enteros
sq = lambda t: 250. if (int(t) // 600) % 2 == 0 else 0.
ref = simulate(R, dt=.5, no_random_doors=True, q_fun=sq)['x'][:, 0, :]; cmp = {}
for name, kw in (('exacta_1s', dict(dt=1.)), ('rk4_1s', dict(dt=1., method='rk4')), ('euler_1s', dict(dt=1., method='euler')), ('euler_05s', dict(dt=.5, method='euler'))):
    y = simulate(R, no_random_doors=True, q_fun=sq, **kw)['x'][:, 0, :]; cmp[name] = float(np.abs(y - ref).max())
out['lazo_abierto_dif_max_vs_exacta_05s'] = cmp
# (b) lazo cerrado con termostato: la conmutación depende del paso, se comparan estadísticas
cl = {}
for dt_ in (1., .5):
    r_ = simulate(R, dt=dt_, no_random_doors=True); x_ = r_['x'][:, 0, :]
    cl[str(dt_)] = dict(duty=float((r_['q'][:, 0] > 0).mean()), Ta_min=float(x_[:, 0].min()), Ta_max=float(x_[:, 0].max()), Tp_final=float(x_[-1, 1]),
                       Tp_max=float(x_[:, 1].max()), conmutaciones=int((np.diff((r_['q'][:, 0] > 0).astype(int)) != 0).sum()))
out['lazo_cerrado'] = cl
out['dif_Tp_max_lazo_cerrado'] = float(np.abs(simulate(R, dt=1., no_random_doors=True)['x'][:, 0, 1] - simulate(R, dt=.5, no_random_doors=True)['x'][:, 0, 1]).max())
# 4) puerta: apertura manual de 60 s a la hora 2 vs cerrada desde el mismo estado
base = simulate(R, no_random_doors=True); dr = simulate(R, no_random_doors=True, manual=[(7200, 7260)])
k2 = int(7200 / 10); d = dr['x'][:, 0, :] - base['x'][:, 0, :]
out['puerta_manual'] = dict(max_dTa=float(d[:, 0].max()), t_max_dTa_s=float(base['t'][np.argmax(d[:, 0])] - 7200),
                            dTp_max=float(d[:, 1].max()), dTp_fin=float(d[-1, 1]), dTa_fin=float(d[-1, 0]),
                            duty_base=float((base['q'][:, 0] > 0).mean()), duty_puerta=float((dr['q'][:, 0] > 0).mean()))
rec = np.where((np.abs(d[:, 0]) < 0.05) & (base['t'] > 7260))[0]; out['puerta_manual']['recup_Ta_min'] = float((base['t'][rec[0]] - 7260) / 60) if len(rec) else None
# 5) aperturas aleatorias (estadística de 800 duraciones y esperas)
Rr = sample_realizations(999, 800); durs = np.array([b - a for l in Rr['doors'] for a, b in l]); n_open = np.array([len(l) for l in Rr['doors']])
out['aperturas'] = dict(n_medio=float(n_open.mean()), esperado=6.0, dur_media=float(durs.mean()), dur_min=float(durs.min()), dur_max=float(durs.max()))
base_nom = simulate(R, no_random_doors=True)
out['nominal_12h'] = dict(Ta_min=float(base_nom['x'][:, 0, 0].min()), Ta_max=float(base_nom['x'][:, 0, 0].max()), Tp_final=float(base_nom['x'][-1, 0, 1]),
                          duty=float((base_nom['q'][:, 0] > 0).mean()))
np.savez('results/v1_gemelo_comprobado.npz', t=base_nom['t'], x=base_nom['x'][:, 0, :], q=base_nom['q'][:, 0])   # primera versión comprobada
np.savez('results/puerta_manual.npz', t=base['t'], base=base['x'][:, 0, :], door=dr['x'][:, 0, :], q=dr['q'][:, 0])
json.dump(out, open('results/step1_checks.json', 'w'), indent=1); print(json.dumps(out, indent=1))
