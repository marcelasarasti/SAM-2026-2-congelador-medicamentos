import sys, csv
import numpy as np
split = sys.argv[1]
R = list(csv.DictReader(open(f'results/per_run_{split}.csv')))
def vals(scen, method, window, key):
    return np.array([float(r[key]) for r in R if r['scen'] == scen and r['method'] == method and r['window'] == window and r[key] not in ('', 'nan')], float)
S = ['nominal', 'puerta_oculta', 'perdida', 'falla']; M = ['Aire RTD', 'KF', 'PF200', 'PF1000']
print('escenario metodo | RMSE sesgo ancho cob %cumple (estable) | RMSE(todo) cob(todo) | us/muestra nfail')
for s in S:
    for m in M:
        e = {k: vals(s, m, 'estable', k) for k in ('rmse', 'bias', 'width', 'cover', 'meets')}
        a = {k: vals(s, m, 'todo', k) for k in ('rmse', 'cover')}
        c = vals(s, m, 'cost', 'cost') * 1e6 if m != 'Aire RTD' else np.array([0]); nf = vals(s, m, 'nfail', 'nfail') if m != 'Aire RTD' else np.array([0])
        print(f"{s:14s} {m:9s} | {e['rmse'].mean():.3f}±{e['rmse'].std():.3f} {e['bias'].mean():+.3f} {e['width'].mean():.3f} {e['cover'].mean():.3f} {e['meets'].mean():.2f} | {a['rmse'].mean():.3f} {a['cover'].mean():.3f} | {c.mean():.1f} {nf.sum():.0f}")
print('alarma (dentro/fuera/indet): falsas alarmas, indeterminado, omisiones')
for s in S:
    for m in M[1:]:
        print(s, m, [int(vals(s, m, 'alarma', k).sum()) for k in ('false_alarms', 'indeterminate', 'omissions', 'truth_out')])
