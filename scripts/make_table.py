import csv, numpy as np
def load(split): return list(csv.DictReader(open(f'results/per_run_{split}.csv')))
def v(R, scen, m, w, k): return np.array([float(r[k]) for r in R if r['scen'] == scen and r['method'] == m and r['window'] == w and r[k] not in ('', 'nan')])
T = load('test'); D = load('dev')
S = [('nominal', 'Nominal'), ('puerta_oculta', 'Puerta oculta'), ('perdida', 'Pérdida 10 min'), ('falla', 'Falla 2 h')]
M = [('Aire RTD', 'Aire RTD'), ('KF', 'KF'), ('PF200', 'PF 200'), ('PF1000', 'PF 1000')]
L = []
for si, (s, sn) in enumerate(S):
    for mi, (m, mn) in enumerate(M):
        e = lambda k: v(T, s, m, 'estable', k)
        cost = '--' if m == 'Aire RTD' else f"{v(T, s, m, 'cost', 'cost').mean()*1e6:.0f}"
        nf = '--' if m == 'Aire RTD' else f"{int(v(T, s, m, 'nfail', 'nfail').sum())}"
        dcov = v(D, s, m, 'estable', 'cover').mean()
        first = f"\\multirow{{4}}{{*}}{{{sn}}}" if mi == 0 else ''
        L.append(f"{first} & {mn} & {e('rmse').mean():.3f} & {e('bias').mean():+.3f} & {e('width').mean():.2f} & {e('cover').mean():.2f} & {dcov:.2f} & {e('meets').mean()*100:.0f}\\% & {cost} & {nf} \\\\")
    if si < 3: L.append('\\midrule')
head = "\\begin{tabular}{llrrrrrrrr}\\toprule\nEscenario & Método & RMSE & Sesgo & Ancho & Cob. & Cob.$_{dev}$ & Ancho$\\le$2 & $\\mu$s/m & Fallas \\\\\n\\midrule\n"
open('results/tabla_test.tex', 'w').write(head + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n')
print('\n'.join(L))
