import sys, json, pickle
sys.path.insert(0, 'src')
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': .25, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 9.5})
CA, CP, CB, CR = '#1f77b4', '#d95f02', '#444444', '#c0392b'
s1 = json.load(open('results/step1_checks.json')); s3 = json.load(open('results/step3_chain.json')); s4 = json.load(open('results/step4_propagation.json')); s5 = json.load(open('results/step5_experiments.json'))
pk = pickle.load(open('results/fig_data.pkl', 'rb')); t = pk['t'] / 3600
# ---------- Figura 1: gemelo
from sam_e2.twin import *
R = nominal_realization(); off = simulate(R, hours=3, q_override=0., no_random_doors=True); on = simulate(R, hours=3, q_override=250., no_random_doors=True)
base = np.load('results/v1_gemelo_comprobado.npz'); pm = np.load('results/puerta_manual.npz')
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
a = ax[0]; a.plot(off['t'] / 3600, off['x'][:, 0, 0], CA, label='$T_a$, sin extracción'); a.plot(off['t'] / 3600, off['x'][:, 0, 1], CP, label='$T_p$, sin extracción')
a.plot(on['t'] / 3600, on['x'][:, 0, 0], CA, ls='--', label='$T_a$, 250 W continuos'); a.plot(on['t'] / 3600, on['x'][:, 0, 1], CP, ls='--', label='$T_p$, 250 W continuos')
a.set_title('(a) Lazo abierto'); a.set_xlabel('t (h)'); a.set_ylabel('°C'); a.set_ylim(-50, -10)
a.text(1.1, -49, 'azul: aire · naranja: producto\ncontinua: sin extracción\ndiscontinua: 250 W continuos', fontsize=6.3, va='bottom')
a = ax[1]; a.plot(base['t'] / 3600, base['x'][:, 0], CA, lw=.5, label='$T_a$'); a.plot(base['t'] / 3600, base['x'][:, 1], CP, lw=1.4, label='$T_p$')
a.axhspan(-26, -24, color='gray', alpha=.15, lw=0); a.set_title('(b) Termostato, 12 h'); a.set_xlabel('t (h)'); a.set_ylim(-27, -23)
a.legend(frameon=False, fontsize=6.5, loc='lower center', ncol=2); a.text(11.8, -23.35, 'banda del termostato', fontsize=6, ha='right', color='#555555')
a = ax[2]; m = (pm['t'] >= 7000) & (pm['t'] <= 8200); tt = (pm['t'][m] - 7200) / 60
a.plot(tt, pm['base'][m, 0], CB, lw=.9, label='puerta cerrada'); a.plot(tt, pm['door'][m, 0], CA, lw=.9, label='apertura de 60 s')
a.axvspan(0, 1, color=CR, alpha=.2, lw=0); a.set_title('(c) Apertura manual en $t=2$ h'); a.set_xlabel('min desde la hora 2'); a.set_ylabel('$T_a$ (°C)')
a.legend(frameon=False, fontsize=6.5, loc='upper right')
fig.tight_layout(w_pad=1.6); fig.savefig('results/figs/fig1_gemelo.pdf', bbox_inches='tight'); plt.close(fig)
# ---------- Figura 2: medición
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
a = ax[0]; v = s3['validacion']; names = ['RTD', 'NTC', 'Pared']; keys = ['rtd', 'ntc', 'wall']
x = np.arange(3); w = .36
a.bar(x - w / 2, [v[f'{k} todos']['ancho95'] for k in keys], w, color=CA, label='calibrado'); a.bar(x[:2] + w / 2, [v['rtd SIN calibrar']['ancho95'], v['ntc SIN calibrar']['ancho95']], w, color='#aaaaaa', label='sin calibrar')
a.axhline(2, color=CR, lw=.9); a.text(-0.45, 2.04, 'meta: 2 °C', color=CR, fontsize=6.5, ha='left'); a.set_xticks(x); a.set_xticklabels(names); a.set_ylim(0, 2.35)
a.set_title('(a) Ancho 95 % en validación (°C)'); a.legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2)
a = ax[1]; tb = s4['tabla']; lab = ['$R_0$ / $R_{25}$', r'$\alpha$ / $\beta$', 'sesgo', 'ruido', 'ADC']
cols = ['#8da0cb', '#66c2a5', '#fc8d62', '#e78ac3', '#a6d854']; bot = np.zeros(3)
for i in range(5):
    vals = np.array([tb['rtd']['contrib_var'][i], tb['ntc']['contrib_var'][i], (tb['wall']['contrib_var'][i - 2] if i in (2, 3) else 0.)])
    a.bar(range(3), vals, bottom=bot, color=cols[i], label=lab[i], width=.6); bot += vals
a.set_xticks(range(3)); a.set_xticklabels([f"{n}\n$J$: {tb[k]['sd_analitica']:.3f}\nMC: {tb[k]['sd_mc']:.3f}" for n, k in zip(['RTD', 'NTC', 'Pared'], ['rtd', 'ntc', 'wall'])], fontsize=6.5)
a.set_title('(b) Varianza por fuente (°C²), $-25$ °C'); a.legend(frameon=False, fontsize=6.3, loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=3)
a = ax[2]; err = pk['err_all']
for c, col, lab_ in (('ntc', '#999999', 'NTC'), ('rtd', CA, 'RTD'), ('fusion', CP, 'Fusión')):
    a.hist(err[c], bins=np.linspace(-1.5, 1.5, 90), histtype='step', color=col, density=True, label=lab_)
a.axvspan(-1, 1, color='green', alpha=.07, lw=0); a.set_title('(c) Error de $T_a$, operación estable'); a.set_xlabel('°C'); a.set_ylabel('densidad')
a.legend(frameon=False, fontsize=6.5, loc='upper right')
fig.tight_layout(w_pad=1.6); fig.savefig('results/figs/fig2_medicion.pdf', bbox_inches='tight'); plt.close(fig)
# ---------- Figura 3: experimentos (3 paneles)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
a = ax[0]
for key, col, lab_ in (('A|falla', CA, 'sello nominal'), ('B|falla', CP, 'fuga ×2')):
    p = pk[key]; a.fill_between(t, p[0], p[2], color=col, alpha=.25, lw=0); a.plot(t, p[1], color=col, lw=1.3, label=lab_)
a.axhline(-23, color=CR, lw=.9, ls='--'); a.text(.2, -22.8, 'alerta −23 °C', color=CR, fontsize=7.5); a.axvspan(4, 6, color='gray', alpha=.1, lw=0)
a.set_title('(a) $T_p$ con falla de 2 h'); a.set_xlabel('t (h)'); a.set_ylabel('°C'); a.legend(frameon=False, fontsize=7.5, loc='lower right'); a.set_ylim(-25.5, -22.2)
cv = s5['convergencia']; M = [c['M'] for c in cv]
a = ax[1]
a.errorbar(M, [100 * c['p_alerta'] for c in cv], yerr=[196 * c['ee_p'] for c in cv], fmt='o-', color=CA, ms=4, capsize=3)
a.set_xscale('log', base=2); a.set_xticks(M); a.set_xticklabels(M); a.set_ylim(0, 55); a.set_xlabel('trayectorias $M$'); a.set_ylabel('%'); a.set_title('(b) $P(T_{p,\\max}>-23)$')
a = ax[2]; ph = s5['fisica']
cats = ['ciclo de\ntrabajo (%)', 'prob. de\nalerta (%)']; xa = np.arange(2); w = .36
va = [100 * ph['A|normal']['duty'], 100 * ph['A|falla']['p_alerta']]; vb = [100 * ph['B|normal']['duty'], 100 * ph['B|falla']['p_alerta']]
a.bar(xa - w / 2, va, w, color=CA, label='sello nominal'); a.bar(xa + w / 2, vb, w, color=CP, label='fuga ×2')
for i in range(2): a.text(xa[i] - w / 2, va[i] + 1.5, f'{va[i]:.1f}', ha='center', fontsize=8); a.text(xa[i] + w / 2, vb[i] + 1.5, f'{vb[i]:.1f}', ha='center', fontsize=8)
a.set_xticks(xa); a.set_xticklabels(cats, fontsize=8); a.set_title('(c) Duplicar la fuga'); a.legend(frameon=False, fontsize=7.5, loc='upper left'); a.set_ylim(0, 90)
fig.tight_layout(w_pad=1.6); fig.savefig('results/figs/fig3_experimentos.pdf', bbox_inches='tight'); plt.close(fig)
