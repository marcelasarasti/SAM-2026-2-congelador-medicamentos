"""Pasos 5-6: sello nominal vs fuga x2 vs mejora de medición (mismas realizaciones), falla 2 h, convergencia MC y
validación sobre semillas de prueba. Desarrollo: 101-105 (80 realizaciones c/u); prueba: 201-205 (160 c/u = 800)."""
import sys, json, pickle
sys.path.insert(0, 'src')
import numpy as np
from sam_e2.twin import sample_realizations, simulate
from sam_e2.chain import calibrate, read_calibrated
FAIL = (4 * 3600., 6 * 3600.); ALERT = -23.0; RECOV = -24.0; LIM = (-50., -15.); BAND = (-26., -24.)
DEV = [(s, 80) for s in range(101, 106)]; TEST = [(s, 160) for s in range(201, 206)]

def measure_all(R, sims_x, seed):
    """Lecturas calibradas de RTD, NTC y pared durante toda la trayectoria (cada 10 s)."""
    rng = np.random.default_rng(seed + 50000); cal = calibrate(R, np.random.default_rng(seed + 60000), n_cal=60)
    K = sims_x.shape[0]; out = {}
    for kind, col, st in (('rtd', 0, 0), ('ntc', 1, 0), ('wall', 2, 2)):
        out[kind] = read_calibrated(kind, sims_x[:, :, st].astype(float), R, col, cal, rng)
    return out

def stable_mask(door, t, minutes=10):
    need = int(minutes * 60 / (t[1] - t[0])); K, M = door.shape; m = np.zeros((K, M), bool); run = np.full(M, need)
    for k in range(K):
        run = np.where(door[k], 0, run + 1); m[k] = run >= need
    return m

def moving_avg(x, n=6):
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), 0); out = np.empty_like(x)
    for k in range(x.shape[0]):
        a = max(0, k + 1 - n); out[k] = (c[k + 1] - c[a]) / (k + 1 - a)
    return out

def run_set(sets, tag):
    res = []
    for seed, M in sets:
        R = sample_realizations(seed, M); d = {}
        for design, gs in (('A', 1.0), ('B', 2.0)):
            for cond, fl in (('normal', None), ('falla', FAIL)):
                s = simulate(R, fail=fl, Gs_scale=gs); d[(design, cond)] = s
        # medición sobre el diseño A (la mejora de medición no cambia la física)
        d['meas'] = {cond: measure_all(R, d[('A', cond)]['x'], seed) for cond in ('normal', 'falla')}
        d['seed'] = seed; res.append(d)
    return res

def cat(res, key_fn):
    return np.concatenate([key_fn(d) for d in res], axis=1)

if __name__ == '__main__':
    dev = run_set(DEV, 'dev'); test = run_set(TEST, 'test'); t = dev[0][('A', 'normal')]['t']
    # ---- sintonía de canales con DESARROLLO: σ por canal (condición estable) y pesos de la fusión
    err_dev = {}
    for cond in ('normal',):
        Ta = cat(dev, lambda d: d[('A', cond)]['x'][:, :, 0]); Tw = cat(dev, lambda d: d[('A', cond)]['x'][:, :, 2])
        door = cat(dev, lambda d: d[('A', cond)]['door']); st = stable_mask(door, t)
        rtd = cat(dev, lambda d: d['meas'][cond]['rtd']); ntc = cat(dev, lambda d: d['meas'][cond]['ntc']); wall = cat(dev, lambda d: d['meas'][cond]['wall'])
        sd = dict(rtd=float((rtd - Ta)[st].std()), ntc=float((ntc - Ta)[st].std()), wall=float((wall - Tw)[st].std()))
    w_r = (1 / sd['rtd'] ** 2) / (1 / sd['rtd'] ** 2 + 1 / sd['ntc'] ** 2)
    def channels(d, cond):
        m = d['meas'][cond]; fus = w_r * m['rtd'] + (1 - w_r) * m['ntc']
        return dict(rtd=m['rtd'], ntc=m['ntc'], fusion=fus, fusion_mm6=moving_avg(fus, 6), wall=m['wall'])
    def truth(d, cond, ch): return d[('A', cond)]['x'][:, :, 2 if ch == 'wall' else 0]
    # σ de la fusión y de fusión+MM6 en desarrollo (estable)
    chd = {c: np.concatenate([channels(d, 'normal')[c] - truth(d, 'normal', c) for d in dev], axis=1) for c in ('rtd', 'ntc', 'fusion', 'fusion_mm6', 'wall')}
    sd = {c: float(chd[c][st].std()) for c in chd}
    # ---- evaluación en PRUEBA por canal y condición
    out = dict(sd_dev=sd, w_rtd=float(w_r))
    st_t = stable_mask(cat(test, lambda d: d[('A', 'normal')]['door']), t)
    pert_t = ~st_t
    door_f = cat(test, lambda d: d[('A', 'falla')]['door']); st_f = stable_mask(door_f, t)
    inwin = ((t >= FAIL[0]) & (t < FAIL[1]))[:, None] & np.ones_like(st_f)
    table = {}
    for ch in ('rtd', 'ntc', 'fusion', 'fusion_mm6', 'wall'):
        for cond, mask, run in (('estable', st_t, 'normal'), ('perturbación', pert_t, 'normal'), ('falla 4-6 h', inwin, 'falla')):
            e = np.concatenate([channels(d, run)[ch] - truth(d, run, ch) for d in test], axis=1)[mask]
            half = 1.96 * sd[ch]
            table[f'{ch}|{cond}'] = dict(n=int(mask.sum()), sesgo=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())), ancho_emp=float(np.percentile(e, 97.5) - np.percentile(e, 2.5)),
                                        ancho_nom=float(2 * half), cobertura=float((np.abs(e) <= half).mean()), cumple=bool(2 * half <= 2.0), p_exceso_ancho2=float((np.abs(e) > 1.0).mean()))
    out['tabla_canales'] = table
    # ---- diseños físicos: A vs B, normal y falla, en PRUEBA
    phys = {}
    for design in ('A', 'B'):
        for cond in ('normal', 'falla'):
            Tp = cat(test, lambda d: d[(design, cond)]['x'][:, :, 1]); Ta = cat(test, lambda d: d[(design, cond)]['x'][:, :, 0]); q = cat(test, lambda d: d[(design, cond)]['q'])
            outr = (Tp < LIM[0]) | (Tp > LIM[1]); tmax = Tp.max(0)
            post = t >= FAIL[1]; rec_t = []
            for m in range(Tp.shape[1]):
                idx = np.where(post & (Tp[:, m] <= RECOV) & (Tp[:, m] > -200))[0]
                over = np.where(Tp[:, m] > ALERT)[0]
                rec_t.append(np.nan if len(over) == 0 else (t[idx[0]] - FAIL[1] if len(idx) else np.inf))
            rec_t = np.array(rec_t)
            phys[f'{design}|{cond}'] = dict(
                p_exc=float(outr.any(0).mean()), t_fuera_h=float(outr.sum(0).mean() * 10 / 3600), Tp_max_p2_5=float(np.percentile(tmax, 2.5)), Tp_max_med=float(np.median(tmax)),
                Tp_max_p97_5=float(np.percentile(tmax, 97.5)), Tp_max_media=float(tmax.mean()), p_alerta=float((tmax > ALERT).mean()), t_alerta_min=float((Tp > ALERT).sum(0).mean() * 10 / 60),
                recuperacion_min_mediana=float(np.nanmedian(rec_t[np.isfinite(rec_t)]) / 60) if np.isfinite(rec_t).any() else None,
                recuperacion_min_p97_5=float(np.nanpercentile(rec_t[np.isfinite(rec_t)], 97.5) / 60) if np.isfinite(rec_t).any() else None,
                sin_recuperar=int(np.isinf(rec_t).sum()), duty=float((q > 0).mean()), Ta_media=float(Ta.mean()),
                t_fuera_banda_min=float(((Ta < BAND[0]) | (Ta > BAND[1])).sum(0).mean() * 10 / 60), energia_kWh_t=float(q.sum(0).mean() * 10 / 3.6e6))
    out['fisica'] = phys
    # diferencias pareadas B-A (mismas realizaciones)
    for cond in ('normal', 'falla'):
        a = cat(test, lambda d: d[('A', cond)]['x'][:, :, 1]).max(0); b = cat(test, lambda d: d[('B', cond)]['x'][:, :, 1]).max(0)
        qa = cat(test, lambda d: d[('A', cond)]['q']).mean(0); qb = cat(test, lambda d: d[('B', cond)]['q']).mean(0)
        dd = b - a; out[f'pareado_{cond}'] = dict(dTpmax_media=float(dd.mean()), dTpmax_ee=float(dd.std(ddof=1) / np.sqrt(len(dd))), dQ_media_W=float((qb - qa).mean()), dQ_ee_W=float((qb - qa).std(ddof=1) / np.sqrt(len(dd))))
    # ---- convergencia MC (prefijos 100,200,400,800 de las trayectorias de prueba, diseño A, falla)
    tmax = cat(test, lambda d: d[('A', 'falla')]['x'][:, :, 1]).max(0)
    rng = np.random.default_rng(5); conv = []
    for M in (100, 200, 400, 800):
        x = tmax[:M]; p = float((x > ALERT).mean()); se = float(np.sqrt(p * (1 - p) / M)); p95 = float(np.percentile(x, 95))
        boots = [np.percentile(rng.choice(x, M), 95) for _ in range(300)]
        conv.append(dict(M=M, p_alerta=p, ee_p=se, p95_Tpmax=p95, ee_p95=float(np.std(boots)), p_exc=0.0, cota_p_exc_95=float(1 - 0.05 ** (1 / M)),
                         media_Tpmax=float(x.mean()), ee_media=float(x.std(ddof=1) / np.sqrt(M))))
    out['convergencia'] = conv
    json.dump(out, open('results/step5_experiments.json', 'w'), indent=1)
    # datos para figuras
    pk = {}
    for design in ('A', 'B'):
        for cond in ('normal', 'falla'):
            Tp = cat(test, lambda d: d[(design, cond)]['x'][:, :, 1]); pk[f'{design}|{cond}'] = np.percentile(Tp, [2.5, 50, 97.5], axis=1)
    pk['t'] = t; pk['tmax_A_falla'] = tmax
    d0 = test[0]; pk['ej_Ta'] = d0[('A', 'normal')]['x'][:, 0, 0]; pk['ej_meas'] = {k: v[:, 0] for k, v in d0['meas']['normal'].items()}
    pk['ej_door'] = d0[('A', 'normal')]['door'][:, 0]; pk['ej_Tp'] = d0[('A', 'normal')]['x'][:, 0, 1]
    pk['ej_err'] = {c: (channels(d0, 'normal')[c] - truth(d0, 'normal', c))[:, 0] for c in ('rtd', 'ntc', 'fusion', 'fusion_mm6', 'wall')}
    pk['err_all'] = {c: np.concatenate([channels(d, 'normal')[c] - truth(d, 'normal', c) for d in test], axis=1)[st_t] for c in ('rtd', 'ntc', 'fusion')}
    pickle.dump(pk, open('results/fig_data.pkl', 'wb'))
    print(json.dumps(out, indent=1))
