"""Paso 3: construir la medición por etapas (RTD ideal -> NTC -> pared -> ADC -> tolerancias -> ruido), resolución,
saturación, calibración (−40…−10 °C) y validación (−35, −25, −15 °C)."""
import sys, json
sys.path.insert(0, 'src')
import numpy as np
from sam_e2.chain import *
from sam_e2.twin import nominal_realization, sample_realizations
out = {}; rng = np.random.default_rng(1)
Rn = nominal_realization()
# Etapa 0: RTD ideal, temperatura conocida, sin ADC ni ruido -> inversión exacta
T = np.linspace(-50, 0, 11)[:, None]
Rrtd = sensor_R('rtd', T, Rn); out['etapa0_rtd_ideal_err_max'] = float(np.abs(invert_nominal('rtd', Rrtd) - T).max())
Rntc = sensor_R('ntc', T, Rn); out['etapa0_ntc_ideal_err_max'] = float(np.abs(invert_nominal('ntc', Rntc) - T).max())
# Etapa ADC: sólo cuantización (sensor nominal, sin ruido)
q_err = {}
for kind in ('rtd', 'ntc'):
    Tg = np.linspace(-50, 0, 2001)[:, None]
    y = invert_nominal(kind, recon_R(kind, adc_code(kind, sensor_R(kind, Tg, Rn)))); e = (y - Tg).ravel()
    q_err[kind] = dict(max=float(np.abs(e).max()), rms=float(np.sqrt(np.mean(e ** 2))))
out['etapa_adc_error_cuantizacion'] = q_err
out['lsb_degC_a_-25'] = {k: float(lsb_degC(k, -25., Rn)) for k in ('rtd', 'ntc')}
out['lsb_degC_a_-40_-10'] = {k: [float(lsb_degC(k, t, Rn)) for t in (-40., -10.)] for k in ('rtd', 'ntc')}
# Saturación: rango de temperatura sin saturar el ADC (código entre 1 y 65534) para -80…+80 °C
sat = {}
Tg = np.linspace(-80, 80, 3201)[:, None]
for kind in ('rtd', 'ntc'):
    n = adc_code(kind, sensor_R(kind, Tg, Rn)).ravel(); ok = (n > 0) & (n < NB)
    sat[kind] = dict(T_min_sin_sat=float(Tg.ravel()[ok].min()), T_max_sin_sat=float(Tg.ravel()[ok].max()),
                     V_a_m25=float(np.squeeze(adc_code(kind, sensor_R(kind, -25., Rn))) * VREF / NB))
# circuito abierto (R infinita) -> código 65535 saturado y reconstrucción no válida
sat['sensor_abierto_codigo'] = float(adc_code('ntc', np.array(1e12))); sat['sensor_cortocircuito_codigo'] = float(adc_code('rtd', np.array(0.)))
out['saturacion'] = sat
# Etapas con tolerancias y ruido sobre M realizaciones, SIN calibrar (inversión nominal), T=-25
M = 4000; R = sample_realizations(7, M); T25 = np.full((1, M), -25.)
stage = {}
for kind, col in (('rtd', 0), ('ntc', 1)):
    for lab, kw in (('+tolerancias', dict(noise=False, bias=False)), ('+sesgo', dict(noise=False, bias=True)), ('+ruido', dict(noise=True, bias=True))):
        Rr = dict(R); 
        if not kw['bias']: Rr['bias'] = np.zeros_like(R['bias'])
        y = invert_nominal(kind, measure(kind, T25, Rr, col, rng, noise=kw['noise']))[0] + 25
        stage[f'{kind} {lab}'] = dict(media=float(y.mean()), sd=float(y.std()))
Rr = dict(R); y = measure('wall', np.full((1, M), -20.45), R, 2, rng)[0] + 20.45; stage['pared sesgo+ruido'] = dict(media=float(y.mean()), sd=float(y.std()))
out['etapas_sin_calibrar_T-25'] = stage
# Calibración y validación
M = 4000; R = sample_realizations(8, M); cal = calibrate(R, np.random.default_rng(81), n_cal=60)
val = {}
for kind, col in (('rtd', 0), ('ntc', 1), ('wall', 2)):
    allerr = []
    for Tb in VAL_BATHS:
        e = read_calibrated(kind, np.full((1, M), Tb), R, col, cal, np.random.default_rng(int(abs(Tb)) + col))[0] - Tb
        allerr.append(e); val[f'{kind} {Tb:+.0f}'] = dict(sesgo=float(e.mean()), sd=float(e.std()), rmse=float(np.sqrt((e ** 2).mean())), p2_5=float(np.percentile(e, 2.5)), p97_5=float(np.percentile(e, 97.5)))
    e = np.concatenate(allerr); val[f'{kind} todos'] = dict(sesgo=float(e.mean()), sd=float(e.std()), rmse=float(np.sqrt((e ** 2).mean())), ancho95=float(np.percentile(e, 97.5) - np.percentile(e, 2.5)))
# sin calibrar en validación para contraste
for kind, col in (('rtd', 0), ('ntc', 1)):
    e = np.concatenate([invert_nominal(kind, measure(kind, np.full((1, M), Tb), R, col, np.random.default_rng(5)))[0] - Tb for Tb in VAL_BATHS])
    val[f'{kind} SIN calibrar'] = dict(sesgo=float(e.mean()), sd=float(e.std()), rmse=float(np.sqrt((e ** 2).mean())), ancho95=float(np.percentile(e, 97.5) - np.percentile(e, 2.5)))
out['validacion'] = val
# efecto del número de muestras por baño y de la referencia común (única fuente que la calibración no elimina)
nc = {}
for n_cal in (10, 60, 360):
    cal2 = calibrate(R, np.random.default_rng(82), n_cal=n_cal)
    nc[n_cal] = {kind: float(np.std(np.concatenate([read_calibrated(kind, np.full((1, M), Tb), R, col, cal2, np.random.default_rng(3))[0] - Tb for Tb in VAL_BATHS])))
                 for kind, col in (('rtd', 0), ('ntc', 1), ('wall', 2))}
out['sd_validacion_vs_muestras_por_bano'] = nc
json.dump(out, open('results/step3_chain.json', 'w'), indent=1); print(json.dumps(out, indent=1))
