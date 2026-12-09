"""Rk por propagación (Monte Carlo de la cadena de medición, T=-25 °C, sin ruido por muestra) + ruido por muestra.
Salida: configs/R_derivado.json. Usa solo la distribución de la separata (no las trayectorias de prueba)."""
import json, math, random
rng = random.Random(7); T = -25.0; n = 20000
def adc(v): return round(max(0, min(3.3, v)) / 3.3 * 65535) * 3.3 / 65535
errs = {'RTD': [], 'NTC': [], 'pared': []}
for _ in range(n):
    r0 = 100 * rng.uniform(.999, 1.001); al = .00385 * rng.uniform(.995, 1.005)
    r25 = 10000 * rng.uniform(.999, 1.001); be = 3950 * rng.uniform(.995, 1.005)
    b = [rng.uniform(-.3, .3) for _ in range(3)]
    rr = r0 * (1 + al * (T + b[0])); vr = adc(3.3 * rr / (100 + rr)); tr = (100 * vr / (3.3 - vr) / 100 - 1) / .00385
    rn = r25 * math.exp(be * (1 / (T + b[1] + 273.15) - 1 / 298.15)); vn = adc(3.3 * rn / (1e5 + rn))
    tn = 1 / (1 / 298.15 + math.log(1e5 * vn / (3.3 - vn) / 1e4) / 3950) - 273.15
    errs['RTD'].append(tr - T); errs['NTC'].append(tn - T); errs['pared'].append(b[2])
sd_noise = {'RTD': .15, 'NTC': .35, 'pared': .20}
out = {}
for k, v in errs.items():
    m = sum(v) / n; var_sys = sum((x - m) ** 2 for x in v) / n
    out[k] = dict(mean_sys=m, var_sys=var_sys, var_noise=sd_noise[k] ** 2, R=var_sys + sd_noise[k] ** 2)
    print(k, f"media sist.={m:+.3f}  var_sist={var_sys:.4f}  var_ruido={sd_noise[k]**2:.4f}  R={out[k]['R']:.4f} (sigma={out[k]['R']**.5:.3f})")
json.dump(out, open('configs/R_derivado.json', 'w'), indent=1)
