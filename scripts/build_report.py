"""Genera report/informe_e2.tex (autocontenido) a partir de results/*.json."""
import json
s1 = json.load(open('results/step1_checks.json')); s3 = json.load(open('results/step3_chain.json'))
s4 = json.load(open('results/step4_propagation.json')); s5 = json.load(open('results/step5_experiments.json')); vt = s4['vs_temperatura']
def f(x, n=2):
    t = f"{x:.{n}f}"
    if float(t) == 0: t = t.lstrip('-')
    return (t.replace('-', '$-$') if t.startswith('-') else t).replace('.', '{,}')
tc = s5['tabla_canales']; ph = s5['fisica']; cv = s5['convergencia']; tb = s4['tabla']; v = s3['validacion']
names = [('rtd', 'RTD'), ('ntc', 'NTC'), ('fusion', 'Fusión RTD+NTC'), ('fusion_mm6', 'Fusión + media 1 min'), ('wall', 'Pared')]
rows4 = ''
for k, n in names:
    e, p, fl = tc[f'{k}|estable'], tc[f'{k}|perturbación'], tc[f'{k}|falla 4-6 h']
    rows4 += f"{n} & {f(s5['sd_dev'][k],3)} & {f(e['sesgo'],3)} & {f(e['rmse'],3)} & {f(e['ancho_emp'],2)} & {f(e['cobertura'],2)} & {f(p['rmse'],3)} & {f(p['cobertura'],2)} & {f(fl['rmse'],3)} & {f(fl['cobertura'],2)} \\\\\n"
def P(key, k, n=2): return f(ph[key][k], n)
rows5 = f"""$T_{{p,\\max}}$ mediana (°C) & {f(ph['A|normal']['Tp_max_med'],2)} & {f(ph['B|normal']['Tp_max_med'],2)} & {f(ph['A|falla']['Tp_max_med'],2)} & {f(ph['B|falla']['Tp_max_med'],2)} \\\\
$T_{{p,\\max}}$ IC 95\\,\\% (°C) & {f(ph['A|normal']['Tp_max_p2_5'],2)}; {f(ph['A|normal']['Tp_max_p97_5'],2)} & {f(ph['B|normal']['Tp_max_p2_5'],2)}; {f(ph['B|normal']['Tp_max_p97_5'],2)} & {f(ph['A|falla']['Tp_max_p2_5'],2)}; {f(ph['A|falla']['Tp_max_p97_5'],2)} & {f(ph['B|falla']['Tp_max_p2_5'],2)}; {f(ph['B|falla']['Tp_max_p97_5'],2)} \\\\
Probabilidad y tiempo fuera de $[-50,-15]$ & 0 / 0 & 0 / 0 & 0 / 0 & 0 / 0 \\\\
$P(T_{{p,\\max}}>-23\\,°C)$ (\\%) & {f(100*ph['A|normal']['p_alerta'],1)} & {f(100*ph['B|normal']['p_alerta'],1)} & {f(100*ph['A|falla']['p_alerta'],1)} & {f(100*ph['B|falla']['p_alerta'],1)} \\\\
Tiempo medio sobre $-23$ °C (min) & 0 & 0 & {f(ph['A|falla']['t_alerta_min'],1)} & {f(ph['B|falla']['t_alerta_min'],1)} \\\\
Recuperación a $\\le-24$ °C, mediana (h) & -- & -- & {f(ph['A|falla']['recuperacion_min_mediana']/60,2)} & {f(ph['B|falla']['recuperacion_min_mediana']/60,2)} \\\\
Sin recuperar a las 12 h (de 800) & -- & -- & {ph['A|falla']['sin_recuperar']} & {ph['B|falla']['sin_recuperar']} \\\\
Ciclo de trabajo (\\%) & {f(100*ph['A|normal']['duty'],1)} & {f(100*ph['B|normal']['duty'],1)} & {f(100*ph['A|falla']['duty'],1)} & {f(100*ph['B|falla']['duty'],1)} \\\\
Energía térmica extraída (kWh$_t$/12 h) & {f(ph['A|normal']['energia_kWh_t'],3)} & {f(ph['B|normal']['energia_kWh_t'],3)} & {f(ph['A|falla']['energia_kWh_t'],3)} & {f(ph['B|falla']['energia_kWh_t'],3)} \\\\
$T_a$ fuera de la banda del termostato (min) & {f(ph['A|normal']['t_fuera_banda_min'],1)} & {f(ph['B|normal']['t_fuera_banda_min'],1)} & {f(ph['A|falla']['t_fuera_banda_min'],0)} & {f(ph['B|falla']['t_fuera_banda_min'],0)} \\\\"""
rows3 = ''
src = {'rtd': ('RTD', '$\\alpha$, sesgo y $R_0$'), 'ntc': ('NTC', 'ruido y sesgo'), 'wall': ('Pared', 'sesgo y ruido')}
for k in ('rtd', 'ntc', 'wall'):
    t = tb[k]; rows3 += f"{src[k][0]} & {f(t['sd_analitica'],3)} & {f(t['sd_mc'],3)} & {f(t['dif_rel_sd_pct'],2)} & {f(t['ancho95_analitico'],2)} & {f(t['ancho95_mc'],2)} \\\\\n"
reg_r = s4['regimen']['rtd'][-1]; reg_n = s4['regimen']['ntc'][-1]
n4 = vt['ntc'][0]; r4 = vt['rtd'][0]
pm = s1['puerta_manual']; lo = s1['lazo_abierto_dif_max_vs_exacta_05s']; lc = s1['lazo_cerrado']
def sci(x):
    m, e = f"{x:.0e}".split('e'); return f"{m}\\times10^{{{int(e)}}}"
N = dict(
 ROWS4=rows4, ROWS5=rows5, ROWS3=rows3,
 OFFTA=f(s1['off_dTa_4h'],1), OFFTP=f(s1['off_dTp_4h'],1), T1KA=f(s1['t_1K_aire_min'],1), T1KP=f(s1['t_1K_prod_min'],0),
 ONTA=f(-s1['on_dTa_4h'],1), ONTP=f(-s1['on_dTp_4h'],1),
 EXACT=sci(lo['exacta_1s']), RK4=sci(lo['rk4_1s']), EU1=f(lo['euler_1s']*1e3,1), EU05=f(lo['euler_05s']*1e3,1),
 DUTY1=f(100*lc['1.0']['duty'],2), DUTY05=f(100*lc['0.5']['duty'],2), NSW=lc['1.0']['conmutaciones'], DTP=f(s1['dif_Tp_max_lazo_cerrado'],4),
 DTAMAX=f(pm['max_dTa'],2), DTPMAX=f(pm['dTp_max'],3), RECUP=f(pm['recup_Ta_min'],0),
 NOPEN=f(s1['aperturas']['n_medio'],2), DURM=f(s1['aperturas']['dur_media'],1),
 TAMIN=f(s1['nominal_12h']['Ta_min'],2), TAMAX=f(s1['nominal_12h']['Ta_max'],2), TPF=f(s1['nominal_12h']['Tp_final'],2), DUTYN=f(100*s1['nominal_12h']['duty'],1),
 QERR_RTD=f(s3['etapa_adc_error_cuantizacion']['rtd']['max'],4), QERR_NTC=f(s3['etapa_adc_error_cuantizacion']['ntc']['max'],4),
 LSB_R=f(s3['lsb_degC_a_-25']['rtd'],4), LSB_N=f(abs(s3['lsb_degC_a_-25']['ntc']),4), V_R=f(s3['saturacion']['rtd']['V_a_m25'],2), V_N=f(s3['saturacion']['ntc']['V_a_m25'],2),
 ST=s3['etapas_sin_calibrar_T-25'], 
 SDV_R=f(v['rtd todos']['sd'],3), SDV_N=f(v['ntc todos']['sd'],3), SDV_W=f(v['wall todos']['sd'],3),
 W_R=f(v['rtd todos']['ancho95'],2), W_N=f(v['ntc todos']['ancho95'],2), W_W=f(v['wall todos']['ancho95'],2), W_R0=f(v['rtd SIN calibrar']['ancho95'],2), W_N0=f(v['ntc SIN calibrar']['ancho95'],2),
 SD_RN=f(s3['etapas_sin_calibrar_T-25']['rtd +ruido']['sd'],3), SD_NN=f(s3['etapas_sin_calibrar_T-25']['ntc +ruido']['sd'],3),
 REGR=f(abs(reg_r['dif_pct']),1), REGN=f(abs(reg_n['dif_pct']),2),
 DJ_R=f(100*(1-r4['sd_J_fija_m25']/r4['sd_mc']),1), DJ_N=f(100*(1-n4['sd_J_fija_m25']/n4['sd_mc']),1),
 SDFUS=f(s5['sd_dev']['fusion'],3), SDRTD=f(s5['sd_dev']['rtd'],3), WR=f(100*s5['w_rtd'],0),
 MEJ=f(100*(1-s5['sd_dev']['fusion']/s5['sd_dev']['rtd']),0),
 DTPMAX_B=f(s5['pareado_falla']['dTpmax_media'],2), DTPMAX_EE=f(s5['pareado_falla']['dTpmax_ee'],3), DQ=f(s5['pareado_falla']['dQ_media_W'],1),
 DQN=f(s5['pareado_normal']['dQ_media_W'],1), DENERG=f(100*(ph['B|normal']['energia_kWh_t']/ph['A|normal']['energia_kWh_t']-1),0),
 PAL_A=f(100*ph['A|falla']['p_alerta'],0), PAL_B=f(100*ph['B|falla']['p_alerta'],0),
 CV100=f(100*cv[0]['p_alerta'],0), CV100E=f(100*1.96*cv[0]['ee_p'],0), CV800=f(100*cv[3]['p_alerta'],0), CV800E=f(100*1.96*cv[3]['ee_p'],1),
 P95_100E=f(1.96*cv[0]['ee_p95'],2), P95_800E=f(1.96*cv[3]['ee_p95'],3), BOUND=f(100*cv[3]['cota_p_exc_95'],2),
 NTC_OVER=f(100*tc['ntc|estable']['p_exceso_ancho2'],1), MM6P_COV=f(tc['fusion_mm6|perturbación']['cobertura'],2), MM6S_COV=f(tc['fusion_mm6|estable']['cobertura'],2),
 MM6P_W=f(tc['fusion_mm6|perturbación']['ancho_emp'],2), MM6S=f(s5['sd_dev']['fusion_mm6'],2),
)
tex = open('report/plantilla_e2.tex').read()
for k, val in N.items():
    if k == 'ST': continue
    tex = tex.replace('@@' + k + '@@', str(val))
st = N['ST']
for k, key in (('S_RTD_T', 'rtd +tolerancias'), ('S_RTD_B', 'rtd +sesgo'), ('S_RTD_N', 'rtd +ruido'), ('S_NTC_T', 'ntc +tolerancias'), ('S_NTC_B', 'ntc +sesgo'), ('S_NTC_N', 'ntc +ruido'), ('S_W', 'pared sesgo+ruido')):
    tex = tex.replace('@@' + k + '@@', f(st[key]['sd'], 2))
open('report/informe_e2.tex', 'w').write(tex)
import re; print(re.findall(r'@@\w+@@', tex))
