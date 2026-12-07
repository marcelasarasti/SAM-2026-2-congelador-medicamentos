"""Cadena de medición: sensor -> divisor -> ADC 16 bit -> reconstrucción de V -> inversión; calibración en baños virtuales."""
import numpy as np

VREF, NB = 3.3, 65535
RLIM = dict(rtd=100., ntc=1e5); SD = dict(rtd=.15, ntc=.35, wall=.20)
NOMP = dict(R0=100., alpha=.00385, R25=1e4, beta=3950.)
CAL_BATHS = (-40., -30., -20., -10.); VAL_BATHS = (-35., -25., -15.)


def sensor_R(kind, Ts, R):
    if kind == 'rtd': return R['R0'] * (1 + R['alpha'] * Ts)
    return R['R25'] * np.exp(R['beta'] * (1 / (Ts + 273.15) - 1 / 298.15))


def adc_code(kind, Rs):
    ratio = Rs / (RLIM[kind] + Rs)                      # divisor y ADC comparten Vref: se cancela (ratiométrico)
    return np.clip(np.round(NB * ratio), 0, NB)


def recon_R(kind, n):
    """V reconstruido a partir del código; R_rec = Rlim V/(Vref-V). Código de saturación alta -> NaN (R no recuperable)."""
    V = n * VREF / NB
    with np.errstate(divide='ignore', invalid='ignore'):
        Rr = RLIM[kind] * V / (VREF - V)
    return np.where(n >= NB, np.nan, Rr)


def measure(kind, T, R, col, rng, noise=True):
    """T: temperatura verdadera (…, M). Sesgo por realización + ruido por muestra aplicados ANTES de la conversión."""
    sd = SD[kind]
    Ts = T + R['bias'][:, col] + (rng.normal(0, sd, np.shape(T)) if noise else 0.)
    if kind == 'wall': return Ts
    return recon_R(kind, adc_code(kind, sensor_R(kind, Ts, R)))


def invert_nominal(kind, Rr):
    if kind == 'rtd': return (Rr / NOMP['R0'] - 1) / NOMP['alpha']
    return 1 / (1 / 298.15 + np.log(Rr / NOMP['R25']) / NOMP['beta']) - 273.15


def calibrate(R, rng, n_cal=60, baths=CAL_BATHS, ref_sd=.05):
    """Calibra RTD, NTC y pared por realización. Referencia con error común por baño (σ=0.05 °C).
    Devuelve parámetros calibrados (M,) y la referencia usada."""
    M = R['M']; nb = len(baths); eref = rng.normal(0, ref_sd, (nb, M))
    Tref = np.array(baths)[:, None] + eref
    mean = {'rtd': np.zeros((nb, M)), 'ntc': np.zeros((nb, M)), 'wall': np.zeros((nb, M))}
    for i, Tb in enumerate(baths):
        Tt = np.full((n_cal, M), Tb)
        for kind, col in (('rtd', 0), ('ntc', 1), ('wall', 2)):
            y = measure(kind, Tt, R, col, rng)
            mean[kind][i] = np.nanmean(y, axis=0)
    cal = {}
    x = Tref; xm = x.mean(0); 
    y = mean['rtd']; sl = ((x - xm) * (y - y.mean(0))).sum(0) / ((x - xm) ** 2).sum(0); ic = y.mean(0) - sl * xm
    cal['rtd'] = dict(R0=ic, alpha=sl / ic)
    xn = 1 / (Tref + 273.15) - 1 / 298.15; xnm = xn.mean(0); yn = np.log(mean['ntc']); ynm = yn.mean(0)
    sb = ((xn - xnm) * (yn - ynm)).sum(0) / ((xn - xnm) ** 2).sum(0); cal['ntc'] = dict(beta=sb, lnR25=ynm - sb * xnm)
    cal['wall'] = dict(offset=(mean['wall'] - Tref).mean(0))
    return cal


def invert_cal(kind, y, cal):
    if kind == 'rtd': return (y / cal['rtd']['R0'] - 1) / cal['rtd']['alpha']
    if kind == 'ntc': return 1 / (1 / 298.15 + (np.log(y) - cal['ntc']['lnR25']) / cal['ntc']['beta']) - 273.15
    return y - cal['wall']['offset']


def read_calibrated(kind, T, R, col, cal, rng):
    return invert_cal(kind, measure(kind, T, R, col, rng), cal)


def lsb_degC(kind, T, R):
    """Resolución: ΔT por cuenta (°C/cuenta) con parámetros nominales."""
    h = 1e-3; Rn = {k: np.array(v) for k, v in NOMP.items()}
    f = lambda t: NB * (lambda r: r / (RLIM[kind] + r))(sensor_R(kind, t, Rn))
    return 1. / ((f(T + h) - f(T - h)) / (2 * h))
