import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from sam_e2.twin import *
from sam_e2.chain import *
R = nominal_realization()
def test_equilibrio():
    s = simulate(R, hours=2, x0=[25, 25, 25], q_override=0., no_random_doors=True); assert np.abs(s['x'] - 25).max() < 1e-9
def test_calienta_sin_extraccion_y_retardo():
    s = simulate(R, hours=4, q_override=0., no_random_doors=True)['x'][:, 0, :]
    assert (np.diff(s[:, 0]) > 0).all() and (s[-1, 1] - s[0, 1]) < (s[-1, 0] - s[0, 0])
def test_mayor_extraccion_enfria_mas():
    f = lambda q: simulate(R, hours=2, q_override=q, no_random_doors=True)['x'][-1, 0, 0]
    assert f(250.) < f(100.) < f(0.)
def test_puerta_aporta_calor():
    a = simulate(R, hours=3, q_override=0., no_random_doors=True)['x'][-1, 0, 0]
    b = simulate(R, hours=3, q_override=0., no_random_doors=True, manual=[(100, 1000)])['x'][-1, 0, 0]
    assert b > a
def test_convergencia_paso_lazo_abierto():
    sq = lambda t: 250. if (int(t) // 600) % 2 == 0 else 0.
    ref = simulate(R, dt=.5, hours=3, no_random_doors=True, q_fun=sq)['x']
    ex = simulate(R, dt=1., hours=3, no_random_doors=True, q_fun=sq)['x']; eu = simulate(R, dt=1., hours=3, no_random_doors=True, q_fun=sq, method='euler')['x']
    assert np.abs(ex - ref).max() < 1e-8 and np.abs(eu - ref).max() > 1e-4
def test_termostato_histeresis():
    x = simulate(R, no_random_doors=True)['x'][:, 0, 0]; assert x.min() > -26.1 and x.max() < -23.9
def test_inversion_exacta_ideal():
    T = np.linspace(-50, 0, 11)[:, None]
    for k in ('rtd', 'ntc'): assert np.abs(invert_nominal(k, sensor_R(k, T, R)) - T).max() < 1e-9
def test_saturacion_sensor_abierto():
    assert adc_code('ntc', np.array(1e12)) == 65535 and np.isnan(recon_R('ntc', np.array(65535.)))
def test_calibracion_elimina_sesgo():
    Rr = sample_realizations(3, 500); cal = calibrate(Rr, np.random.default_rng(1)); e = read_calibrated('rtd', np.full((1, 500), -25.), Rr, 0, cal, np.random.default_rng(2))[0] + 25
    assert abs(e.mean()) < .03 and .1 < e.std() < .2
