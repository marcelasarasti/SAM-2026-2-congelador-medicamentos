"""Pruebas físicas mínimas de la separata (sección 4) sobre el modelo discreto usado por los filtros."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from sam_e3.model import discretize, simulate_model, observability_matrix, H, X0_NOM


def run(x0, q, te=25., door=0., n=360, dt=10.):
    return simulate_model(x0, [q] * n, te, [door] * n, dt)


def test_equilibrio_sin_extraccion():
    x = run([25, 25, 25], 0.)
    assert np.abs(x - 25).max() < 1e-9


def test_calentamiento_sin_refrigeracion():
    x = run([-25, -25, -20.45], 0., n=720)   # 2 h
    assert (np.diff(x[:, 0]) > 0).all() and x[-1, 1] > x[0, 1]


def test_mayor_extraccion_enfria_mas():
    assert run([-25, -25, -20.45], 250.)[-1, 0] < run([-25, -25, -20.45], 100.)[-1, 0] < run([-25, -25, -20.45], 0.)[-1, 0]


def test_puerta_abierta_mas_calor_con_ambiente_caliente():
    assert run([-25, -25, -20.45], 0., door=1., n=6)[-1, 0] > run([-25, -25, -20.45], 0., door=0., n=6)[-1, 0]


def test_retardo_del_producto():
    x = run([-25, -25, -20.45], 0., n=360)
    assert (x[:, 1] - (-25)).max() < (x[:, 0] - (-25)).max()


def test_convergencia_paso_RK4_vs_exacta():
    ex = simulate_model([-25, -25, -20.45], [250.] * 360, 25., [0.] * 360, 10., method='exact')
    errs = [np.abs(simulate_model([-25, -25, -20.45], [250.] * 360, 25., [0.] * 360, 10., sub=s, method='rk4') - ex).max() for s in (1, 2, 5, 10, 20)]
    assert errs[-1] < errs[0] and errs[-1] < 1e-8


def test_observabilidad_rango_completo():
    F, _ = discretize(0.)
    assert np.linalg.matrix_rank(observability_matrix(F)) == 3


def test_F_estable():
    for d in (0., 1.):
        F, _ = discretize(d); assert np.abs(np.linalg.eigvals(F)).max() < 1
