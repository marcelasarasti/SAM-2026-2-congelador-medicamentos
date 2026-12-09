"""Modelo térmico nominal (separata, secciones 1-2) y discretización exacta por modo de puerta."""
import numpy as np
from scipy.linalg import expm

NOM = dict(Ca=6000., Cp=60000., Cw=30000., Gaw=8., Gap=3., Gwe=0.8, Gs=0.15, Gd=12.)
X0_NOM = np.array([-25., -25., -20.45])
H = np.array([[1., 0, 0], [1., 0, 0], [0, 0, 1.]])


def continuous(d, p=NOM):
    """A(d), B(d) de la ecuación (4). u = [qc, Te]."""
    g = p['Gs'] + p['Gd'] * d
    Ca, Cp, Cw, Gaw, Gap, Gwe = (p[k] for k in ('Ca', 'Cp', 'Cw', 'Gaw', 'Gap', 'Gwe'))
    A = np.array([[-(Gaw + Gap + g) / Ca, Gap / Ca, Gaw / Ca],
                  [Gap / Cp, -Gap / Cp, 0.],
                  [Gaw / Cw, 0., -(Gwe + Gaw) / Cw]])
    B = np.array([[-1. / Ca, g / Ca], [0., 0.], [0., Gwe / Cw]])
    return A, B


def discretize(d, dt=10., p=NOM):
    """Discretización exacta (Van Loan, sin invertir A): F=e^{A dt}, B_Δ=∫e^{Aτ}B dτ."""
    A, B = continuous(d, p)
    M = np.zeros((5, 5)); M[:3, :3] = A; M[:3, 3:] = B
    E = expm(M * dt)
    return E[:3, :3], E[:3, 3:]


def observability_matrix(F, Hm=H, n=3):
    return np.vstack([Hm @ np.linalg.matrix_power(F, k) for k in range(n)])


def simulate_model(x0, qc, te, door, dt=10., sub=1, p=NOM, method='exact'):
    """Propaga el modelo nominal con qc(k), Te(k), puerta(k) constantes por intervalo (pruebas físicas).
    method='rk4' integra con paso dt/sub; 'exact' usa la discretización exacta."""
    x = np.array(x0, float); out = [x.copy()]
    for k in range(len(qc)):
        u = np.array([qc[k], te])
        if method == 'exact':
            F, Bd = discretize(door[k], dt, p); x = F @ x + Bd @ u
        else:
            A, B = continuous(door[k], p); h = dt / sub
            f = lambda y: A @ y + B @ u
            for _ in range(sub):
                k1 = f(x); k2 = f(x + h * k1 / 2); k3 = f(x + h * k2 / 2); k4 = f(x + h * k3)
                x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        out.append(x.copy())
    return np.array(out)
