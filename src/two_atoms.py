import numpy as np
import matplotlib.pyplot as plt
from scipy.special import spherical_jn, spherical_yn

Gamma_0 = 1.0
v = 1.0 / np.sqrt(2.0)
v_plus = v * np.array([1.0, 1.0], dtype=complex)
v_minus = v * np.array([1.0, -1.0], dtype=complex)


def evaluar_dos_atomos(kr, gamma_0=Gamma_0):
    a = 1j * (gamma_0 * np.exp(1j * kr)) / (2.0 * kr)
    M = np.array([
        [-gamma_0 / 2.0, a],
        [a, -gamma_0 / 2.0]
    ], dtype=complex)

    lambda_plus = (M @ v_plus)[0] / v_plus[0]
    lambda_minus = (M @ v_minus)[0] / v_minus[0]

    gamma_plus_num = -2.0 * np.real(lambda_plus)
    gamma_minus_num = -2.0 * np.real(lambda_minus)
    delta_plus_num = np.imag(lambda_plus)
    delta_minus_num = np.imag(lambda_minus)

    gamma_plus_ana = gamma_0 * (1.0 + np.sin(kr) / kr)
    gamma_minus_ana = gamma_0 * (1.0 - np.sin(kr) / kr)
    delta_plus_ana = +(gamma_0 / 2.0) * (np.cos(kr) / kr)
    delta_minus_ana = -(gamma_0 / 2.0) * (np.cos(kr) / kr)

    return {
        "gamma_num": (gamma_plus_num, gamma_minus_num),
        "gamma_ana": (gamma_plus_ana, gamma_minus_ana),
        "delta_num": (delta_plus_num, delta_minus_num),
        "delta_ana": (delta_plus_ana, delta_minus_ana),
    }


# 1. Barrido y chequeo de error < 1e-10
krs = np.linspace(0.05, 20.0, 500)
err_gamma_plus = []
err_gamma_minus = []
err_delta_plus = []
err_delta_minus = []

for val in krs:
    res = evaluar_dos_atomos(val)
    err_gamma_plus.append(abs(res["gamma_num"][0] - res["gamma_ana"][0]))
    err_gamma_minus.append(abs(res["gamma_num"][1] - res["gamma_ana"][1]))
    err_delta_plus.append(abs(res["delta_num"][0] - res["delta_ana"][0]))
    err_delta_minus.append(abs(res["delta_num"][1] - res["delta_ana"][1]))

max_err = max(
    np.max(err_gamma_plus),
    np.max(err_gamma_minus),
    np.max(err_delta_plus),
    np.max(err_delta_minus),
)
print(f"Error máximo en [0.05, 20.0]: {max_err:.3e}")
assert max_err < 1e-10, f"Error superó 1e-10: {max_err}"

# 2. Límites y cruce en kr = pi
for etiqueta, punto in [("kr -> 0 (1e-4)", 1e-4), ("kr = pi", np.pi), ("kr -> inf (1e4)", 1e4)]:
    res = evaluar_dos_atomos(punto)
    gp, gm = res["gamma_ana"]
    dp, dm = res["delta_ana"]
    print(f"{etiqueta:16s} | Gamma+={gp:.6f}, Gamma-={gm:.6f} | Delta+={dp:.6e}, Delta-={dm:.6e}")