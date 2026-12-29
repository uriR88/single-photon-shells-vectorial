import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

os.makedirs("figs", exist_ok=True)


def build_vector_matrix(pos):
    """
    Construye la matriz vectorial 3N x 3N (Gamma_0 = 1) de dipolos acoplados en 3D.
    pos: array (N, 3) en unidades adimensionales k * r.
    """
    N = len(pos)
    M = np.zeros((3 * N, 3 * N), dtype=np.complex128)
    I3 = np.eye(3, dtype=np.complex128)

    for i in range(N):
        M[3*i:3*i+3, 3*i:3*i+3] = -0.5 * I3
        for j in range(i + 1, N):
            r_vec = pos[i] - pos[j]
            x = np.linalg.norm(r_vec)
            r_hat = r_vec / x
            rr = np.outer(r_hat, r_hat)

            P = 1.0 + 1j / x - 1.0 / (x**2)
            Q = -1.0 - 3j / x + 3.0 / (x**2)
            block = 0.75j * (np.exp(1j * x) / x) * (P * I3 + Q * rr)

            M[3*i:3*i+3, 3*j:3*j+3] = block
            M[3*j:3*j+3, 3*i:3*i+3] = block
    return M


def analytic_two_atoms_vector(x):
    """Formulas analiticas exactas (Gamma_0 = 1) para polarizacion perp (x2) y par (x1)."""
    # Perpendicular (dipolos lado a lado, multiplicidad 2)
    g_perp = 1.5 * (np.sin(x)/x + np.cos(x)/(x**2) - np.sin(x)/(x**3))
    d_perp = 0.75 * (np.cos(x)/x - np.sin(x)/(x**2) - np.cos(x)/(x**3))

    # Paralela (dipolos cabeza con cola, multiplicidad 1)
    g_par = 3.0 * (np.sin(x)/(x**3) - np.cos(x)/(x**2))
    d_par = 1.5 * (np.cos(x)/(x**3) + np.sin(x)/(x**2))

    # Escalar de referencia
    g_sca = np.sin(x) / x
    d_sca = 0.5 * np.cos(x) / x

    return {
        "G_perp_p": 1.0 + g_perp, "G_perp_m": 1.0 - g_perp,
        "D_perp_p": -d_perp,      "D_perp_m": +d_perp,
        "G_par_p":  1.0 + g_par,  "G_par_m":  1.0 - g_par,
        "D_par_p":  -d_par,       "D_par_m":  +d_par,
        "G_sca_p":  1.0 + g_sca,  "G_sca_m":  1.0 - g_sca,
        "D_sca_p":  -d_sca,       "D_sca_m":  +d_sca,
    }


def match_eigenvalues_error(ev_num, ev_ana):
    """Empareja los 6 autovalores complejos optimamente y devuelve el error maximo."""
    cost = np.abs(ev_num[:, None] - ev_ana[None, :])
    row_ind, col_ind = linear_sum_assignment(cost)
    return float(np.max(cost[row_ind, col_ind]))


def main():
    # ==========================================================
    # 1. VALIDACION ANALITICA EN TODO EL RANGO kr in [0.1, 20.0]
    # ==========================================================
    kr_grid = np.linspace(0.1, 20.0, 300)
    max_err_eig = 0.0
    max_err_trace = 0.0
    max_err_avg = 0.0
    max_err_rot = 0.0

    # Eje 3D arbitrario para probar invariancia rotacional
    u_rot = np.array([1.0, 2.0, -3.0])
    u_rot /= np.linalg.norm(u_rot)

    for x in kr_grid:
        # Dos atomos sobre el eje z
        pos_z = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, x]])
        Mz = build_vector_matrix(pos_z)
        ev_num = np.linalg.eigvals(Mz)

        ana = analytic_two_atoms_vector(x)
        # Reconstruimos los 6 autovalores complejos analiticos: lambda = -Gamma/2 - i*Delta
        lam_perp_p = -0.5 * ana["G_perp_p"] - 1j * ana["D_perp_p"]
        lam_perp_m = -0.5 * ana["G_perp_m"] - 1j * ana["D_perp_m"]
        lam_par_p  = -0.5 * ana["G_par_p"]  - 1j * ana["D_par_p"]
        lam_par_m  = -0.5 * ana["G_par_m"]  - 1j * ana["D_par_m"]
        ev_ana = np.array([lam_perp_p, lam_perp_p, lam_perp_m, lam_perp_m,
                           lam_par_p, lam_par_m])

        max_err_eig = max(max_err_eig, match_eigenvalues_error(ev_num, ev_ana))
        gammas = -2.0 * np.real(ev_num)
        max_err_trace = max(max_err_trace, abs(np.sum(gammas) - 6.0) / 6.0)

        # Identidad de promedio isotropico: (1/3) Tr(M_12) == M_12^escalar
        avg_block = np.trace(Mz[0:3, 3:6]) / 3.0
        sca_ref = 0.5j * np.exp(1j * x) / x
        max_err_avg = max(max_err_avg, abs(avg_block - sca_ref))

        # Prueba de invariancia rotacional (eje 3D arbitrario)
        pos_rot = np.array([[0.0, 0.0, 0.0], x * u_rot])
        ev_rot = np.linalg.eigvals(build_vector_matrix(pos_rot))
        max_err_rot = max(max_err_rot, match_eigenvalues_error(ev_rot, ev_ana))

    print("=== VALIDACION VECTORIAL 2 ATOMOS (6x6) en kr in [0.1, 20.0] ===")
    print(f"Error maximo autovalores (eje z)     : {max_err_eig:.3e}")
    print(f"Error maximo invariancia rotacional  : {max_err_rot:.3e}")
    print(f"Error maximo regla de suma (Sum=6)   : {max_err_trace:.3e}")
    print(f"Error identidad promedio -> escalar  : {max_err_avg:.3e}")

    # Chequeo puntual de limites fisicos
    print("\n=== LIMITES FISICOS (Gamma_0 = 1) ===")
    for label, x_val in [("Campo cercano (kr=0.05)", 0.05),
                         ("Zona intermedia (kr=pi)", np.pi),
                         ("Campo lejano (kr=100)", 100.0)]:
        a = analytic_two_atoms_vector(x_val)
        print(f"{label:24s} | G+_perp={a['G_perp_p']:.5f}, G-_perp={a['G_perp_m']:.5f} | "
              f"G+_par={a['G_par_p']:.5f}, G-_par={a['G_par_m']:.5f} | "
              f"D+_perp={a['D_perp_p']:+.3e}, D+_par={a['D_par_p']:+.3e}")

    # ==========================================================
    # 2. GRAFICA COMPARATIVA: VECTORIAL (perp, par) VS ESCALAR
    # ==========================================================
    x_plot = np.linspace(0.25, 16.0, 500)
    a = analytic_two_atoms_vector(x_plot)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=140)

    # Panel 1: Tasas de decaimiento
    ax = axes[0]
    ax.plot(x_plot, a["G_perp_p"], color="#1f77b4", lw=2.0, label=r"$\Gamma_+^\perp$ (lado a lado)")
    ax.plot(x_plot, a["G_perp_m"], color="#1f77b4", lw=1.5, ls="--", label=r"$\Gamma_-^\perp$")
    ax.plot(x_plot, a["G_par_p"],  color="#d62728", lw=2.0, label=r"$\Gamma_+^\parallel$ (cabeza-cola)")
    ax.plot(x_plot, a["G_par_m"],  color="#d62728", lw=1.5, ls="--", label=r"$\Gamma_-^\parallel$")
    ax.plot(x_plot, a["G_sca_p"],  color="black",   lw=1.4, ls=":", label=r"$\Gamma_\pm^{\mathrm{escalar}}$")
    ax.plot(x_plot, a["G_sca_m"],  color="black",   lw=1.4, ls=":")
    ax.axhline(1.0, color="gray", lw=0.9, ls="-.")
    ax.set_xlabel(r"$kr$")
    ax.set_ylabel(r"Tasa normalizada $\Gamma_\pm / \Gamma_0$")
    ax.set_title(r"Tasas de decaimiento: Vectorial ($\perp, \parallel$) vs Escalar")
    ax.set_ylim(-0.05, 2.15)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=8.5, ncol=2)

    # Panel 2: Corrimientos de frecuencia (magnitud en escala log)
    ax = axes[1]
    x_log = np.geomspace(0.1, 15.0, 400)
    al = analytic_two_atoms_vector(x_log)
    ax.plot(x_log, np.abs(al["D_par_p"]),  color="#d62728", lw=2.0,
            label=r"$|\Delta_\pm^\parallel|$ ($\sim 3/(2(kr)^3)$)")
    ax.plot(x_log, np.abs(al["D_perp_p"]), color="#1f77b4", lw=2.0,
            label=r"$|\Delta_\pm^\perp|$ ($\sim 3/(4(kr)^3)$)")
    ax.plot(x_log, np.abs(al["D_sca_p"]),  color="black",   lw=1.8, ls="--",
            label=r"$|\Delta_\pm^{\mathrm{escalar}}|$ ($\sim 1/(2kr)$)")
    # Guias de pendiente 1/(kr)^3 y 1/(kr)
    ax.plot(x_log[:120], 1.5 / (x_log[:120]**3), ":", color="#d62728", alpha=0.6)
    ax.plot(x_log[:120], 0.5 / x_log[:120],      ":", color="black",   alpha=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$kr$")
    ax.set_ylabel(r"Corrimiento dipolar $|\Delta_\pm| / \Gamma_0$")
    ax.set_title(r"Explosión de campo cercano: $1/(kr)^3$ vs $1/(kr)$")
    ax.set_ylim(1e-3, 2e3)
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    out_path = "figs/two_atoms_vector.png"
    plt.savefig(out_path, dpi=200)
    print(f"\nFigura guardada en: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()