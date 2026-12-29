import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import spherical_jn
from scipy.integrate import quad

os.makedirs("figs", exist_ok=True)


def sample_uniform_sphere(N, kR, rng):
    """Genera N posiciones uniformes en una esfera de radio kR (en unidades de k*r)."""
    r = kR * np.cbrt(rng.uniform(0.0, 1.0, N))
    cos_th = rng.uniform(-1.0, 1.0, N)
    sin_th = np.sqrt(1.0 - cos_th**2)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)
    return np.column_stack((r * sin_th * np.cos(phi),
                            r * sin_th * np.sin(phi),
                            r * cos_th))


def build_scalar_matrix(pos):
    """Construye la matriz escalar N x N (Gamma_0 = 1): M_ij = (i/2) * exp(i kr_ij) / kr_ij."""
    diff = pos[:, None, :] - pos[None, :, :]
    kr = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(kr, 1.0)
    kr = np.maximum(kr, 1e-12)
    M = 0.5j * np.exp(1j * kr) / kr
    np.fill_diagonal(M, -0.5 + 0.0j)
    return M


def timed_dicke_rate(pos, M):
    """Tasa inicial Gamma_TD / Gamma_0 del estado timed-Dicke (onda plana en +z)."""
    N = len(pos)
    c = np.exp(1j * pos[:, 2]) / np.sqrt(N)
    return float(-2.0 * np.real(np.vdot(c, M @ c)))


def timed_dicke_sphere_analytic(N, kR):
    """Solucion analitica en el limite continuo para esfera uniforme de radio kR."""
    integrand = lambda u: 0.0 if u == 0.0 else (spherical_jn(1, u) ** 2) / u
    val, _ = quad(integrand, 0.0, 2.0 * kR, limit=200)
    return 1.0 + (N - 1) * (9.0 / (2.0 * kR**2)) * val


def main():
    rng = np.random.default_rng(42)

    # ==========================================================
    # 1. TABLA DE ESTABILIDAD Y TIEMPOS HASTA N = 500
    # ==========================================================
    print("=== PRUEBA DE ESTABILIDAD (R/lambda = 0.01, limite de Dicke) ===")
    print(f"{'N':>5} | {'Gmax_Re/N':>10} | {'G_TD/N':>10} | {'Gmax_Comp/N':>11} | {'Err_Traza':>10} | {'t_eig(s)':>8}")
    print("-" * 70)
    kR_dicke = 2.0 * np.pi * 0.01
    for N in [10, 50, 100, 200, 300, 500]:
        pos = sample_uniform_sphere(N, kR_dicke, rng)
        M = build_scalar_matrix(pos)

        t0 = time.perf_counter()
        evals_comp = np.linalg.eigvals(M)
        t_eig = time.perf_counter() - t0

        gammas_comp = -2.0 * np.real(evals_comp)
        gammas_real = -2.0 * np.linalg.eigvalsh(M.real)
        g_td = timed_dicke_rate(pos, M)
        err_traza = abs(np.sum(gammas_comp) - N) / N

        print(f"{N:5d} | {np.max(gammas_real)/N:10.6f} | {g_td/N:10.6f} | "
              f"{np.max(gammas_comp)/N:11.6f} | {err_traza:10.2e} | {t_eig:8.4f}")

    # ==========================================================
    # 2. PANEL 1: N = 50, COMPARACION DE LAS 3 TASAS VS R/lambda
    # ==========================================================
    r_over_lam = np.geomspace(0.01, 3.0, 24)
    kR_vals = 2.0 * np.pi * r_over_lam
    N_ref = 50
    n_real = 15

    gmax_re_mean, gmax_re_std = [], []
    gmax_co_mean, gmax_co_std = [], []
    gtd_mean, gtd_std = [], []
    gtd_ana = [timed_dicke_sphere_analytic(N_ref, kR) for kR in kR_vals]

    for kR in kR_vals:
        re_list, co_list, td_list = [], [], []
        for _ in range(n_real):
            pos = sample_uniform_sphere(N_ref, kR, rng)
            M = build_scalar_matrix(pos)
            re_list.append(np.max(-2.0 * np.linalg.eigvalsh(M.real)))
            co_list.append(np.max(-2.0 * np.real(np.linalg.eigvals(M))))
            td_list.append(timed_dicke_rate(pos, M))
        gmax_re_mean.append(np.mean(re_list)); gmax_re_std.append(np.std(re_list))
        gmax_co_mean.append(np.mean(co_list)); gmax_co_std.append(np.std(co_list))
        gtd_mean.append(np.mean(td_list));     gtd_std.append(np.std(td_list))

    # ==========================================================
    # 3. PANEL 2: ESCALADO CON N (N = 10, 50, 100, 200)
    # ==========================================================
    r_over_lam_N = np.geomspace(0.01, 3.0, 18)
    kR_vals_N = 2.0 * np.pi * r_over_lam_N
    N_list = [10, 50, 100, 200]
    curves_td_norm = {}
    curves_re_norm = {}

    for N in N_list:
        reps = 10 if N <= 100 else 5
        td_norm, re_norm = [], []
        for kR in kR_vals_N:
            td_tmp, re_tmp = [], []
            for _ in range(reps):
                pos = sample_uniform_sphere(N, kR, rng)
                M = build_scalar_matrix(pos)
                td_tmp.append(timed_dicke_rate(pos, M) / N)
                re_tmp.append(np.max(-2.0 * np.linalg.eigvalsh(M.real)) / N)
            td_norm.append(np.mean(td_tmp))
            re_norm.append(np.mean(re_tmp))
        curves_td_norm[N] = np.array(td_norm)
        curves_re_norm[N] = np.array(re_norm)

    # ==========================================================
    # 4. PANEL 3: COLAPSO DE LOS N-1 MODOS OSCUROS (N = 50)
    # ==========================================================
    spectra = {}
    for rl in [0.01, 0.3, 2.0]:
        pos = sample_uniform_sphere(N_ref, 2.0 * np.pi * rl, rng)
        M = build_scalar_matrix(pos)
        g_sorted = np.sort(-2.0 * np.linalg.eigvalsh(M.real))[::-1]
        spectra[rl] = np.maximum(g_sorted, 1e-12)  # piso para escala log

    # ==========================================================
    # GRAFICADO (3 PANELES - FIGURA DE COMPUERTA 1)
    # ==========================================================
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)

    # Panel 1
    ax = axes[0]
    ax.errorbar(r_over_lam, gmax_re_mean, yerr=gmax_re_std, fmt="o-", ms=4, lw=1.8,
                color="#1f77b4", label=r"$\Gamma_{\max}/\Gamma_0$ (solo $\mathrm{Re}(M)$)")
    ax.errorbar(r_over_lam, gtd_mean, yerr=gtd_std, fmt="s-", ms=4, lw=1.8,
                color="#d62728", label=r"$\Gamma_{\mathrm{TD}}/\Gamma_0$ (numérico)")
    ax.plot(r_over_lam, gtd_ana, "--", lw=1.6, color="black",
            label=r"$\Gamma_{\mathrm{TD}}$ analítico (continuo)")
    ax.errorbar(r_over_lam, gmax_co_mean, yerr=gmax_co_std, fmt="^-", ms=4, lw=1.5,
                color="#2ca02c", label=r"$\Gamma_{\max}/\Gamma_0$ ($M$ compleja)")
    ax.axhline(N_ref, color="gray", ls=":", lw=1.1, label=rf"Dicke ($N={N_ref}$)")
    ax.axhline(1.0, color="gray", ls="-.", lw=1.0, alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$R / \lambda$")
    ax.set_ylabel(r"Tasa normalizada $\Gamma / \Gamma_0$")
    ax.set_title(rf"Validación Dicke y timed-Dicke ($N={N_ref}$)")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(fontsize=8, loc="lower left")

    # Panel 2
    ax = axes[1]
    colors = ["#9467bd", "#1f77b4", "#ff7f0e", "#d62728"]
    for N, col in zip(N_list, colors):
        ax.plot(r_over_lam_N, curves_re_norm[N], "-", lw=1.8, color=col,
                label=rf"$N={N}$ ($\Gamma_{{\max}}^{{\mathrm{{Re}}}}/N$)")
        ax.plot(r_over_lam_N, curves_td_norm[N], "--", lw=1.4, color=col, alpha=0.85)
    ax.axhline(1.0, color="black", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$R / \lambda$")
    ax.set_ylabel(r"$\Gamma / (N \Gamma_0)$")
    ax.set_title(r"Convergencia a Dicke ($N=10\text{--}200$, — $\Gamma_{\max}^{\mathrm{Re}}$, -- $\Gamma_{\mathrm{TD}}$)")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel 3
    ax = axes[2]
    idx = np.arange(1, N_ref + 1)
    for rl, col, mk in [(0.01, "#d62728", "o"), (0.3, "#ff7f0e", "s"), (2.0, "#1f77b4", "^")]:
        ax.plot(idx, spectra[rl], marker=mk, ms=3.5, lw=1.3, color=col,
                label=rf"$R/\lambda = {rl}$")
    ax.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.7, label=r"Átomo aislado ($\Gamma_0$)")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 100)
    ax.set_xlabel("Índice de modo ordenado $n$")
    ax.set_ylabel(r"$\Gamma_n / \Gamma_0$ (matriz $\mathrm{Re}(M)$)")
    ax.set_title(rf"Espectro completo ($N={N_ref}$): 1 modo vs $N-1$ oscuros")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    out_path = "figs/compuerta1_dicke.png"
    plt.savefig(out_path, dpi=200)
    print(f"\nFigura guardada en: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()