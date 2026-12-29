import os
import time
import numpy as np
import matplotlib.pyplot as plt
from n_atoms_scalar import sample_shell, build_scalar_matrix
from n_atoms_vector import build_vector_matrix_fast


def _media_sem(arr):
    m = np.mean(arr, axis=0)
    s = np.std(arr, axis=0, ddof=1) / np.sqrt(arr.shape[0])
    return m, s


def correr_dinamica_pt(
    N=100,
    b0_esc=30.0,
    etas=(0.0, 0.5, 0.8, 0.9),
    kr_min=0.3,
    n_real=15,
    seed=202619,
):
    os.makedirs("data", exist_ok=True)
    os.makedirs("figs", exist_ok=True)

    R0 = np.sqrt(6.0 * N / b0_esc)
    n_lam3 = 6.0 * (np.pi**2) * N / (R0**3)
    t_vals = np.concatenate([[0.0], np.geomspace(0.05, 120.0, 120)])
    n_e, n_t = len(etas), len(t_vals)

    P_esc = np.empty((n_e, n_real, n_t))
    P_vec_tr = np.empty((n_e, n_real, n_t))
    P_vec_rad = np.empty((n_e, n_real, n_t))

    gtd_esc = np.empty((n_e, n_real))
    gtd_tr = np.empty((n_e, n_real))
    gtd_rad = np.empty((n_e, n_real))

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    max_err_traza = 0.0
    max_err_solve = 0.0
    min_gamma_vec = np.inf

    idx_chk = [int(np.argmin(np.abs(t_vals - tv))) for tv in (1.0, 10.0, 30.0, 80.0)]

    print(
        f"=== DINAMICA TEMPORAL P(t) ESCALAR VS VECTORIAL ===\n"
        f"N={N}, b0_esc={b0_esc:.1f} (b0_vec={1.5*b0_esc:.1f}, n*lam^3={n_lam3:.1f}), "
        f"kr_min={kr_min}, n_real={n_real}\n"
    )

    for ie, eta in enumerate(etas):
        R_ext = R0 / np.cbrt(1.0 - eta**3)
        for ir in range(n_real):
            pos = sample_shell(N, R_ext, eta=eta, r_min=kr_min, rng=rng)
            fase = np.exp(1j * pos[:, 2]) / np.sqrt(N)

            # --- Modelo escalar ---
            M_e = build_scalar_matrix(pos)
            le, ve = np.linalg.eig(M_e)
            ge = -2.0 * np.real(le)
            max_err_traza = max(max_err_traza, abs(np.sum(ge) - N))

            gtd_esc[ie, ir] = -2.0 * np.real(np.vdot(fase, M_e @ fase))
            a_e = np.linalg.solve(ve, fase)
            exp_e = np.exp(le[:, None] * t_vals[None, :])
            p_e = np.sum(np.abs(ve @ (a_e[:, None] * exp_e)) ** 2, axis=0)
            assert abs(p_e[0] - 1.0) < 1e-8
            P_esc[ie, ir] = p_e

            # --- Modelo vectorial (3N x 3N, mismas posiciones) ---
            M_v = build_vector_matrix_fast(pos)
            lv, vv = np.linalg.eig(M_v)
            gv = -2.0 * np.real(lv)
            max_err_traza = max(max_err_traza, abs(np.sum(gv) - 3.0 * N))
            min_gamma_vec = min(min_gamma_vec, float(np.min(gv)))

            # Tres estados iniciales: onda plana x, onda plana y, y prueba radial
            C0 = np.zeros((3 * N, 3), dtype=np.complex128)
            C0[0::3, 0] = fase
            C0[1::3, 1] = fase

            r_norm = np.linalg.norm(pos, axis=1, keepdims=True)
            u_rad = np.divide(pos, r_norm, out=np.zeros_like(pos), where=r_norm > 0)
            c0_rad = (u_rad * fase[:, None]).reshape(3 * N)
            c0_rad /= np.linalg.norm(c0_rad)
            C0[:, 2] = c0_rad

            MC0 = M_v @ C0
            g_x = -2.0 * np.real(np.vdot(C0[:, 0], MC0[:, 0]))
            g_y = -2.0 * np.real(np.vdot(C0[:, 1], MC0[:, 1]))
            gtd_tr[ie, ir] = 0.5 * (g_x + g_y)
            gtd_rad[ie, ir] = -2.0 * np.real(np.vdot(C0[:, 2], MC0[:, 2]))

            av = np.linalg.solve(vv, C0)
            max_err_solve = max(max_err_solve, float(np.max(np.abs(vv @ av - C0))))
            exp_v = np.exp(lv[:, None] * t_vals[None, :])

            px = np.sum(np.abs(vv @ (av[:, 0:1] * exp_v)) ** 2, axis=0)
            py = np.sum(np.abs(vv @ (av[:, 1:2] * exp_v)) ** 2, axis=0)
            pr = np.sum(np.abs(vv @ (av[:, 2:3] * exp_v)) ** 2, axis=0)
            p_tr = 0.5 * (px + py)

            assert abs(p_tr[0] - 1.0) < 1e-8 and abs(pr[0] - 1.0) < 1e-8
            P_vec_tr[ie, ir] = p_tr
            P_vec_rad[ie, ir] = pr

        me = np.mean(P_esc[ie], axis=0)
        mt = np.mean(P_vec_tr[ie], axis=0)
        mr = np.mean(P_vec_rad[ie], axis=0)
        print(
            f"eta={eta:.1f} | G_TD: ESC={np.mean(gtd_esc[ie]):.2f} VEC_tr={np.mean(gtd_tr[ie]):.2f} VEC_rad={np.mean(gtd_rad[ie]):.2f}\n"
            f"        P(t) ESC     [1,10,30,80]: {[round(float(me[i]), 5) for i in idx_chk]}\n"
            f"        P(t) VEC_tr  [1,10,30,80]: {[round(float(mt[i]), 5) for i in idx_chk]}\n"
            f"        P(t) VEC_rad [1,10,30,80]: {[round(float(mr[i]), 5) for i in idx_chk]}"
        )

    print(
        f"\nTiempo total: {time.perf_counter() - t0:.1f} s | "
        f"max_err_traza={max_err_traza:.2e} | max_err_solve={max_err_solve:.2e} | "
        f"min_gamma_vec={min_gamma_vec:.4e}"
    )

    out_npz = f"data/sweep_pt_N{N}_b{int(b0_esc)}.npz"
    np.savez(
        out_npz,
        N=N,
        b0_esc=b0_esc,
        kr_min=kr_min,
        n_real=n_real,
        etas=np.array(etas),
        t_vals=t_vals,
        P_esc=P_esc,
        P_vec_tr=P_vec_tr,
        P_vec_rad=P_vec_rad,
        gtd_esc=gtd_esc,
        gtd_tr=gtd_tr,
        gtd_rad=gtd_rad,
    )
    print(f"Datos guardados en: {out_npz}")

    # =========================================================================
    # FIGURA 1: Escalar vs Vectorial (onda plana transversal) para las 4 etas
    # =========================================================================
    colores = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    fig1, ax1 = plt.subplots(figsize=(9.6, 5.4), dpi=150)

    ax1.plot(t_vals, np.exp(-t_vals), color="gray", ls=":", lw=1.4, label=r"Átomo aislado $e^{-\Gamma_0 t}$")
    for ie, eta in enumerate(etas):
        c = colores[ie % len(colores)]
        mv, sv = _media_sem(P_vec_tr[ie])
        me, se = _media_sem(P_esc[ie])

        ax1.plot(t_vals, mv, color=c, lw=2.2, label=rf"Vectorial transv. $\eta={eta:.1f}$")
        ax1.fill_between(t_vals, np.maximum(mv - sv, 1e-7), mv + sv, color=c, alpha=0.14)
        ax1.plot(t_vals, me, color=c, lw=1.4, ls="--", alpha=0.82, label=rf"Escalar $\eta={eta:.1f}$")

    ax1.set_yscale("log")
    ax1.set_xlim(0.0, 100.0)
    ax1.set_ylim(1e-4, 1.3)
    ax1.set_xlabel(r"Tiempo adimensional $\Gamma_0 t$", fontsize=10.5)
    ax1.set_ylabel(r"Población sobreviviente $\langle P(t) \rangle$", fontsize=10.5)
    ax1.set_title(
        rf"Dinámica $P(t)$ — Escalar vs. Vectorial ($N={N}$, $b_0^{{\mathrm{{esc}}}}={b0_esc:.0f}$, $kr_{{\min}}={kr_min}$, {n_real} real.)",
        fontsize=11.3,
    )
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.8, frameon=True)
    fig1.subplots_adjust(right=0.74, left=0.10, bottom=0.13, top=0.90)

    out_fig1 = f"figs/pt_1_vec_vs_esc_N{N}_b{int(b0_esc)}.png"
    fig1.savefig(out_fig1, dpi=200)
    print(f"Figura 1 guardada en: {out_fig1}")

    # =========================================================================
    # FIGURA 2: Onda plana transversal vs excitacion de prueba radial (eta=0.0 y 0.9)
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(9.6, 5.4), dpi=150)
    ax2.plot(t_vals, np.exp(-t_vals), color="gray", ls=":", lw=1.4, label=r"Átomo aislado $e^{-\Gamma_0 t}$")

    for eta_sel, c in [(0.0, "#1f77b4"), (0.9, "#d62728")]:
        ie = int(np.where(np.isclose(etas, eta_sel))[0][0])
        mt, st = _media_sem(P_vec_tr[ie])
        mr, sr = _media_sem(P_vec_rad[ie])
        me, _ = _media_sem(P_esc[ie])

        ax2.plot(t_vals, mr, color=c, lw=2.3, ls="-", label=rf"VEC prueba radial $\eta={eta_sel:.1f}$")
        ax2.fill_between(t_vals, np.maximum(mr - sr, 1e-7), mr + sr, color=c, alpha=0.16)
        ax2.plot(t_vals, mt, color=c, lw=1.9, ls="-.", label=rf"VEC onda plana transv. $\eta={eta_sel:.1f}$")
        ax2.plot(t_vals, me, color=c, lw=1.2, ls="--", alpha=0.65, label=rf"Escalar $\eta={eta_sel:.1f}$")

    ax2.set_yscale("log")
    ax2.set_xlim(0.0, 100.0)
    ax2.set_ylim(1e-4, 1.3)
    ax2.set_xlabel(r"Tiempo adimensional $\Gamma_0 t$", fontsize=10.5)
    ax2.set_ylabel(r"Población sobreviviente $\langle P(t) \rangle$", fontsize=10.5)
    ax2.set_title(
        rf"Acoplamiento a modos radiales: prueba radial vs. onda plana ($\eta=0.0$ y $0.9$, $N={N}$, $b_0^{{\mathrm{{esc}}}}={b0_esc:.0f}$)",
        fontsize=11.0,
    )
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.6, frameon=True)
    fig2.subplots_adjust(right=0.73, left=0.10, bottom=0.13, top=0.90)

    out_fig2 = f"figs/pt_2_radial_test_N{N}_b{int(b0_esc)}.png"
    fig2.savefig(out_fig2, dpi=200)
    print(f"Figura 2 guardada en: {out_fig2}")

    plt.show()


if __name__ == "__main__":
    correr_dinamica_pt()