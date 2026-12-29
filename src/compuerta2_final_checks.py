import os
import time
import numpy as np
import matplotlib.pyplot as plt
from n_atoms_scalar import sample_shell, build_scalar_matrix
from n_atoms_vector import build_vector_matrix_fast


def _eval_vec_completo(pos, t_chk=(30.0, 50.0, 80.0)):
    """Una sola diagonalizacion 3N x 3N que devuelve espectro, f_rad y P_tr(t_chk)."""
    N = pos.shape[0]
    M = build_vector_matrix_fast(pos)
    lv, vv = np.linalg.eig(M)
    gv = -2.0 * np.real(lv)
    dv = np.imag(lv)
    err_tr = abs(np.sum(gv) - 3.0 * N)
    assert err_tr < 1e-8, f"Error de traza: {err_tr}"

    vecs_3d = vv.reshape(N, 3, 3 * N)
    p_atom = np.sum(np.abs(vecs_3d) ** 2, axis=1)
    norm_m = np.sum(p_atom, axis=0, keepdims=True)
    p_atom /= norm_m
    pn = 1.0 / np.sum(p_atom ** 2, axis=0)

    r_norm = np.linalg.norm(pos, axis=1, keepdims=True)
    u_rad = np.divide(pos, r_norm, out=np.zeros_like(pos), where=r_norm > 0)
    proj_rad = np.einsum("ja,jan->jn", u_rad, vecs_3d)
    f_rad = np.sum(np.abs(proj_rad) ** 2, axis=0) / norm_m[0]

    # Dinamica onda plana transversal (x e y) en t_chk
    t_arr = np.asarray(t_chk, dtype=float)
    fase = np.exp(1j * pos[:, 2]) / np.sqrt(N)
    C0 = np.zeros((3 * N, 2), dtype=np.complex128)
    C0[0::3, 0] = fase
    C0[1::3, 1] = fase
    av = np.linalg.solve(vv, C0)
    exp_v = np.exp(lv[:, None] * t_arr[None, :])
    px = np.sum(np.abs(vv @ (av[:, 0:1] * exp_v)) ** 2, axis=0)
    py = np.sum(np.abs(vv @ (av[:, 1:2] * exp_v)) ** 2, axis=0)
    P_tr = 0.5 * (px + py)

    return gv, dv, pn, f_rad, P_tr, err_tr


def _eval_esc_espectro(pos):
    N = pos.shape[0]
    M = build_scalar_matrix(pos)
    le, ve = np.linalg.eig(M)
    ge = -2.0 * np.real(le)
    pe = np.abs(ve) ** 2
    pe /= np.sum(pe, axis=0, keepdims=True)
    pne = 1.0 / np.sum(pe ** 2, axis=0)
    return ge, pne


def _m_sem(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return np.nan, np.nan
    if len(a) == 1:
        return float(a[0]), 0.0
    return float(np.mean(a)), float(np.std(a, ddof=1) / np.sqrt(len(a)))


def bloque_convergencia_N150(N=150, b0_esc=30.0, etas=(0.0, 0.5, 0.8, 0.9), kr_min=0.3, n_real=10, seed=1502026):
    R0 = np.sqrt(6.0 * N / b0_esc)
    n_lam3 = 6.0 * (np.pi**2) * N / (R0**3)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    print(
        f"=== 1) CONTROL DE CONVERGENCIA EN N={N} ===\n"
        f"b0_esc={b0_esc:.1f} (b0_vec={1.5*b0_esc:.1f}), kR0={R0:.2f}, n*lam^3={n_lam3:.1f}, "
        f"kr_min={kr_min}, n_real={n_real}\n"
    )

    n_e = len(etas)
    esc_gmax = np.empty((n_e, n_real))
    esc_fcol = np.empty((n_e, n_real))
    vec_gmax = np.empty((n_e, n_real))
    vec_ftot = np.empty((n_e, n_real))
    vec_fcol = np.empty((n_e, n_real))
    vec_frad_loc = np.full((n_e, n_real), np.nan)
    vec_frad_col = np.full((n_e, n_real), np.nan)
    vec_pt30 = np.empty((n_e, n_real))
    vec_pt80 = np.empty((n_e, n_real))
    n_col_tot = np.zeros(n_e, dtype=int)
    max_err = 0.0

    for ie, eta in enumerate(etas):
        R_ext = R0 / np.cbrt(1.0 - eta**3)
        for ir in range(n_real):
            pos = sample_shell(N, R_ext, eta=eta, r_min=kr_min, rng=rng)

            ge, pne = _eval_esc_espectro(pos)
            esc_gmax[ie, ir] = np.max(ge)
            esc_fcol[ie, ir] = np.mean((ge < 0.1) & (pne > 4.0))

            gv, _, pnv, frv, ptr, err = _eval_vec_completo(pos, t_chk=(30.0, 50.0, 80.0))
            max_err = max(max_err, err)

            m_sub = gv < 0.1
            m_loc = m_sub & (pnv <= 4.0)
            m_col = m_sub & (pnv > 4.0)
            n_col_tot[ie] += int(np.sum(m_col))

            vec_gmax[ie, ir] = np.max(gv)
            vec_ftot[ie, ir] = np.mean(m_sub)
            vec_fcol[ie, ir] = np.mean(m_col)
            if np.any(m_loc):
                vec_frad_loc[ie, ir] = np.mean(frv[m_loc])
            if np.any(m_col):
                vec_frad_col[ie, ir] = np.mean(frv[m_col])
            vec_pt30[ie, ir] = ptr[0]
            vec_pt80[ie, ir] = ptr[2]

        mg, sg = _m_sem(vec_gmax[ie])
        mft, _ = _m_sem(vec_ftot[ie])
        mfc, sfc = _m_sem(vec_fcol[ie])
        mfrl, _ = _m_sem(vec_frad_loc[ie])
        mfrc, sfrc = _m_sem(vec_frad_col[ie])
        print(
            f"eta={eta:.1f} | ESC: Gmax={np.mean(esc_gmax[ie]):4.2f} fcol={np.mean(esc_fcol[ie]):.3f} || "
            f"VEC: Gmax={mg:4.2f}+/-{sg:.2f} ftot={mft:.3f} fcol={mfc:.3f}+/-{sfc:.3f} | "
            f"frad(loc)={mfrl:.3f} frad(col,n={n_col_tot[ie]:3d})={mfrc:.3f}+/-{sfrc:.3f} | "
            f"P_tr[30,80]=[{np.mean(vec_pt30[ie]):.5f}, {np.mean(vec_pt80[ie]):.5f}]"
        )

    print(f"Tiempo bloque N={N}: {time.perf_counter() - t0:.1f} s | max_err_traza={max_err:.2e}\n")

    os.makedirs("data", exist_ok=True)
    np.savez(
        f"data/convergencia_N{N}_b{int(b0_esc)}.npz",
        N=N, b0_esc=b0_esc, kr_min=kr_min, n_real=n_real, etas=np.array(etas),
        esc_gmax=esc_gmax, esc_fcol=esc_fcol,
        vec_gmax=vec_gmax, vec_ftot=vec_ftot, vec_fcol=vec_fcol,
        vec_frad_loc=vec_frad_loc, vec_frad_col=vec_frad_col,
        vec_pt30=vec_pt30, vec_pt80=vec_pt80, n_col_tot=n_col_tot,
    )


def bloque_sensibilidad_krmin(
    N=100, b0_esc=30.0, etas=(0.0, 0.9), kr_vals=(0.15, 0.2, 0.3, 0.4, 0.5), n_real=10, seed=302026
):
    R0 = np.sqrt(6.0 * N / b0_esc)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    print(
        f"=== 2) SENSIBILIDAD DEFINITIVA A kr_min (N={N}, b0_esc={b0_esc:.1f}, n_real={n_real}) ==="
    )

    n_e, n_k = len(etas), len(kr_vals)
    gmax = np.empty((n_e, n_k, n_real))
    ftot = np.empty((n_e, n_k, n_real))
    fcol = np.empty((n_e, n_k, n_real))
    frad_col = np.full((n_e, n_k, n_real), np.nan)
    gmin = np.empty((n_e, n_k, n_real))
    dmax = np.empty((n_e, n_k, n_real))
    pt50 = np.empty((n_e, n_k, n_real))
    max_err = 0.0

    for ie, eta in enumerate(etas):
        R_ext = R0 / np.cbrt(1.0 - eta**3)
        print(f"\n--- eta = {eta:.1f} (kR_ext = {R_ext:.2f}) ---")
        for ik, krm in enumerate(kr_vals):
            for ir in range(n_real):
                pos = sample_shell(N, R_ext, eta=eta, r_min=krm, rng=rng)
                gv, dv, pnv, frv, ptr, err = _eval_vec_completo(pos, t_chk=(30.0, 50.0, 80.0))
                max_err = max(max_err, err)

                m_sub = gv < 0.1
                m_col = m_sub & (pnv > 4.0)
                gmax[ie, ik, ir] = np.max(gv)
                ftot[ie, ik, ir] = np.mean(m_sub)
                fcol[ie, ik, ir] = np.mean(m_col)
                if np.any(m_col):
                    frad_col[ie, ik, ir] = np.mean(frv[m_col])
                gmin[ie, ik, ir] = np.min(gv)
                dmax[ie, ik, ir] = np.max(np.abs(dv))
                pt50[ie, ik, ir] = ptr[1]

            teo_floor = (krm ** 2) / 10.0
            mfr, sfr = _m_sem(frad_col[ie, ik])
            print(
                f"  kr_min={krm:.2f} | Gmax={np.mean(gmax[ie,ik]):4.2f} | "
                f"ftot={np.mean(ftot[ie,ik]):.3f} | fcol={np.mean(fcol[ie,ik]):.3f} | "
                f"frad_col={mfr:.3f}+/-{sfr:.3f} | "
                f"Gmin={np.mean(gmin[ie,ik]):.4f} (teo x^2/10={teo_floor:.4f}) | "
                f"max|D|={np.mean(dmax[ie,ik]):6.1f} | P_tr(50)={np.mean(pt50[ie,ik]):.5f}"
            )

    print(f"\nTiempo bloque sensibilidad: {time.perf_counter() - t0:.1f} s | max_err_traza={max_err:.2e}")

    os.makedirs("data", exist_ok=True)
    os.makedirs("figs", exist_ok=True)
    np.savez(
        f"data/sensibilidad_krmin_N{N}_b{int(b0_esc)}.npz",
        N=N, b0_esc=b0_esc, n_real=n_real, etas=np.array(etas), kr_vals=np.array(kr_vals),
        gmax=gmax, ftot=ftot, fcol=fcol, frad_col=frad_col, gmin=gmin, dmax=dmax, pt50=pt50,
    )

    # =========================================================================
    # FIGURA 1: Observables robustos vs kr_min (f_col y <f_rad>_col)
    # =========================================================================
    kr_arr = np.asarray(kr_vals)
    colores = ["#1f77b4", "#d62728"]

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    for ie, eta in enumerate(etas):
        c = colores[ie]
        m_fc = [np.mean(fcol[ie, ik]) for ik in range(n_k)]
        s_fc = [np.std(fcol[ie, ik], ddof=1) / np.sqrt(n_real) for ik in range(n_k)]
        ax1.errorbar(kr_arr, m_fc, yerr=s_fc, color=c, marker="o", lw=2.0, capsize=3, label=rf"$\eta={eta:.1f}$")

        m_fr, s_fr = zip(*[_m_sem(frad_col[ie, ik]) for ik in range(n_k)])
        ax2.errorbar(kr_arr, m_fr, yerr=s_fr, color=c, marker="o", lw=2.0, capsize=3, label=rf"$\eta={eta:.1f}$")

    ax1.set_xlabel(r"Distancia mínima de exclusión $kr_{\min}$")
    ax1.set_ylabel(r"Subradiancia colectiva $f_{\mathrm{col}}$")
    ax1.set_title("Robustez de la subradiancia colectiva")
    ax1.set_ylim(0.0, 0.05)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend()

    ax2.axhline(1.0 / 3.0, color="gray", ls="--", lw=1.2, label="Isotrópico (1/3)")
    ax2.set_xlabel(r"Distancia mínima de exclusión $kr_{\min}$")
    ax2.set_ylabel(r"$\langle f_{\mathrm{rad}} \rangle$ en modos colectivos ($P_n^{\mathrm{at}} > 4$)")
    ax2.set_title("Robustez de la polarización radial colectiva")
    ax2.set_ylim(0.2, 0.8)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend()

    fig1.suptitle(rf"Sensibilidad a $kr_{{\min}}$ — Observables colectivos ($N={N}$, $b_0^{{\mathrm{{esc}}}}={b0_esc:.0f}$, {n_real} real.)", fontsize=11.5)
    plt.tight_layout()
    out1 = f"figs/sensibilidad_1_robustos_N{N}_b{int(b0_esc)}.png"
    fig1.savefig(out1, dpi=200)
    print(f"Guardada: {out1}")

    # =========================================================================
    # FIGURA 2: Escalado del piso de dimeros Gamma_min vs (kr_min)^2 / 10
    # =========================================================================
    fig2, ax = plt.subplots(figsize=(7.6, 5.0), dpi=150)
    kr_line = np.linspace(0.13, 0.54, 100)
    ax.plot(kr_line, (kr_line**2) / 10.0, color="black", ls="--", lw=1.6, label=r"Dímero paralelo teórico: $(kr_{\min})^2 / 10$")
    ax.plot(kr_line, (kr_line**2) / 5.0, color="gray", ls=":", lw=1.4, label=r"Dímero perpendicular teórico: $(kr_{\min})^2 / 5$")

    for ie, eta in enumerate(etas):
        c = colores[ie]
        m_gm = [np.mean(gmin[ie, ik]) for ik in range(n_k)]
        s_gm = [np.std(gmin[ie, ik], ddof=1) / np.sqrt(n_real) for ik in range(n_k)]
        ax.errorbar(kr_arr, m_gm, yerr=s_gm, color=c, marker="o", lw=2.0, capsize=3, label=rf"Simulación $\langle \Gamma_{{\min}} \rangle$ ($\eta={eta:.1f}$)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Distancia mínima de exclusión $kr_{\min}$")
    ax.set_ylabel(r"Tasa mínima del espectro $\langle \Gamma_{\min} \rangle / \Gamma_0$")
    ax.set_title(rf"Control del piso de dímeros frente a $kr_{{\min}}$ ($N={N}$, $b_0^{{\mathrm{{esc}}}}={b0_esc:.0f}$)")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=9)
    plt.tight_layout()
    out2 = f"figs/sensibilidad_2_dimero_floor_N{N}_b{int(b0_esc)}.png"
    fig2.savefig(out2, dpi=200)
    print(f"Guardada: {out2}")

    plt.show()


if __name__ == "__main__":
    bloque_convergencia_N150()
    bloque_sensibilidad_krmin()