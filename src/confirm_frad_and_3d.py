import os
import time
import numpy as np
import matplotlib.pyplot as plt
from n_atoms_scalar import sample_shell
from n_atoms_vector import analizar_vectorial, build_vector_matrix_fast


def _media_sem(lista):
    arr = np.asarray(lista, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1) / np.sqrt(len(arr)))


def confirmar_frad_y_3d(
    N=100,
    b0_esc=30.0,
    etas=(0.0, 0.5, 0.8, 0.9),
    kr_min=0.3,
    n_real=20,
    seed=202612,
):
    os.makedirs("data", exist_ok=True)
    os.makedirs("figs", exist_ok=True)

    R0 = np.sqrt(6.0 * N / b0_esc)
    n_lam3 = 6.0 * (np.pi**2) * N / (R0**3)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    print(
        f"=== CONFIRMACION ESTADISTICA DE f_rad ===\n"
        f"N={N}, b0_esc={b0_esc:.1f} (b0_vec={1.5*b0_esc:.1f}, n*lam^3={n_lam3:.1f}), "
        f"kr_min={kr_min}, n_real={n_real}\n"
    )

    # Guardaremos medias por realizacion (estadisticamente independientes)
    n_e = len(etas)
    fr_all_real = np.full((n_e, n_real), np.nan)
    fr_loc_real = np.full((n_e, n_real), np.nan)
    fr_col_real = np.full((n_e, n_real), np.nan)
    n_loc_tot = np.zeros(n_e, dtype=int)
    n_col_tot = np.zeros(n_e, dtype=int)

    # Guardaremos una realizacion de eta=0.9 para la figura 3D
    pos_ejemplo_3d = None
    max_err_traza = 0.0

    for ie, eta in enumerate(etas):
        R_ext = R0 / np.cbrt(1.0 - eta**3)
        fr_loc_pool, fr_col_pool = [], []

        for ir in range(n_real):
            pos = sample_shell(N, R_ext, eta=eta, r_min=kr_min, rng=rng)
            gv, _, pnv, frv, _, err_v = analizar_vectorial(pos)
            max_err_traza = max(max_err_traza, err_v)

            m_sub = gv < 0.1
            m_loc = m_sub & (pnv <= 4.0)
            m_col = m_sub & (pnv > 4.0)

            n_loc_tot[ie] += int(np.sum(m_loc))
            n_col_tot[ie] += int(np.sum(m_col))

            if np.any(m_sub):
                fr_all_real[ie, ir] = np.mean(frv[m_sub])
            if np.any(m_loc):
                fr_loc_real[ie, ir] = np.mean(frv[m_loc])
                fr_loc_pool.append(frv[m_loc])
            if np.any(m_col):
                fr_col_real[ie, ir] = np.mean(frv[m_col])
                fr_col_pool.append(frv[m_col])
                # Guardamos la primera realizacion de eta=0.9 con al menos 3 modos colectivos
                if np.isclose(eta, 0.9) and pos_ejemplo_3d is None and np.sum(m_col) >= 3:
                    pos_ejemplo_3d = pos.copy()

        m_all, s_all = _media_sem(fr_all_real[ie])
        m_loc, s_loc = _media_sem(fr_loc_real[ie])
        m_col, s_col = _media_sem(fr_col_real[ie])
        n_real_col = int(np.sum(np.isfinite(fr_col_real[ie])))

        # Tambien reportamos media sobre el total acumulado de modos colectivos
        fr_col_concat = np.concatenate(fr_col_pool) if fr_col_pool else np.array([])
        m_pool = float(np.mean(fr_col_concat)) if len(fr_col_concat) else np.nan

        print(
            f"eta={eta:.1f} | "
            f"TODOS: {m_all:.3f} +/- {s_all:.3f} | "
            f"LOC (P<=4, n={n_loc_tot[ie]:3d}): {m_loc:.3f} +/- {s_loc:.3f} | "
            f"COL (P>4, n={n_col_tot[ie]:3d}, en {n_real_col:2d}/{n_real} real.): "
            f"{m_col:.3f} +/- {s_col:.3f} (pool={m_pool:.3f})"
        )

    print(
        f"\nTiempo total: {time.perf_counter() - t0:.1f} s | "
        f"max_err_traza = {max_err_traza:.2e}"
    )

    out_npz = f"data/confirm_frad_N{N}_b{int(b0_esc)}.npz"
    np.savez(
        out_npz,
        N=N,
        b0_esc=b0_esc,
        kr_min=kr_min,
        n_real=n_real,
        etas=np.array(etas),
        fr_all_real=fr_all_real,
        fr_loc_real=fr_loc_real,
        fr_col_real=fr_col_real,
        n_loc_tot=n_loc_tot,
        n_col_tot=n_col_tot,
    )
    print(f"Datos guardados en: {out_npz}")

    # =========================================================================
    # FIGURA 1: <f_rad> separado (Todos vs Localizados vs Colectivos) vs eta
    # =========================================================================
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=150)
    x = np.arange(n_e)
    w = 0.24

    means_all, sems_all = zip(*[_media_sem(fr_all_real[i]) for i in range(n_e)])
    means_loc, sems_loc = zip(*[_media_sem(fr_loc_real[i]) for i in range(n_e)])
    means_col, sems_col = zip(*[_media_sem(fr_col_real[i]) for i in range(n_e)])

    ax.axhline(1.0 / 3.0, color="gray", ls="--", lw=1.3, label="Referencia isotrópica (1/3)")
    ax.bar(x - w, means_all, width=w, yerr=sems_all, capsize=4, color="#7f7f7f", alpha=0.75,
           label=r"Todos los subradiantes ($\Gamma_n < 0.1\,\Gamma_0$)")
    ax.bar(x, means_loc, width=w, yerr=sems_loc, capsize=4, color="#1f77b4", alpha=0.85,
           label=r"Localizados ($P_n^{\mathrm{at}} \leq 4$)")
    bars_col = ax.bar(x + w, means_col, width=w, yerr=sems_col, capsize=4, color="#d62728", alpha=0.88,
                      label=r"Colectivos ($P_n^{\mathrm{at}} > 4$)")

    # Anotar conteo total de modos colectivos encima de las barras rojas
    for i, bar in enumerate(bars_col):
        h = bar.get_height()
        if np.isfinite(h):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + sems_col[i] + 0.025,
                f"n={n_col_tot[i]}",
                ha="center", va="bottom", fontsize=8.5, color="#8b0000", fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([rf"$\eta = {e:.1f}$" for e in etas], fontsize=10.5)
    ax.set_ylim(0.0, 0.85)
    ax.set_ylabel(r"Fracción de polarización radial $\langle f_{\mathrm{rad}} \rangle$", fontsize=10.5)
    ax.set_title(
        rf"Polarización radial en modos subradiantes — Vectorial ($N={N}$, $b_0^{{\mathrm{{esc}}}}={b0_esc:.0f}$, {n_real} real.)",
        fontsize=11.5,
    )
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    plt.tight_layout()

    out_fig1 = f"figs/frad_loc_vs_col_N{N}_b{int(b0_esc)}.png"
    fig.savefig(out_fig1, dpi=200)
    print(f"Figura 1 guardada en: {out_fig1}")

    # =========================================================================
    # FIGURA 2: Vista 3D de un modo subradiante colectivo en la cascara eta=0.9
    # =========================================================================
    if pos_ejemplo_3d is not None:
        M = build_vector_matrix_fast(pos_ejemplo_3d)
        lambdas, vecs = np.linalg.eig(M)
        gammas = -2.0 * np.real(lambdas)

        vecs_3d = vecs.reshape(N, 3, 3 * N)
        p_atom = np.sum(np.abs(vecs_3d) ** 2, axis=1)
        norm_m = np.sum(p_atom, axis=0, keepdims=True)
        p_atom /= norm_m
        pn = 1.0 / np.sum(p_atom ** 2, axis=0)

        r_norm = np.linalg.norm(pos_ejemplo_3d, axis=1, keepdims=True)
        u_rad = pos_ejemplo_3d / r_norm
        proj_rad = np.einsum("ja,jan->jn", u_rad, vecs_3d)
        f_rad = np.sum(np.abs(proj_rad) ** 2, axis=0) / norm_m[0]

        # Elegimos el modo colectivo subradiante con mayor P_n^at (representativo)
        cand = np.where((gammas < 0.1) & (pn > 4.0))[0]
        idx_best = cand[np.argmax(pn[cand])]

        v_mode = vecs_3d[:, :, idx_best]  # (N, 3) complejo
        # Fase global optima que maximiza la parte real (instantanea fisica del dipolo)
        phi0 = 0.5 * np.angle(np.sum(v_mode**2))
        v_rot = v_mode * np.exp(-1j * phi0)
        dip_real = np.real(v_rot)
        frac_real = np.sum(dip_real**2) / np.sum(np.abs(v_mode)**2)

        # Peso y caracter radial por atomo
        w_j = p_atom[:, idx_best]
        frad_j = np.abs(np.sum(u_rad * v_mode, axis=1)) ** 2 / (np.sum(np.abs(v_mode)**2, axis=1) + 1e-15)

        # Seleccionamos los 25 atomos con mayor peso en este modo
        top_idx = np.argsort(w_j)[-25:]
        dip_norms = np.linalg.norm(dip_real[top_idx], axis=1)
        scale = 1.8 / (np.max(dip_norms) + 1e-12)  # longitud visual clara respecto a kR_ext ~ 6.9

        print(
            f"\n--- MODO 3D SELECCIONADO (eta=0.9) ---\n"
            f"Gamma_n/Gamma_0 = {gammas[idx_best]:.4f} | P_n^at = {pn[idx_best]:.2f} | "
            f"f_rad = {f_rad[idx_best]:.3f} | peso en Re(v) = {100*frac_real:.1f}%"
        )

        fig3d = plt.figure(figsize=(8.0, 6.8), dpi=150)
        ax3d = fig3d.add_subplot(111, projection="3d")

        # Todos los atomos de la cascara como fondo sutil
        ax3d.scatter(
            pos_ejemplo_3d[:, 0], pos_ejemplo_3d[:, 1], pos_ejemplo_3d[:, 2],
            s=14, color="gray", alpha=0.25, label="Átomos de la cáscara"
        )
        # Resaltamos los 25 atomos activos del modo
        ax3d.scatter(
            pos_ejemplo_3d[top_idx, 0], pos_ejemplo_3d[top_idx, 1], pos_ejemplo_3d[top_idx, 2],
            s=30 + 350 * w_j[top_idx], color="black", alpha=0.65
        )

        # Flechas en rojo (localmente radiales) y azul (localmente tangenciales)
        is_rad = frad_j[top_idx] >= 0.5
        for mask_col_j, color, lbl in [
            (is_rad, "#d62728", r"Dipolo radial ($f_{\mathrm{rad},j} \geq 0.5$)"),
            (~is_rad, "#1f77b4", r"Dipolo tangencial ($f_{\mathrm{rad},j} < 0.5$)"),
        ]:
            sel = top_idx[mask_col_j]
            if len(sel) > 0:
                ax3d.quiver(
                    pos_ejemplo_3d[sel, 0], pos_ejemplo_3d[sel, 1], pos_ejemplo_3d[sel, 2],
                    dip_real[sel, 0] * scale, dip_real[sel, 1] * scale, dip_real[sel, 2] * scale,
                    color=color, lw=1.8, arrow_length_ratio=0.28, label=lbl
                )

        R_lim = float(np.max(np.abs(pos_ejemplo_3d))) * 1.15
        ax3d.set_xlim(-R_lim, R_lim)
        ax3d.set_ylim(-R_lim, R_lim)
        ax3d.set_zlim(-R_lim, R_lim)
        ax3d.set_box_aspect([1, 1, 1])
        ax3d.set_xlabel(r"$kx$")
        ax3d.set_ylabel(r"$ky$")
        ax3d.set_zlabel(r"$kz$")
        ax3d.set_title(
            rf"Modo subradiante colectivo ($\eta=0.9$, $N={N}$, $b_0^{{\mathrm{{esc}}}}={b0_esc:.0f}$)"
            "\n"
            rf"$\Gamma_n/\Gamma_0 = {gammas[idx_best]:.4f}$, $P_n^{{\mathrm{{at}}}} = {pn[idx_best]:.1f}$, "
            rf"$f_{{\mathrm{{rad}}}} = {f_rad[idx_best]:.2f}$ (top 25 átomos)",
            fontsize=10.5,
        )
        ax3d.legend(loc="upper left", fontsize=8.5)
        plt.tight_layout()

        out_fig2 = f"figs/modo_3d_eta0.9_b{int(b0_esc)}.png"
        fig3d.savefig(out_fig2, dpi=200)
        print(f"Figura 2 guardada en: {out_fig2}")

    plt.show()


if __name__ == "__main__":
    confirmar_frad_y_3d()