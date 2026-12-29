import os
import time
import numpy as np
import matplotlib.pyplot as plt
from n_atoms_scalar import sample_shell, build_scalar_matrix
from n_atoms_vector import analizar_vectorial


def correr_barrido_comparativo(
    N=100,
    b0_esc_vals=None,
    etas=(0.0, 0.5, 0.8, 0.9),
    kr_min=0.3,
    n_real=10,
    seed=2026,
):
    if b0_esc_vals is None:
        b0_esc_vals = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 14.0, 21.0, 30.0])

    n_b = len(b0_esc_vals)
    n_e = len(etas)
    kR0_vals = np.sqrt(6.0 * N / b0_esc_vals)
    n_lam3_vals = 6.0 * (np.pi**2) * N / (kR0_vals**3)

    # Arreglos: (n_eta, n_b0, n_real)
    shape = (n_e, n_b, n_real)
    esc_gmax = np.empty(shape)
    esc_ftot = np.empty(shape)
    esc_fcol = np.empty(shape)

    vec_gmax = np.empty(shape)
    vec_ftot = np.empty(shape)
    vec_fcol = np.empty(shape)
    vec_frad_sub = np.full(shape, np.nan)

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    max_err_esc = 0.0
    max_err_vec = 0.0

    for ie, eta in enumerate(etas):
        for ib, (b0, R0, nl3) in enumerate(zip(b0_esc_vals, kR0_vals, n_lam3_vals)):
            R_ext = R0 / np.cbrt(1.0 - eta**3)
            for ir in range(n_real):
                pos = sample_shell(N, R_ext, eta=eta, r_min=kr_min, rng=rng)

                # --- Modelo escalar (N x N) ---
                M_e = build_scalar_matrix(pos)
                le, ve = np.linalg.eig(M_e)
                ge = -2.0 * np.real(le)
                max_err_esc = max(max_err_esc, abs(np.sum(ge) - N))

                pe = np.abs(ve) ** 2
                pe /= np.sum(pe, axis=0, keepdims=True)
                pne = 1.0 / np.sum(pe ** 2, axis=0)

                esc_gmax[ie, ib, ir] = np.max(ge)
                esc_ftot[ie, ib, ir] = np.mean(ge < 0.1)
                esc_fcol[ie, ib, ir] = np.mean((ge < 0.1) & (pne > 4.0))

                # --- Modelo vectorial (3N x 3N, mismas posiciones) ---
                gv, _, pnv, frv, _, err_v = analizar_vectorial(pos)
                max_err_vec = max(max_err_vec, err_v)

                mask_sub = gv < 0.1
                vec_gmax[ie, ib, ir] = np.max(gv)
                vec_ftot[ie, ib, ir] = np.mean(mask_sub)
                vec_fcol[ie, ib, ir] = np.mean(mask_sub & (pnv > 4.0))
                if np.any(mask_sub):
                    vec_frad_sub[ie, ib, ir] = np.mean(frv[mask_sub])

            elapsed = time.perf_counter() - t0
            fr_m = np.nanmean(vec_frad_sub[ie, ib])
            fr_str = f"{fr_m:.2f}" if np.isfinite(fr_m) else " n/a"
            print(
                f"eta={eta:.1f} b0_esc={b0:4.1f} (n*lam^3={nl3:5.2f}) | "
                f"ESC: Gmax={np.mean(esc_gmax[ie,ib]):4.2f} ftot={np.mean(esc_ftot[ie,ib]):.3f} fcol={np.mean(esc_fcol[ie,ib]):.3f} || "
                f"VEC: Gmax={np.mean(vec_gmax[ie,ib]):4.2f} ftot={np.mean(vec_ftot[ie,ib]):.3f} fcol={np.mean(vec_fcol[ie,ib]):.3f} "
                f"frad={fr_str} | t={elapsed:5.1f}s"
            )

    print(f"\nCompletado en {time.perf_counter() - t0:.1f} s | max_err_esc={max_err_esc:.2e} | max_err_vec={max_err_vec:.2e}")

    os.makedirs("data", exist_ok=True)
    out_npz = f"data/sweep_vec_vs_esc_N{N}.npz"
    np.savez(
        out_npz,
        N=N,
        kr_min=kr_min,
        n_real=n_real,
        etas=np.array(etas),
        b0_esc=b0_esc_vals,
        b0_vec=1.5 * b0_esc_vals,
        kR0=kR0_vals,
        n_lam3=n_lam3_vals,
        esc_gmax=esc_gmax,
        esc_ftot=esc_ftot,
        esc_fcol=esc_fcol,
        vec_gmax=vec_gmax,
        vec_ftot=vec_ftot,
        vec_fcol=vec_fcol,
        vec_frad_sub=vec_frad_sub,
    )
    print(f"Datos guardados en: {out_npz}")
    return out_npz


def graficar_comparativa(npz_path):
    d = np.load(npz_path)
    N = int(d["N"])
    etas = d["etas"]
    b0 = d["b0_esc"]
    nl3 = d["n_lam3"]
    n_real = int(d["n_real"])

    colores = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=140)
    fig.suptitle(
        rf"Escalar (discontinuo) vs. Vectorial $3N\times 3N$ (continuo) — $N={N}$, $kr_{{\min}}={float(d['kr_min'])}$, {n_real} realizaciones",
        fontsize=12.5,
    )

    def _mean_sem(arr):
        m = np.mean(arr, axis=-1)
        s = np.std(arr, axis=-1, ddof=1) / np.sqrt(arr.shape[-1])
        return m, s

    # Paneles (0,0): Gmax | (0,1): f_sub total | (1,0): f_sub colectiva | (1,1): f_rad subradiante
    pares = [
        (axes[0, 0], d["esc_gmax"], d["vec_gmax"], r"$\langle \Gamma_{\max} \rangle / \Gamma_0$", "Superradiancia máxima"),
        (axes[0, 1], d["esc_ftot"], d["vec_ftot"], r"Fracción ($\Gamma_n < 0.1\,\Gamma_0$)", "Subradiancia total (dímeros + colectivos)"),
        (axes[1, 0], d["esc_fcol"], d["vec_fcol"], r"Fracción ($\Gamma_n < 0.1\,\Gamma_0$, $P_n^{\mathrm{at}} > 4$)", "Subradiancia colectiva extendida"),
    ]

    for ax, arr_e, arr_v, ylabel, title in pares:
        for ie, eta in enumerate(etas):
            c = colores[ie % len(colores)]
            lbl = rf"$\eta={eta:.1f}$"
            me, se = _mean_sem(arr_e[ie])
            mv, sv = _mean_sem(arr_v[ie])
            ax.errorbar(b0, mv, yerr=sv, color=c, marker="o", lw=2.0, ms=4.5, capsize=2.5, label=f"VEC {lbl}")
            ax.plot(b0, me, color=c, marker="s", lw=1.3, ms=3.5, ls="--", alpha=0.65, label=f"ESC {lbl}")
        ax.set_xscale("log")
        ax.set_xlabel(r"$b_0^{\mathrm{esc}} = 6N/(kR_0)^2$  (mismas posiciones; $b_0^{\mathrm{vec}} = 1.5\,b_0^{\mathrm{esc}}$)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", ls=":", alpha=0.45)

        # Eje superior con n * lambda^3
        ax_top = ax.twiny()
        ax_top.set_xscale("log")
        ax_top.set_xlim(ax.get_xlim())
        ticks_b = [0.5, 2.0, 8.0, 30.0]
        ticks_n = [6.0 * (np.pi**2) * N / (np.sqrt(6.0 * N / x) ** 3) for x in ticks_b]
        ax_top.set_xticks(ticks_b)
        ax_top.set_xticklabels([f"{v:.2g}" for v in ticks_n], fontsize=8)
        ax_top.set_xlabel(r"Densidad $n\lambda^3$", fontsize=8.5)

    axes[0, 0].legend(fontsize=7.5, ncol=2, loc="upper left")

    # Panel (1,1): Fraccion de polarizacion radial en modos subradiantes (solo vectorial)
    ax_r = axes[1, 1]
    ax_r.axhline(1.0 / 3.0, color="gray", ls="--", lw=1.2, label="Isotrópico (1/3)")
    for ie, eta in enumerate(etas):
        c = colores[ie % len(colores)]
        fr = d["vec_frad_sub"][ie]
        m = np.nanmean(fr, axis=-1)
        valid = np.sum(np.isfinite(fr), axis=-1)
        s = np.where(valid > 1, np.nanstd(fr, axis=-1, ddof=1) / np.sqrt(np.maximum(valid, 1)), 0.0)
        mask = np.isfinite(m)
        ax_r.errorbar(b0[mask], m[mask], yerr=s[mask], color=c, marker="o", lw=2.0, ms=4.5, capsize=2.5, label=rf"VEC $\eta={eta:.1f}$")
    ax_r.set_xscale("log")
    ax_r.set_ylim(0.0, 0.75)
    ax_r.set_xlabel(r"$b_0^{\mathrm{esc}} = 6N/(kR_0)^2$")
    ax_r.set_ylabel(r"$\langle f_{\mathrm{rad}} \rangle$ en modos con $\Gamma_n < 0.1\,\Gamma_0$")
    ax_r.set_title("Polarización radial de los modos subradiantes (vectorial)")
    ax_r.grid(True, which="both", ls=":", alpha=0.45)
    ax_r.legend(fontsize=8.5)

    plt.tight_layout()
    os.makedirs("figs", exist_ok=True)
    out_fig = f"figs/sweep_vec_vs_esc_N{N}.png"
    plt.savefig(out_fig, dpi=200)
    print(f"Figura guardada en: {out_fig}")
    plt.show()


if __name__ == "__main__":
    npz_file = correr_barrido_comparativo(N=100, n_real=10)
    graficar_comparativa(npz_file)