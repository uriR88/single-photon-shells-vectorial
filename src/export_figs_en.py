import os
import time
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, NullLocator
from scipy.special import spherical_jn
from scipy.integrate import quad

OUT_DIR = Path("figs_en")
DATA_DIR = Path("data")

# Fixed color palette per geometry (consistent across the manuscript)
ETA_COLORS = {
    0.0: "#1f77b4",  # blue   (uniform sphere)
    0.5: "#2ca02c",  # green  (thick shell)
    0.8: "#ff7f0e",  # orange (thin shell)
    0.9: "#d62728",  # red    (ultra-thin shell)
}


# =============================================================================
# STYLE PROFILES (matching previously verified layouts)
# =============================================================================
def set_style_group_npz():
    mpl.rcdefaults()
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10.0,
        "axes.titlesize": 10.8,
        "axes.labelsize": 10.5,
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": False,
        "ytick.right": True,
        "legend.frameon": True,
        "legend.framealpha": 0.93,
        "legend.edgecolor": "0.8",
        "grid.linestyle": ":",
        "grid.alpha": 0.42,
    })


def set_style_group_remaining():
    mpl.rcdefaults()
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 0.85,
        "lines.linewidth": 1.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "cm",
    })


# =============================================================================
# HELPERS
# =============================================================================
def color_eta(eta):
    for k, c in ETA_COLORS.items():
        if np.isclose(eta, k):
            return c
    return "#333333"


def sigma_uniform_rel(eta):
    return np.sqrt(0.6 * (1.0 - eta**5) / (1.0 - eta**3))


def mean_sem(arr, axis=-1):
    m = np.mean(arr, axis=axis)
    n = arr.shape[axis]
    s = np.std(arr, axis=axis, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(m)
    return m, s


def mean_sem_finite(arr):
    vals = np.asarray(arr, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan
    if vals.size == 1:
        return float(vals[0]), 0.0
    return float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(vals.size))


def save_fig(fig, stem, pad_inches=0.12):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"  [OK] {pdf_path}  |  {png_path}")


def _fmt_density(val):
    if val < 1.0:
        return f"{val:.2f}"
    if val < 10.0:
        return f"{val:.1f}"
    return f"{val:.0f}"


# =============================================================================
# FIG. 2: Maximum superradiance Gamma_max — Scalar vs. Vectorial (Sec. IV.A)
# =============================================================================
def make_fig2_gmax(npz_path=DATA_DIR / "sweep_vec_vs_esc_N100.npz"):
    print("[Fig 2] Generating fig2_gmax_vec_vs_esc...")
    if not npz_path.exists():
        print(f"  [SKIP] Not found: {npz_path}")
        return

    d = np.load(npz_path)
    N = int(d["N"])
    etas = d["etas"]
    b0 = d["b0_esc"]
    esc_gmax = d["esc_gmax"]
    vec_gmax = d["vec_gmax"]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    for ie, eta in enumerate(etas):
        c = color_eta(eta)
        me, se = mean_sem(esc_gmax[ie], axis=-1)
        mv, sv = mean_sem(vec_gmax[ie], axis=-1)

        ax.errorbar(
            b0, mv, yerr=sv, color=c, marker="o", lw=2.0, ms=5.0,
            capsize=2.8, elinewidth=1.1, zorder=3,
        )
        ax.errorbar(
            b0, me, yerr=se, color=c, marker="s", mfc="white", mew=1.2,
            lw=1.35, ms=4.5, ls="--", capsize=2.2, elinewidth=0.9,
            alpha=0.85, zorder=2,
        )

    ax.set_xscale("log")
    ax.set_xlim(b0[0] * 0.84, b0[-1] * 1.18)
    ax.set_xticks(b0)
    ax.set_xticklabels([f"{v:g}" for v in b0])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(
        r"$b_0^{\mathrm{sc}} = 6N/(kR_0)^2$ "
        r"(same positions; $b_0^{\mathrm{vec}} = 1.5\,b_0^{\mathrm{sc}}$)"
    )
    ax.set_ylabel(r"$\langle \Gamma_{\max} \rangle / \Gamma_0$")
    ax.grid(True, which="major")

    ax_top = ax.twiny()
    ax_top.set_xscale("log")
    ax_top.set_xlim(ax.get_xlim())
    n_lam3_ticks = 6.0 * (np.pi**2) * N / (np.sqrt(6.0 * N / b0) ** 3)
    ax_top.set_xticks(b0)
    ax_top.set_xticklabels([_fmt_density(v) for v in n_lam3_ticks], fontsize=9.0)
    ax_top.xaxis.set_minor_locator(NullLocator())
    ax_top.set_xlabel(r"Dimensionless density $n\lambda^3$", labelpad=7)

    handles = [
        Line2D([0], [0], color=color_eta(eta), lw=2.0, marker="o", ms=4.8,
               label=rf"$\eta = {eta:.1f}$")
        for eta in etas
    ] + [
        Line2D([0], [0], color="black", lw=2.0, ls="-", marker="o", ms=4.8,
               label="Vectorial"),
        Line2D([0], [0], color="black", lw=1.35, ls="--", marker="s",
               mfc="white", mew=1.2, ms=4.5, label="Scalar"),
    ]
    ax.legend(
        handles=handles, loc="upper left", ncol=2, fontsize=8.6,
        columnspacing=1.2, handlelength=2.2,
    )

    save_fig(fig, "fig2_gmax_vec_vs_esc", pad_inches=0.12)


# =============================================================================
# FIG. 3 & FIG. 7a: Density sweep (2x2) and Finite-size control (1x3)
# =============================================================================
def make_fig3_and_fig7a(
    npz_path=DATA_DIR / "sweep_density_v1.npz",
    min_modes_plot=10,
):
    print("[Fig 3 & 7a] Generating fig3_sweep_density_v1 and fig7a_control_N_v1...")
    if not npz_path.exists():
        print(f"  [SKIP] Not found: {npz_path}")
        return

    d = np.load(npz_path)

    # -------------------------------------------------------------------------
    # FIG. 3: Density sweep (N = 100) — 2 x 2
    # -------------------------------------------------------------------------
    etas = d["b1_etas"]
    nl3 = d["b1_n_lam3"]
    b0e = d["b1_b0_esc"]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.5))
    fig.subplots_adjust(
        left=0.07, right=0.98, bottom=0.07, top=0.90, wspace=0.26, hspace=0.42
    )

    # Panel (a): f_tot
    ax = axes[0, 0]
    for ie, eta in enumerate(etas):
        c = color_eta(eta)
        me, _ = mean_sem(d["b1_esc_ftot"][ie], axis=-1)
        mv, sv = mean_sem(d["b1_vec_ftot"][ie], axis=-1)
        ax.errorbar(
            nl3, mv, yerr=sv, color=c, marker="o", lw=2.0, ms=4.5,
            capsize=2.5, label=rf"VEC $\eta={eta:.1f}$",
        )
        ax.plot(
            nl3, me, color=c, marker="s", mfc="white", mew=1.0,
            lw=1.3, ms=3.8, ls="--", alpha=0.72, label=rf"SC $\eta={eta:.1f}$",
        )
    ax.axvline(5.0, color="gray", ls=":", lw=1.1)
    ax.text(5.35, 0.51, r"$n\lambda^3=5$", color="dimgray", fontsize=8.5, va="top")
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 0.58)
    ax.set_ylabel(r"$f_{\mathrm{tot}}$ ($\Gamma_n < 0.1\,\Gamma_0$)")
    ax.set_title("(a) Total subradiant fraction", pad=16)
    ax.grid(True, which="both")
    ax.legend(fontsize=8.0, ncol=2, loc="upper left", columnspacing=0.9)

    # Panel (b): f_multi
    ax = axes[0, 1]
    for ie, eta in enumerate(etas):
        c = color_eta(eta)
        me, _ = mean_sem(d["b1_esc_fmul"][ie], axis=-1)
        mv, sv = mean_sem(d["b1_vec_fmul"][ie], axis=-1)
        ax.errorbar(
            nl3, mv, yerr=sv, color=c, marker="o", lw=2.0, ms=4.5, capsize=2.5
        )
        ax.plot(
            nl3, me, color=c, marker="s", mfc="white", mew=1.0,
            lw=1.3, ms=3.8, ls="--", alpha=0.72,
        )
    ax.axvline(5.0, color="gray", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_ylim(-0.015, 0.39)
    ax.set_ylabel(r"$f_{\mathrm{multi}}$ ($\Gamma_n < 0.1\,\Gamma_0,\; P_n^{\mathrm{at}}>4$)")
    ax.set_title(r"(b) Multi-atom subradiant fraction ($P_n^{\mathrm{at}}>4$)", pad=16)
    ax.grid(True, which="both")

    # Top b0_sc axis on top row
    idx_t = [0, 2, 3, 5, 8]
    for ax_row0 in axes[0]:
        ax_top = ax_row0.twiny()
        ax_top.set_xscale("log")
        ax_top.set_xlim(ax_row0.get_xlim())
        ax_top.set_xticks(nl3[idx_t])
        ax_top.set_xticklabels([f"{b0e[i]:.1f}" for i in idx_t], fontsize=8.8)
        ax_top.xaxis.set_minor_locator(NullLocator())
        ax_top.set_xlabel(r"$b_0^{\mathrm{sc}} = 6N/(kR_0)^2$", fontsize=9.5, labelpad=5)

    # Panel (c): f_rad (multi-atom vs localized)
    ax = axes[1, 0]
    ax.axhline(1.0 / 3.0, color="0.4", ls="--", lw=1.2, label="Isotropic (1/3)")
    for ie, eta in enumerate(etas):
        c = color_eta(eta)
        ok_m = d["b1_v_n_mul"][ie] >= min_modes_plot
        if np.any(ok_m):
            ax.errorbar(
                nl3[ok_m], d["b1_v_frad_mul_m"][ie, ok_m],
                yerr=d["b1_v_frad_mul_s"][ie, ok_m],
                color=c, marker="o", lw=2.0, ms=4.8, capsize=2.5,
                label=rf"$P_n^{{\mathrm{{at}}}}>4$, $\eta={eta:.1f}$",
            )
        ok_l = d["b1_v_n_loc"][ie] >= min_modes_plot
        if np.any(ok_l):
            ax.plot(
                nl3[ok_l], d["b1_v_frad_loc_m"][ie, ok_l],
                color=c, ls=":", lw=1.45, alpha=0.75,
            )
    ax.axvline(5.0, color="gray", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_ylim(0.18, 0.78)
    ax.set_xlabel(r"Atomic density $n\lambda^3$")
    ax.set_ylabel(r"$\langle f_{\mathrm{rad}} \rangle$")
    ax.set_title(r"(c) Radial polarization (— $P_n^{\mathrm{at}}>4$, $\cdots$ loc.)", pad=8)
    ax.grid(True, which="both")
    ax.legend(fontsize=8.3, loc="upper left")

    # Panel (d): sigma_n / R_out
    ax = axes[1, 1]
    for ie, eta in enumerate(etas):
        c = color_eta(eta)
        ok_m = d["b1_v_n_mul"][ie] >= min_modes_plot
        if np.any(ok_m):
            ax.errorbar(
                nl3[ok_m], d["b1_v_sig_mul_m"][ie, ok_m],
                yerr=d["b1_v_sig_mul_s"][ie, ok_m],
                color=c, marker="o", lw=2.0, ms=4.8, capsize=2.5,
                label=rf"$\eta={eta:.1f}$",
            )
        ok_l = d["b1_v_n_loc"][ie] >= min_modes_plot
        if np.any(ok_l):
            ax.plot(
                nl3[ok_l], d["b1_v_sig_loc_m"][ie, ok_l],
                color=c, ls=":", lw=1.45, alpha=0.75,
            )
        ax.axhline(sigma_uniform_rel(eta), color=c, ls="--", lw=1.25, alpha=0.70)
    ax.axvline(5.0, color="gray", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"Atomic density $n\lambda^3$")
    ax.set_ylabel(r"Spatial extent $\langle \sigma_n / R_{\mathrm{out}} \rangle$")
    ax.set_title(
        r"(d) Spatial extent (— $P_n^{\mathrm{at}}>4$, $\cdots$ loc., -- unif. cloud)",
        pad=8,
    )
    ax.grid(True, which="both")
    ax.legend(fontsize=8.3, ncol=2, loc="center left", bbox_to_anchor=(0.01, 0.27))

    save_fig(fig, "fig3_sweep_density_v1", pad_inches=0.12)

    # -------------------------------------------------------------------------
    # FIG. 7a: Finite-size control at fixed density — 1 x 3
    # -------------------------------------------------------------------------
    N_vals = d["b2_N_vals"]
    nl3_fix = d["b2_n_lam3"]
    etas2 = d["b2_etas"]

    fig2, axes2 = plt.subplots(1, 3, figsize=(14.4, 4.5))
    fig2.subplots_adjust(left=0.06, right=0.98, bottom=0.14, top=0.88, wspace=0.30)

    for iden, (_, ls_cur) in enumerate(zip(nl3_fix, ["--", "-"])):
        for ie, eta in enumerate(etas2):
            c = color_eta(eta)
            m, s = mean_sem(d["b2_vec_fmul"][iden, ie], axis=-1)
            axes2[0].errorbar(
                N_vals, m, yerr=s, color=c, ls=ls_cur,
                marker="o", lw=1.9, ms=4.8, capsize=2.8,
            )

            ok = d["b2_n_mul"][iden, ie] >= min_modes_plot
            if np.any(ok):
                axes2[1].errorbar(
                    N_vals[ok], d["b2_sig_mul_m"][iden, ie, ok],
                    yerr=d["b2_sig_mul_s"][iden, ie, ok],
                    color=c, ls=ls_cur, marker="o", lw=1.9, ms=4.8, capsize=2.8,
                )
                axes2[2].errorbar(
                    N_vals[ok], d["b2_frad_mul_m"][iden, ie, ok],
                    yerr=d["b2_frad_mul_s"][iden, ie, ok],
                    color=c, ls=ls_cur, marker="o", lw=1.9, ms=4.8, capsize=2.8,
                )

    handles2 = [
        Line2D([0], [0], color=color_eta(eta), lw=2.0, marker="o", ms=4.8,
               label=rf"$\eta = {eta:.1f}$")
        for eta in etas2
    ] + [
        Line2D([0], [0], color="black", lw=1.8, ls="-", label=r"$n\lambda^3 = 50$"),
        Line2D([0], [0], color="black", lw=1.8, ls="--", label=r"$n\lambda^3 = 5$"),
    ]
    axes2[0].legend(handles=handles2, fontsize=8.4, loc="upper left", ncol=1)
    axes2[0].set_title(r"(a) Multi-atom fraction $f_{\mathrm{multi}}$", pad=8)
    axes2[0].set_xlabel(r"$N$")
    axes2[0].set_ylabel(r"$f_{\mathrm{multi}}$ (VEC)")
    axes2[0].set_xticks(N_vals)
    axes2[0].grid(True)

    for eta in etas2:
        axes2[1].axhline(
            sigma_uniform_rel(eta), color=color_eta(eta), ls="--", lw=1.25, alpha=0.72
        )
    axes2[1].set_title(
        r"(b) Spatial extent $\langle \sigma_n / R_{\mathrm{out}} \rangle$ ($P_n^{\mathrm{at}}>4$)",
        pad=8,
    )
    axes2[1].set_xlabel(r"$N$")
    axes2[1].set_ylabel(r"$\langle \sigma_n / R_{\mathrm{out}} \rangle$")
    axes2[1].set_xticks(N_vals)
    axes2[1].set_ylim(0.25, 1.02)
    axes2[1].grid(True)

    axes2[2].axhline(1.0 / 3.0, color="0.4", ls="--", lw=1.2, label="Isotropic (1/3)")
    axes2[2].set_title(
        r"(c) Radial polarization $\langle f_{\mathrm{rad}} \rangle$ ($P_n^{\mathrm{at}}>4$)",
        pad=8,
    )
    axes2[2].set_xlabel(r"$N$")
    axes2[2].set_ylabel(r"$\langle f_{\mathrm{rad}} \rangle$")
    axes2[2].set_xticks(N_vals)
    axes2[2].set_ylim(0.22, 0.72)
    axes2[2].legend(fontsize=8.3, loc="upper left")
    axes2[2].grid(True)

    save_fig(fig2, "fig7a_control_N_v1", pad_inches=0.12)


# =============================================================================
# FIG. 5a: Radial polarization — All vs Localized vs Multi-atom (Sec. IV.C)
# =============================================================================
def make_fig5a_frad(npz_path=DATA_DIR / "confirm_frad_N100_b30.npz"):
    print("[Fig 5a] Generating fig5a_frad_loc_vs_col...")
    if not npz_path.exists():
        print(f"  [SKIP] Not found: {npz_path}")
        return

    d = np.load(npz_path)
    etas = d["etas"]
    fr_all = d["fr_all_real"]
    fr_loc = d["fr_loc_real"]
    fr_col = d["fr_col_real"]
    n_col_tot = d["n_col_tot"]
    n_e = len(etas)

    means_all, sems_all = zip(*[mean_sem_finite(fr_all[i]) for i in range(n_e)])
    means_loc, sems_loc = zip(*[mean_sem_finite(fr_loc[i]) for i in range(n_e)])
    means_col, sems_col = zip(*[mean_sem_finite(fr_col[i]) for i in range(n_e)])

    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    x = np.arange(n_e)
    w = 0.25
    err_kw = {"lw": 1.1, "capsize": 3.5, "capthick": 1.0}

    ax.axhline(
        1.0 / 3.0, color="0.4", ls="--", lw=1.25, zorder=1,
        label="Isotropic reference (1/3)",
    )
    ax.bar(
        x - w, means_all, width=w, yerr=sems_all, error_kw=err_kw,
        color="#8c8c8c", edgecolor="black", lw=0.5, alpha=0.82, zorder=2,
        label=r"All subradiant ($\Gamma_n < 0.1\,\Gamma_0$)",
    )
    ax.bar(
        x, means_loc, width=w, yerr=sems_loc, error_kw=err_kw,
        color="#1f77b4", edgecolor="black", lw=0.5, alpha=0.88, zorder=2,
        label=r"Localized ($P_n^{\mathrm{at}} \leq 4$)",
    )
    bars_multi = ax.bar(
        x + w, means_col, width=w, yerr=sems_col, error_kw=err_kw,
        color="#d62728", edgecolor="black", lw=0.5, alpha=0.90, zorder=2,
        label=r"Multi-atom ($P_n^{\mathrm{at}} > 4$)",
    )

    for i, bar in enumerate(bars_multi):
        h = bar.get_height()
        if np.isfinite(h):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + sems_col[i] + 0.022,
                f"{int(n_col_tot[i])} modes",
                ha="center", va="bottom", fontsize=8.2,
                color="#8b0000", fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([rf"$\eta = {e:.1f}$" for e in etas], fontsize=10.2)
    ax.set_ylim(0.0, 0.84)
    ax.set_ylabel(r"Radial polarization fraction $\langle f_{\mathrm{rad}} \rangle$")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.5)

    save_fig(fig, "fig5a_frad_loc_vs_col", pad_inches=0.12)


# =============================================================================
# FIG. 6: Time evolution P(t) merged 1x2 (Sec. IV.D)
# =============================================================================
def make_fig6_pt(npz_path=DATA_DIR / "sweep_pt_N100_b30.npz"):
    print("[Fig 6] Generating fig6_pt_vec_vs_esc...")
    if not npz_path.exists():
        print(f"  [SKIP] Not found: {npz_path}")
        return

    d = np.load(npz_path)
    etas = d["etas"]
    t_vals = d["t_vals"]
    P_esc = d["P_esc"]
    P_vec_tr = d["P_vec_tr"]
    P_vec_rad = d["P_vec_rad"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.92, wspace=0.08)

    # Panel (a): Scalar vs. Vectorial transverse (all 4 geometries)
    ax1.plot(t_vals, np.exp(-t_vals), color="0.45", ls=":", lw=1.35, zorder=1)
    for ie, eta in enumerate(etas):
        c = color_eta(eta)
        mv, sv = mean_sem(P_vec_tr[ie], axis=0)
        me, _ = mean_sem(P_esc[ie], axis=0)

        ax1.plot(t_vals, mv, color=c, lw=2.0, ls="-", zorder=3)
        ax1.fill_between(
            t_vals, np.maximum(mv - sv, 1e-7), mv + sv,
            color=c, alpha=0.14, lw=0, zorder=2,
        )
        ax1.plot(t_vals, me, color=c, lw=1.35, ls="--", alpha=0.82, zorder=2)

    handles_a = [
        Line2D([0], [0], color=color_eta(eta), lw=2.0, label=rf"$\eta = {eta:.1f}$")
        for eta in etas
    ] + [
        Line2D([0], [0], color="black", lw=2.0, ls="-", label="Vectorial transv."),
        Line2D([0], [0], color="black", lw=1.35, ls="--", label="Scalar"),
        Line2D([0], [0], color="0.45", lw=1.35, ls=":", label=r"Single atom $e^{-\Gamma_0 t}$"),
    ]
    ax1.legend(
        handles=handles_a, loc="upper right", ncol=2, fontsize=8.2,
        columnspacing=1.0, handlelength=2.1,
    )
    ax1.set_title("(a)", loc="left", fontsize=11.0, fontweight="bold", pad=6)
    ax1.set_ylabel(r"Surviving population $\langle P(t) \rangle$")

    # Panel (b): Transverse plane wave vs. radial test (eta = 0.0 and 0.9)
    ax2.plot(t_vals, np.exp(-t_vals), color="0.45", ls=":", lw=1.35, zorder=1)
    for eta_sel in (0.0, 0.9):
        ie = int(np.where(np.isclose(etas, eta_sel))[0][0])
        c = color_eta(eta_sel)
        mr, sr = mean_sem(P_vec_rad[ie], axis=0)
        mt, st = mean_sem(P_vec_tr[ie], axis=0)
        me, _ = mean_sem(P_esc[ie], axis=0)

        ax2.plot(t_vals, mr, color=c, lw=2.1, ls="-", zorder=4)
        ax2.fill_between(
            t_vals, np.maximum(mr - sr, 1e-7), mr + sr,
            color=c, alpha=0.15, lw=0, zorder=2,
        )
        ax2.plot(t_vals, mt, color=c, lw=1.8, ls="-.", zorder=3)
        ax2.fill_between(
            t_vals, np.maximum(mt - st, 1e-7), mt + st,
            color=c, alpha=0.09, lw=0, zorder=1,
        )
        ax2.plot(t_vals, me, color=c, lw=1.25, ls="--", alpha=0.68, zorder=2)

    handles_b = [
        Line2D([0], [0], color=color_eta(0.0), lw=2.1, label=r"$\eta = 0.0$"),
        Line2D([0], [0], color=color_eta(0.9), lw=2.1, label=r"$\eta = 0.9$"),
        Line2D([0], [0], color="black", lw=2.1, ls="-", label="Vectorial radial"),
        Line2D([0], [0], color="black", lw=1.8, ls="-.", label="Vectorial transv."),
        Line2D([0], [0], color="black", lw=1.25, ls="--", label="Scalar"),
        Line2D([0], [0], color="0.45", lw=1.35, ls=":", label=r"Single atom $e^{-\Gamma_0 t}$"),
    ]
    ax2.legend(
        handles=handles_b, loc="upper right", ncol=2, fontsize=8.2,
        columnspacing=1.0, handlelength=2.2,
    )
    ax2.set_title("(b)", loc="left", fontsize=11.0, fontweight="bold", pad=6)

    for ax in (ax1, ax2):
        ax.set_yscale("log")
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(1e-4, 1.35)
        ax.set_xlabel(r"Dimensionless time $\Gamma_0 t$")
        ax.grid(True, which="both")

    save_fig(fig, "fig6_pt_vec_vs_esc", pad_inches=0.12)


# =============================================================================
# FIG. 1: Dicke and timed-Dicke validation (1x3)
# =============================================================================
def _sample_uniform_sphere(N, kR, rng):
    r = kR * np.cbrt(rng.uniform(0.0, 1.0, N))
    cos_th = rng.uniform(-1.0, 1.0, N)
    sin_th = np.sqrt(1.0 - cos_th**2)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)
    return np.column_stack((
        r * sin_th * np.cos(phi),
        r * sin_th * np.sin(phi),
        r * cos_th,
    ))


def _build_scalar_dicke(pos):
    diff = pos[:, None, :] - pos[None, :, :]
    kr = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(kr, 1.0)
    kr = np.maximum(kr, 1e-12)
    M = 0.5j * np.exp(1j * kr) / kr
    np.fill_diagonal(M, -0.5 + 0.0j)
    return M


def _timed_dicke_rate(pos, M):
    N = len(pos)
    c = np.exp(1j * pos[:, 2]) / np.sqrt(N)
    return float(-2.0 * np.real(np.vdot(c, M @ c)))


def _timed_dicke_sphere_analytic(N, kR):
    integrand = lambda u: 0.0 if u == 0.0 else (spherical_jn(1, u) ** 2) / u
    val, _ = quad(integrand, 0.0, 2.0 * kR, limit=200)
    return 1.0 + (N - 1) * (9.0 / (2.0 * kR**2)) * val


def make_fig1_dicke():
    print("[Fig 1] Generating fig1_compuerta1_dicke...")
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)

    kR_dicke = 2.0 * np.pi * 0.01
    for N in [10, 50, 100, 200, 300, 500]:
        _ = _sample_uniform_sphere(N, kR_dicke, rng)

    r_over_lam = np.geomspace(0.01, 3.0, 24)
    kR_vals = 2.0 * np.pi * r_over_lam
    N_ref = 50
    n_real = 15

    gmax_re_m, gmax_re_s = [], []
    gmax_co_m, gmax_co_s = [], []
    gtd_m, gtd_s = [], []
    gtd_ana = [_timed_dicke_sphere_analytic(N_ref, kR) for kR in kR_vals]

    for kR in kR_vals:
        re_l, co_l, td_l = [], [], []
        for _ in range(n_real):
            pos = _sample_uniform_sphere(N_ref, kR, rng)
            M = _build_scalar_dicke(pos)
            re_l.append(np.max(-2.0 * np.linalg.eigvalsh(M.real)))
            co_l.append(np.max(-2.0 * np.real(np.linalg.eigvals(M))))
            td_l.append(_timed_dicke_rate(pos, M))
        m, s = mean_sem_finite(re_l); gmax_re_m.append(m); gmax_re_s.append(s)
        m, s = mean_sem_finite(co_l); gmax_co_m.append(m); gmax_co_s.append(s)
        m, s = mean_sem_finite(td_l); gtd_m.append(m);     gtd_s.append(s)

    r_over_lam_N = np.geomspace(0.01, 3.0, 18)
    kR_vals_N = 2.0 * np.pi * r_over_lam_N
    N_list = [10, 50, 100, 200]
    curves_td_norm, curves_re_norm = {}, {}

    for N in N_list:
        reps = 10 if N <= 100 else 5
        td_norm, re_norm = [], []
        for kR in kR_vals_N:
            td_tmp, re_tmp = [], []
            for _ in range(reps):
                pos = _sample_uniform_sphere(N, kR, rng)
                M = _build_scalar_dicke(pos)
                td_tmp.append(_timed_dicke_rate(pos, M) / N)
                re_tmp.append(np.max(-2.0 * np.linalg.eigvalsh(M.real)) / N)
            td_norm.append(np.mean(td_tmp))
            re_norm.append(np.mean(re_tmp))
        curves_td_norm[N] = np.array(td_norm)
        curves_re_norm[N] = np.array(re_norm)

    spectra = {}
    for rl in [0.01, 0.3, 2.0]:
        pos = _sample_uniform_sphere(N_ref, 2.0 * np.pi * rl, rng)
        M = _build_scalar_dicke(pos)
        g_sorted = np.sort(-2.0 * np.linalg.eigvalsh(M.real))[::-1]
        spectra[rl] = np.maximum(g_sorted, 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.7))
    fig.subplots_adjust(wspace=0.30)

    # (a)
    ax = axes[0]
    ax.errorbar(r_over_lam, gmax_re_m, yerr=gmax_re_s, fmt="o-", ms=3.5, lw=1.5, capsize=2,
                color="#1f77b4", label=r"$\Gamma_{\max}$ ($\mathrm{Re}\,M$)")
    ax.errorbar(r_over_lam, gtd_m, yerr=gtd_s, fmt="s-", ms=3.5, lw=1.5, capsize=2,
                color="#d62728", label=r"$\Gamma_{\mathrm{TD}}$ (num.)")
    ax.plot(r_over_lam, gtd_ana, "--", lw=1.4, color="black",
            label=r"$\Gamma_{\mathrm{TD}}$ (analytic)")
    ax.errorbar(r_over_lam, gmax_co_m, yerr=gmax_co_s, fmt="^-", ms=3.5, lw=1.4, capsize=2,
                color="#2ca02c", label=r"$\Gamma_{\max}$ (full $M$)")
    ax.axhline(N_ref, color="gray", ls=":", lw=1.1, label=rf"Dicke ($N={N_ref}$)")
    ax.axhline(1.0, color="gray", ls="-.", lw=0.9, alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 90)
    ax.set_xlabel(r"$R / \lambda$")
    ax.set_ylabel(r"Normalized rate $\Gamma / \Gamma_0$")
    ax.text(0.05, 0.92, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=10.5)
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92, handlelength=1.8)

    # (b)
    ax = axes[1]
    colors_N = ["#9467bd", "#1f77b4", "#ff7f0e", "#d62728"]
    for N, col in zip(N_list, colors_N):
        ax.plot(r_over_lam_N, curves_re_norm[N], "-", lw=1.6, color=col)
        ax.plot(r_over_lam_N, curves_td_norm[N], "--", lw=1.3, color=col, alpha=0.9)
    ax.axhline(1.0, color="black", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(4e-3, 1.8)
    ax.set_xlabel(r"$R / \lambda$")
    ax.set_ylabel(r"$\langle \Gamma \rangle / (N \Gamma_0)$")
    ax.text(0.05, 0.92, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=10.5)
    ax.grid(True, which="both", ls=":", alpha=0.35)

    handles_b = [Line2D([0], [0], color=c, lw=1.7, label=rf"$N={N}$")
                 for N, c in zip(N_list, colors_N)]
    handles_b += [
        Line2D([0], [0], color="black", lw=1.6, ls="-",
               label=r"$\langle\Gamma_{\max}^{\mathrm{Re}}\rangle / (N\Gamma_0)$"),
        Line2D([0], [0], color="black", lw=1.3, ls="--",
               label=r"$\langle\Gamma_{\mathrm{TD}}\rangle / (N\Gamma_0)$"),
    ]
    ax.legend(handles=handles_b, loc="lower left", fontsize=7.6, frameon=True,
              framealpha=0.92, ncol=1, handlelength=1.9)

    # (c)
    ax = axes[2]
    idx = np.arange(1, N_ref + 1)
    for rl, col, mk in [(0.01, "#d62728", "o"), (0.3, "#ff7f0e", "s"), (2.0, "#1f77b4", "^")]:
        ax.plot(idx, spectra[rl], marker=mk, ms=3.2, lw=1.2, color=col,
                label=rf"$R/\lambda = {rl}$")
    ax.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.75,
               label=r"Single atom ($\Gamma_0$)")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 120)
    ax.set_xlim(0, N_ref + 2)
    ax.set_xlabel(r"Sorted mode index $n$")
    ax.set_ylabel(r"$\Gamma_n / \Gamma_0$ ($\mathrm{Re}\,M$ matrix)")
    ax.text(0.05, 0.92, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=10.5)
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)

    save_fig(fig, "fig1_compuerta1_dicke", pad_inches=0.05)
    print(f"  Elapsed Fig. 1: {time.perf_counter() - t0:.1f} s")


# =============================================================================
# FIG. 4: (Gamma_n, P_n^at) joint map merged 1x2 (uses cache if available)
# =============================================================================
def make_fig4_mapa_gamma_pn(N=100, b0_esc=30.0, etas=(0.0, 0.9), kr_min=0.3, n_real=5, seed=77):
    print("[Fig 4] Generating fig4_mapa_gamma_pn...")
    cache_path = DATA_DIR / f"mapa_gamma_pn_N{N}_b{int(b0_esc)}.npz"

    if cache_path.exists():
        print(f"  Loading cached data from {cache_path}")
        d = np.load(cache_path)
        data_out = {k: d[k] for k in d.files}
        etas = tuple(float(e) for e in d["etas"])
        N = int(d["N"])
    else:
        print("  Cache not found; computing from scratch...")
        from n_atoms_scalar import sample_shell, build_scalar_matrix as build_scalar_shell
        from n_atoms_vector import analizar_vectorial

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        R0 = np.sqrt(6.0 * N / b0_esc)
        rng = np.random.default_rng(seed)
        data_out = {"N": N, "b0_esc": b0_esc, "kr_min": kr_min, "n_real": n_real, "etas": np.array(etas)}

        for eta in etas:
            R_ext = R0 / np.cbrt(1.0 - eta**3)
            ge_all, pne_all, gv_all, pnv_all = [], [], [], []
            for _ in range(n_real):
                pos = sample_shell(N, R_ext, eta=eta, r_min=kr_min, rng=rng)
                M_e = build_scalar_shell(pos)
                le, ve = np.linalg.eig(M_e)
                ge = -2.0 * np.real(le)
                pe = np.abs(ve) ** 2
                pe /= np.sum(pe, axis=0, keepdims=True)
                pne = 1.0 / np.sum(pe ** 2, axis=0)
                ge_all.append(ge)
                pne_all.append(pne)

                gv, _, pnv, _, _, _ = analizar_vectorial(pos)
                gv_all.append(gv)
                pnv_all.append(pnv)

            tag = f"eta{eta:.1f}"
            data_out[f"{tag}_ge"] = np.concatenate(ge_all)
            data_out[f"{tag}_pne"] = np.concatenate(pne_all)
            data_out[f"{tag}_gv"] = np.concatenate(gv_all)
            data_out[f"{tag}_pnv"] = np.concatenate(pnv_all)

        np.savez(cache_path, **data_out)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), sharey=True)
    fig.subplots_adjust(wspace=0.08, top=0.84)

    for idx, (ax, eta, lbl_panel) in enumerate(zip(axes, etas, ["(a)", "(b)"])):
        tag = f"eta{eta:.1f}"
        ax.scatter(data_out[f"{tag}_ge"], data_out[f"{tag}_pne"],
                   s=12, alpha=0.45, color="#1f77b4", marker="s", edgecolors="none",
                   label=r"Scalar ($N$ modes/real.)")
        ax.scatter(data_out[f"{tag}_gv"], data_out[f"{tag}_pnv"],
                   s=10, alpha=0.38, color="#d62728", marker="o", edgecolors="none",
                   label=r"Vectorial ($3N$ modes/real.)")

        ax.axvline(0.1, color="black", ls="--", lw=1.1, label=r"$\Gamma_n = 0.1\,\Gamma_0$")
        ax.axhline(4.0, color="gray", ls=":", lw=1.2, label=r"$P_n^{\mathrm{at}} = 4$")
        ax.axhline(2.0, color="dimgray", ls="-.", lw=0.95, alpha=0.8,
                   label=r"$P_n^{\mathrm{at}} = 2$ (dimer)")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-5, 15.0)
        ax.set_ylim(0.9, N * 1.15)
        ax.set_xlabel(r"Decay rate $\Gamma_n / \Gamma_0$")
        if idx == 0:
            ax.set_ylabel(r"Atomic participation number $P_n^{\mathrm{at}}$")
        ax.grid(True, which="both", ls=":", alpha=0.35)
        ax.text(0.04, 0.92, rf"{lbl_panel} $\eta = {eta:.1f}$",
                transform=ax.transAxes, fontweight="bold", fontsize=10.0)

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=3, fontsize=8.4, frameon=True, framealpha=0.95, markerscale=1.4,
        columnspacing=1.2, handletextpad=0.5,
    )
    for lh in leg.legend_handles:
        lh.set_alpha(0.9)

    save_fig(fig, "fig4_mapa_gamma_pn", pad_inches=0.05)


# =============================================================================
# FIG. 5b: 3D view of representative multi-atom mode (uses cache if available)
# =============================================================================
def make_fig5b_modo_3d(N=100, b0_esc=30.0, kr_min=0.3, n_real=20, seed=202612):
    print("[Fig 5b] Generating fig5b_modo_3d_eta0.9_b30...")
    cache_path = DATA_DIR / f"modo_3d_eta0.9_b{int(b0_esc)}.npz"

    if cache_path.exists():
        print(f"  Loading cached data from {cache_path}")
        d = np.load(cache_path)
        pos_ejemplo_3d = d["pos"]
        dip_real = d["dip_real"]
        w_j = d["w_j"]
        frad_j = d["frad_j"]
        top_idx = d["top_idx"]
        R_out = float(d["R_ext"])
        N = len(pos_ejemplo_3d)
    else:
        print("  Cache not found; computing from scratch...")
        from n_atoms_scalar import sample_shell
        from n_atoms_vector import analizar_vectorial, build_vector_matrix_fast

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        R0 = np.sqrt(6.0 * N / b0_esc)
        rng = np.random.default_rng(seed)

        for eta in (0.0, 0.5, 0.8):
            R_ext_prev = R0 / np.cbrt(1.0 - eta**3)
            for _ in range(n_real):
                _ = sample_shell(N, R_ext_prev, eta=eta, r_min=kr_min, rng=rng)

        eta_target = 0.9
        R_out = R0 / np.cbrt(1.0 - eta_target**3)
        pos_ejemplo_3d = None
        for _ in range(n_real):
            pos = sample_shell(N, R_out, eta=eta_target, r_min=kr_min, rng=rng)
            gv, _, pnv, _, _, _ = analizar_vectorial(pos)
            if np.sum((gv < 0.1) & (pnv > 4.0)) >= 3:
                pos_ejemplo_3d = pos.copy()
                break

        if pos_ejemplo_3d is None:
            raise RuntimeError("Could not find 3D realization at eta=0.9 with >=3 multi-atom modes.")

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

        cand = np.where((gammas < 0.1) & (pn > 4.0))[0]
        idx_best = cand[np.argmax(pn[cand])]

        v_mode = vecs_3d[:, :, idx_best]
        phi0 = 0.5 * np.angle(np.sum(v_mode**2))
        dip_real = np.real(v_mode * np.exp(-1j * phi0))
        frac_real = np.sum(dip_real**2) / np.sum(np.abs(v_mode)**2)

        w_j = p_atom[:, idx_best]
        frad_j = np.abs(np.sum(u_rad * v_mode, axis=1)) ** 2 / (
            np.sum(np.abs(v_mode)**2, axis=1) + 1e-15
        )
        top_idx = np.argsort(w_j)[-25:]

        np.savez(
            cache_path,
            pos=pos_ejemplo_3d, dip_real=dip_real, w_j=w_j, frad_j=frad_j,
            top_idx=top_idx, R_ext=R_out, eta=eta_target,
            gamma_n=gammas[idx_best], pn_at=pn[idx_best], f_rad=f_rad[idx_best],
            frac_real=frac_real,
        )

    dip_norms = np.linalg.norm(dip_real[top_idx], axis=1)
    scale = 1.8 / (np.max(dip_norms) + 1e-12)

    fig3d = plt.figure(figsize=(6.4, 5.8))
    ax3d = fig3d.add_subplot(111, projection="3d")

    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor((0.82, 0.82, 0.82, 0.7))

    # Spherical reference mesh at kR_out
    u = np.linspace(0.0, 2.0 * np.pi, 36)
    v = np.linspace(0.0, np.pi, 19)
    xs = R_out * np.outer(np.cos(u), np.sin(v))
    ys = R_out * np.outer(np.sin(u), np.sin(v))
    zs = R_out * np.outer(np.ones_like(u), np.cos(v))
    ax3d.plot_wireframe(xs, ys, zs, color="#7f7f7f", lw=0.45, alpha=0.22, rstride=2, cstride=2)

    other_mask = np.ones(N, dtype=bool)
    other_mask[top_idx] = False
    ax3d.scatter(
        pos_ejemplo_3d[other_mask, 0], pos_ejemplo_3d[other_mask, 1], pos_ejemplo_3d[other_mask, 2],
        s=16, color="#555555", alpha=0.38, depthshade=True,
        label=r"Shell atoms ($kR_{\mathrm{out}}$)",
    )
    ax3d.scatter(
        pos_ejemplo_3d[top_idx, 0], pos_ejemplo_3d[top_idx, 1], pos_ejemplo_3d[top_idx, 2],
        s=26 + 320 * w_j[top_idx], color="black", alpha=0.78, depthshade=False,
    )

    is_rad = frad_j[top_idx] >= 0.5
    for mask_j, color, lbl in [
        (is_rad, "#d62728", r"Radial dipole ($f_{\mathrm{rad},j} \geq 0.5$)"),
        (~is_rad, "#1f77b4", r"Tangential dipole ($f_{\mathrm{rad},j} < 0.5$)"),
    ]:
        sel = top_idx[mask_j]
        if len(sel) > 0:
            ax3d.quiver(
                pos_ejemplo_3d[sel, 0], pos_ejemplo_3d[sel, 1], pos_ejemplo_3d[sel, 2],
                dip_real[sel, 0] * scale, dip_real[sel, 1] * scale, dip_real[sel, 2] * scale,
                color=color, lw=1.7, arrow_length_ratio=0.28, label=lbl,
            )

    R_lim = R_out * 1.16
    ax3d.set_xlim(-R_lim, R_lim)
    ax3d.set_ylim(-R_lim, R_lim)
    ax3d.set_zlim(-R_lim, R_lim)
    ax3d.set_box_aspect([1, 1, 1])
    ax3d.set_xlabel(r"$kx$", labelpad=5)
    ax3d.set_ylabel(r"$ky$", labelpad=5)
    ax3d.set_zlabel(r"$kz$", labelpad=6)
    ax3d.view_init(elev=22, azim=-58)
    ax3d.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=8.2,
                frameon=True, framealpha=0.92)

    save_fig(fig3d, "fig5b_modo_3d_eta0.9_b30", pad_inches=0.05)


# =============================================================================
# FIG. 7b: kr_min cutoff sensitivity merged 1x3 (with patched layout)
# =============================================================================
def make_fig7b_sensibilidad(npz_path=DATA_DIR / "sensibilidad_krmin_N100_b30.npz"):
    print("[Fig 7b] Generating fig7b_sensibilidad_krmin...")
    if not npz_path.exists():
        print(f"  [SKIP] Not found: {npz_path}")
        return

    d = np.load(npz_path)
    etas = d["etas"]
    kr_arr = d["kr_vals"].astype(float)
    fmulti = d["fcol"]
    frad_mul = d["frad_col"]
    gmin = d["gmin"]
    n_k = len(kr_arr)

    colores = {0.0: "#1f77b4", 0.9: "#d62728"}
    tick_labels = [f"{x:.2f}" for x in kr_arr]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.6))
    fig.subplots_adjust(wspace=0.45)

    for ie, eta in enumerate(etas):
        c = colores.get(round(float(eta), 1), "#333333")
        m_fm, s_fm = zip(*[mean_sem_finite(fmulti[ie, ik]) for ik in range(n_k)])
        ax1.errorbar(kr_arr, m_fm, yerr=s_fm, color=c, marker="o", ms=4.2, lw=1.6,
                     capsize=2.8, label=rf"$\eta = {eta:.1f}$")

        m_fr, s_fr = zip(*[mean_sem_finite(frad_mul[ie, ik]) for ik in range(n_k)])
        ax2.errorbar(kr_arr, m_fr, yerr=s_fr, color=c, marker="o", ms=4.2, lw=1.6,
                     capsize=2.8, label=rf"$\eta = {eta:.1f}$")

    # (a) f_multi
    ax1.set_xlim(0.12, 0.53)
    ax1.set_ylim(0.0, 0.060)
    ax1.set_yticks([0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    ax1.set_xticks(kr_arr)
    ax1.set_xticklabels(tick_labels)
    ax1.set_xlabel(r"Minimum distance $kr_{\min}$")
    ax1.set_ylabel(r"Multi-atom fraction $f_{\mathrm{multi}}$")
    ax1.text(0.05, 0.91, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=10.5)
    ax1.grid(True, ls=":", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True, framealpha=0.92)

    # (b) <f_rad> multi-atom
    ax2.axhline(1.0 / 3.0, color="gray", ls="--", lw=1.2, label="Isotropic (1/3)")
    ax2.set_xlim(0.12, 0.53)
    ax2.set_ylim(0.15, 0.80)
    ax2.set_xticks(kr_arr)
    ax2.set_xticklabels(tick_labels)
    ax2.set_xlabel(r"Minimum distance $kr_{\min}$")
    ax2.set_ylabel(r"$\langle f_{\mathrm{rad}} \rangle$ ($P_n^{\mathrm{at}} > 4$)")
    ax2.text(0.05, 0.91, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=10.5)
    ax2.grid(True, ls=":", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)

    # (c) Dimer floor Gamma_min vs (kr_min)^2 / 10
    kr_line = np.linspace(0.135, 0.54, 120)
    ax3.plot(kr_line, (kr_line**2) / 10.0, color="black", ls="--", lw=1.4,
             label=r"Dimer $\parallel$: $(kr_{\min})^2 / 10$")
    ax3.plot(kr_line, (kr_line**2) / 5.0, color="gray", ls=":", lw=1.3,
             label=r"Dimer $\perp$: $(kr_{\min})^2 / 5$")

    for ie, eta in enumerate(etas):
        c = colores.get(round(float(eta), 1), "#333333")
        m_gm, s_gm = zip(*[mean_sem_finite(gmin[ie, ik]) for ik in range(n_k)])
        ax3.errorbar(kr_arr, m_gm, yerr=s_gm, color=c, marker="o", ms=4.2, lw=1.6,
                     capsize=2.8, label=rf"$\eta = {eta:.1f}$")

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(0.135, 0.54)
    ax3.xaxis.set_major_locator(FixedLocator(kr_arr))
    ax3.xaxis.set_major_formatter(FixedFormatter(tick_labels))
    ax3.xaxis.set_minor_locator(FixedLocator([]))
    ax3.xaxis.set_minor_formatter(NullFormatter())
    ax3.set_xlabel(r"Minimum distance $kr_{\min}$")
    ax3.set_ylabel(r"Minimum rate $\langle \Gamma_{\min} \rangle / \Gamma_0$", labelpad=2)
    ax3.text(0.05, 0.91, "(c)", transform=ax3.transAxes, fontweight="bold", fontsize=10.5)
    ax3.grid(True, which="both", ls=":", alpha=0.35)
    ax3.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    save_fig(fig, "fig7b_sensibilidad_krmin", pad_inches=0.05)


def main():
    t_tot = time.perf_counter()
    print(f"Exporting all 9 English figures into '{OUT_DIR}/'...\n")

    # Group 1: Figs. 2, 3, 5a, 6, 7a
    set_style_group_npz()
    make_fig2_gmax()
    make_fig3_and_fig7a()
    make_fig5a_frad()
    make_fig6_pt()

    # Group 2: Figs. 1, 4, 5b, 7b
    set_style_group_remaining()
    make_fig1_dicke()
    make_fig4_mapa_gamma_pn()
    make_fig5b_modo_3d()
    make_fig7b_sensibilidad()

    print(f"\n=== DONE: 9 English figures exported to '{OUT_DIR}/' ({time.perf_counter() - t_tot:.1f} s) ===")


if __name__ == "__main__":
    main()