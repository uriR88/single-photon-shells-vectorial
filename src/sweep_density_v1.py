import os
import time
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("data", exist_ok=True)
os.makedirs("figs", exist_ok=True)


# ==============================================================================
# 1. GEOMETRIA Y MATRICES (convenciones ya validadas en unidades k*r, Gamma_0=1)
# ==============================================================================

def sample_shell(N, R_ext, eta=0.0, r_min=0.3, rng=None, max_attempts=500000):
    """
    Muestrea N posiciones uniformes en volumen dentro de una cascara esferica
    de radio exterior R_ext y razon interior eta = R_int / R_ext (en unidades k*r),
    con exclusion de esfera dura kr_ij >= r_min.
    """
    if rng is None:
        rng = np.random.default_rng()
    pos = np.empty((N, 3), dtype=np.float64)
    count = 0
    attempts = 0
    eta3 = eta ** 3

    while count < N:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"No se pudo ubicar el atomo {count+1}/{N} con R_ext={R_ext:.3f}, "
                f"eta={eta}, r_min={r_min}."
            )
        r = R_ext * np.cbrt(rng.uniform(eta3, 1.0))
        cos_th = rng.uniform(-1.0, 1.0)
        sin_th = np.sqrt(max(0.0, 1.0 - cos_th * cos_th))
        phi = rng.uniform(0.0, 2.0 * np.pi)
        cand = np.array([
            r * sin_th * np.cos(phi),
            r * sin_th * np.sin(phi),
            r * cos_th,
        ])
        if count == 0 or r_min <= 0.0:
            pos[count] = cand
            count += 1
        else:
            d2 = np.sum((pos[:count] - cand) ** 2, axis=1)
            if np.all(d2 >= r_min * r_min):
                pos[count] = cand
                count += 1
    return pos


def build_scalar_matrix(pos, gamma_0=1.0):
    """Matriz escalar N x N: M_ij = (i*gamma_0/2) * exp(i x)/x, diag = -gamma_0/2."""
    N = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]
    x = np.linalg.norm(diff, axis=-1)
    x_safe = np.where(np.eye(N, dtype=bool), 1.0, x)
    M = 0.5j * gamma_0 * np.exp(1j * x_safe) / x_safe
    np.fill_diagonal(M, -0.5 * gamma_0 + 0.0j)
    return M


def build_vector_matrix(pos, gamma_0=1.0):
    """
    Matriz vectorial 3N x 3N (dipolo electrico 3D):
      M_ij = (3i*gamma_0/4) * (e^{ix}/x) * [P(x) I_3 + Q(x) r_hat r_hat^T]
    con P(x) = 1 + i/x - 1/x^2, Q(x) = -1 - 3i/x + 3/x^2, y M_ii = -(gamma_0/2) I_3.
    """
    N = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]
    x = np.linalg.norm(diff, axis=-1)
    x_safe = np.where(np.eye(N, dtype=bool), 1.0, x)

    r_hat = diff / x_safe[:, :, None]
    rr = r_hat[:, :, :, None] * r_hat[:, :, None, :]

    P = 1.0 + 1j / x_safe - 1.0 / (x_safe ** 2)
    Q = -1.0 - 3j / x_safe + 3.0 / (x_safe ** 2)
    pref = 0.75j * gamma_0 * (np.exp(1j * x_safe) / x_safe)

    I3 = np.eye(3, dtype=np.complex128)
    blocks = pref[:, :, None, None] * (
        P[:, :, None, None] * I3[None, None, :, :]
        + Q[:, :, None, None] * rr
    )
    idx = np.arange(N)
    blocks[idx, idx] = -0.5 * gamma_0 * I3
    return blocks.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N)


# ==============================================================================
# 2. METRICAS DE MODOS (invariantes rotacionales: P_n^at, p_n, sigma_n, f_rad)
# ==============================================================================

def metricas_espaciales(pos, p_atom, R_ext):
    """
    A partir de los pesos atomicos normalizados p_atom de forma (N, n_modos):
      - pn_atom: numero de participacion por atomo P_n^at en [1, N]
      - p_norm : fraccion de participacion p_n = P_n^at / N en [1/N, 1]
      - sigma_rel: dispersion espacial RMS normalizada sigma_n / R_ext
    """
    N = pos.shape[0]
    pn_atom = 1.0 / np.sum(p_atom ** 2, axis=0)
    p_norm = pn_atom / float(N)

    # Centroide del modo r_bar_n = sum_j p_{n,j} r_j  -> (n_modos, 3)
    r_bar = p_atom.T @ pos
    # Dispersion RMS sigma_n = sqrt(sum_j p_{n,j} |r_j - r_bar_n|^2)
    diff_r = pos[:, None, :] - r_bar[None, :, :]
    dist2 = np.sum(diff_r ** 2, axis=2)
    sigma_n = np.sqrt(np.sum(p_atom * dist2, axis=0))
    sigma_rel = sigma_n / R_ext
    return pn_atom, p_norm, sigma_rel


def analizar_par(pos, R_ext, gamma_0=1.0):
    """Diagonaliza ambos modelos (escalar y vectorial) sobre las mismas posiciones."""
    N = pos.shape[0]

    # --- Escalar (N x N) ---
    M_e = build_scalar_matrix(pos, gamma_0=gamma_0)
    le, ve = np.linalg.eig(M_e)
    ge = -2.0 * np.real(le)
    err_e = abs(np.sum(ge) - N * gamma_0)
    assert err_e < 1e-8, f"Error traza escalar: {err_e}"

    pe = np.abs(ve) ** 2
    pe /= np.sum(pe, axis=0, keepdims=True)
    pn_e, pnorm_e, sig_e = metricas_espaciales(pos, pe, R_ext)

    # --- Vectorial (3N x 3N) ---
    M_v = build_vector_matrix(pos, gamma_0=gamma_0)
    lv, vv = np.linalg.eig(M_v)
    gv = -2.0 * np.real(lv)
    err_v = abs(np.sum(gv) - 3.0 * N * gamma_0)
    assert err_v < 1e-8, f"Error traza vectorial: {err_v}"

    vecs_3d = vv.reshape(N, 3, 3 * N)
    pv = np.sum(np.abs(vecs_3d) ** 2, axis=1)
    norm_v = np.sum(pv, axis=0, keepdims=True)
    pv /= norm_v
    pn_v, pnorm_v, sig_v = metricas_espaciales(pos, pv, R_ext)

    # Fraccion de polarizacion radial respecto al centro de la nube
    r_norm = np.linalg.norm(pos, axis=1, keepdims=True)
    u_rad = np.divide(pos, r_norm, out=np.zeros_like(pos), where=r_norm > 0)
    proj_rad = np.einsum("ja,jan->jn", u_rad, vecs_3d)
    frad_v = np.sum(np.abs(proj_rad) ** 2, axis=0) / norm_v[0]

    return {
        "esc": (ge, pn_e, pnorm_e, sig_e, err_e),
        "vec": (gv, pn_v, pnorm_v, sig_v, frad_v, err_v),
    }


def resumen_pool(lista_arrays):
    """Devuelve (media, SEM, n_modos) sobre todos los modos acumulados."""
    if not lista_arrays:
        return np.nan, np.nan, 0
    arr = np.concatenate(lista_arrays)
    n = arr.size
    if n == 0:
        return np.nan, np.nan, 0
    mean = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    return mean, sem, int(n)


def sigma_uniforme_rel(eta):
    """Valor teorico de sigma / R_ext para una cascara uniforme de razon eta."""
    return np.sqrt(0.6 * (1.0 - eta ** 5) / (1.0 - eta ** 3))


# ==============================================================================
# 3. BLOQUE 1: BARRIDO EN DENSIDAD n*lambda^3 (N = 100)
# ==============================================================================

def correr_bloque1_densidad(
    N=100,
    n_lam3_vals=None,
    etas=(0.0, 0.5, 0.8, 0.9),
    kr_min=0.3,
    n_real=12,
    seed=20261,
):
    if n_lam3_vals is None:
        n_lam3_vals = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 66.2])

    kR0_vals = np.cbrt(6.0 * (np.pi ** 2) * N / n_lam3_vals)
    b0_esc_vals = 6.0 * N / (kR0_vals ** 2)
    b0_vec_vals = 1.5 * b0_esc_vals

    ne, nd = len(etas), len(n_lam3_vals)
    shape_r = (ne, nd, n_real)
    shape_p = (ne, nd)

    # Arreglos por realizacion
    esc_gmax = np.empty(shape_r); esc_ftot = np.empty(shape_r); esc_fmul = np.empty(shape_r)
    vec_gmax = np.empty(shape_r); vec_ftot = np.empty(shape_r); vec_fmul = np.empty(shape_r)

    # Arreglos acumulados a nivel de modo (media, SEM y conteo)
    def _empty_pool():
        return np.full(shape_p, np.nan), np.full(shape_p, np.nan), np.zeros(shape_p, dtype=int)

    v_frad_loc_m, v_frad_loc_s, v_n_loc = _empty_pool()
    v_frad_mul_m, v_frad_mul_s, v_n_mul = _empty_pool()
    v_pn_loc_m, v_pn_loc_s, _ = _empty_pool()
    v_pn_mul_m, v_pn_mul_s, _ = _empty_pool()
    v_sig_loc_m, v_sig_loc_s, _ = _empty_pool()
    v_sig_mul_m, v_sig_mul_s, _ = _empty_pool()
    e_sig_mul_m, e_sig_mul_s, e_n_mul = _empty_pool()

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    max_err_e, max_err_v = 0.0, 0.0

    print("\n=== BLOQUE 1: BARRIDO EN DENSIDAD n*lambda^3 (N=%d, kr_min=%.2f, n_real=%d) ==="
          % (N, kr_min, n_real))

    for ie, eta in enumerate(etas):
        print(f"\n--- eta = {eta:.1f} (sigma_unif/R_ext = {sigma_uniforme_rel(eta):.3f}) ---")
        for iden, (nl3, R0, b0e) in enumerate(zip(n_lam3_vals, kR0_vals, b0_esc_vals)):
            R_ext = R0 / np.cbrt(1.0 - eta ** 3)
            pool_frad_loc, pool_frad_mul = [], []
            pool_pn_loc, pool_pn_mul = [], []
            pool_sig_loc, pool_sig_mul = [], []
            pool_esig_mul = []

            for ir in range(n_real):
                pos = sample_shell(N, R_ext, eta=eta, r_min=kr_min, rng=rng)
                res = analizar_par(pos, R_ext)

                ge, pn_e, _, sig_e, err_e = res["esc"]
                gv, pn_v, pnorm_v, sig_v, frad_v, err_v = res["vec"]
                max_err_e = max(max_err_e, err_e)
                max_err_v = max(max_err_v, err_v)

                m_e_sub = ge < 0.1
                m_e_mul = m_e_sub & (pn_e > 4.0)
                esc_gmax[ie, iden, ir] = np.max(ge)
                esc_ftot[ie, iden, ir] = np.mean(m_e_sub)
                esc_fmul[ie, iden, ir] = np.mean(m_e_mul)
                if np.any(m_e_mul):
                    pool_esig_mul.append(sig_e[m_e_mul])

                m_v_sub = gv < 0.1
                m_v_loc = m_v_sub & (pn_v <= 4.0)
                m_v_mul = m_v_sub & (pn_v > 4.0)
                vec_gmax[ie, iden, ir] = np.max(gv)
                vec_ftot[ie, iden, ir] = np.mean(m_v_sub)
                vec_fmul[ie, iden, ir] = np.mean(m_v_mul)

                if np.any(m_v_loc):
                    pool_frad_loc.append(frad_v[m_v_loc])
                    pool_pn_loc.append(pnorm_v[m_v_loc])
                    pool_sig_loc.append(sig_v[m_v_loc])
                if np.any(m_v_mul):
                    pool_frad_mul.append(frad_v[m_v_mul])
                    pool_pn_mul.append(pnorm_v[m_v_mul])
                    pool_sig_mul.append(sig_v[m_v_mul])

            v_frad_loc_m[ie, iden], v_frad_loc_s[ie, iden], v_n_loc[ie, iden] = resumen_pool(pool_frad_loc)
            v_frad_mul_m[ie, iden], v_frad_mul_s[ie, iden], v_n_mul[ie, iden] = resumen_pool(pool_frad_mul)
            v_pn_loc_m[ie, iden], v_pn_loc_s[ie, iden], _ = resumen_pool(pool_pn_loc)
            v_pn_mul_m[ie, iden], v_pn_mul_s[ie, iden], _ = resumen_pool(pool_pn_mul)
            v_sig_loc_m[ie, iden], v_sig_loc_s[ie, iden], _ = resumen_pool(pool_sig_loc)
            v_sig_mul_m[ie, iden], v_sig_mul_s[ie, iden], _ = resumen_pool(pool_sig_mul)
            e_sig_mul_m[ie, iden], e_sig_mul_s[ie, iden], e_n_mul[ie, iden] = resumen_pool(pool_esig_mul)

            fr_m = v_frad_mul_m[ie, iden]
            sg_m = v_sig_mul_m[ie, iden]
            pn_m = v_pn_mul_m[ie, iden]
            fr_str = f"{fr_m:.2f}" if np.isfinite(fr_m) else " n/a"
            sg_str = f"{sg_m:.2f}" if np.isfinite(sg_m) else " n/a"
            pn_str = f"{pn_m:.3f}" if np.isfinite(pn_m) else "  n/a"

            print(
                f"n*lam^3={nl3:5.1f} (b0e={b0e:4.1f}) | "
                f"ESC fmul={np.mean(esc_fmul[ie,iden]):.3f} | "
                f"VEC ftot={np.mean(vec_ftot[ie,iden]):.3f} fmul={np.mean(vec_fmul[ie,iden]):.3f} "
                f"(n={v_n_mul[ie,iden]:3d}) | frad_mul={fr_str} sig/R={sg_str} p_n={pn_str} | "
                f"t={time.perf_counter()-t0:5.1f}s"
            )

    print(f"\nBloque 1 listo en {time.perf_counter()-t0:.1f} s | max_err_esc={max_err_e:.2e} | max_err_vec={max_err_v:.2e}")

    return dict(
        b1_N=N, b1_kr_min=kr_min, b1_n_real=n_real,
        b1_etas=np.array(etas), b1_n_lam3=n_lam3_vals,
        b1_kR0=kR0_vals, b1_b0_esc=b0_esc_vals, b1_b0_vec=b0_vec_vals,
        b1_esc_gmax=esc_gmax, b1_esc_ftot=esc_ftot, b1_esc_fmul=esc_fmul,
        b1_vec_gmax=vec_gmax, b1_vec_ftot=vec_ftot, b1_vec_fmul=vec_fmul,
        b1_v_frad_loc_m=v_frad_loc_m, b1_v_frad_loc_s=v_frad_loc_s, b1_v_n_loc=v_n_loc,
        b1_v_frad_mul_m=v_frad_mul_m, b1_v_frad_mul_s=v_frad_mul_s, b1_v_n_mul=v_n_mul,
        b1_v_pn_loc_m=v_pn_loc_m, b1_v_pn_mul_m=v_pn_mul_m, b1_v_pn_mul_s=v_pn_mul_s,
        b1_v_sig_loc_m=v_sig_loc_m, b1_v_sig_loc_s=v_sig_loc_s,
        b1_v_sig_mul_m=v_sig_mul_m, b1_v_sig_mul_s=v_sig_mul_s,
        b1_e_sig_mul_m=e_sig_mul_m, b1_e_sig_mul_s=e_sig_mul_s,
    )


# ==============================================================================
# 4. BLOQUE 2: CONTROL DE TAMANO FINITO A DENSIDAD FIJA (N = 50, 100, 150)
# ==============================================================================

def correr_bloque2_tamano_finito(
    N_vals=(50, 100, 150),
    n_lam3_fixed=(5.0, 50.0),
    etas=(0.0, 0.8, 0.9),
    kr_min=0.3,
    n_real=10,
    seed=20262,
):
    nd, ne, nn = len(n_lam3_fixed), len(etas), len(N_vals)
    shape_r = (nd, ne, nn, n_real)
    shape_p = (nd, ne, nn)

    vec_ftot = np.empty(shape_r)
    vec_fmul = np.empty(shape_r)
    esc_fmul = np.empty(shape_r)
    b0_esc_grid = np.empty((nd, nn))

    def _empty_pool():
        return np.full(shape_p, np.nan), np.full(shape_p, np.nan), np.zeros(shape_p, dtype=int)

    frad_mul_m, frad_mul_s, n_mul = _empty_pool()
    pn_mul_m, pn_mul_s, _ = _empty_pool()
    sig_mul_m, sig_mul_s, _ = _empty_pool()

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    print("\n=== BLOQUE 2: CONTROL A DENSIDAD FIJA (N=%s, n*lam^3=%s, n_real=%d) ==="
          % (N_vals, n_lam3_fixed, n_real))

    for iden, nl3 in enumerate(n_lam3_fixed):
        print(f"\n--- Densidad fija n*lambda^3 = {nl3:.1f} ---")
        for iN, N in enumerate(N_vals):
            R0 = np.cbrt(6.0 * (np.pi ** 2) * N / nl3)
            b0e = 6.0 * N / (R0 ** 2)
            b0_esc_grid[iden, iN] = b0e
            for ie, eta in enumerate(etas):
                R_ext = R0 / np.cbrt(1.0 - eta ** 3)
                pool_frad, pool_pn, pool_sig = [], [], []

                for ir in range(n_real):
                    pos = sample_shell(N, R_ext, eta=eta, r_min=kr_min, rng=rng)
                    res = analizar_par(pos, R_ext)
                    ge, pn_e, _, _, _ = res["esc"]
                    gv, pn_v, pnorm_v, sig_v, frad_v, _ = res["vec"]

                    esc_fmul[iden, ie, iN, ir] = np.mean((ge < 0.1) & (pn_e > 4.0))
                    m_sub = gv < 0.1
                    m_mul = m_sub & (pn_v > 4.0)
                    vec_ftot[iden, ie, iN, ir] = np.mean(m_sub)
                    vec_fmul[iden, ie, iN, ir] = np.mean(m_mul)

                    if np.any(m_mul):
                        pool_frad.append(frad_v[m_mul])
                        pool_pn.append(pnorm_v[m_mul])
                        pool_sig.append(sig_v[m_mul])

                frad_mul_m[iden, ie, iN], frad_mul_s[iden, ie, iN], n_mul[iden, ie, iN] = resumen_pool(pool_frad)
                pn_mul_m[iden, ie, iN], pn_mul_s[iden, ie, iN], _ = resumen_pool(pool_pn)
                sig_mul_m[iden, ie, iN], sig_mul_s[iden, ie, iN], _ = resumen_pool(pool_sig)

                fr = frad_mul_m[iden, ie, iN]
                sg = sig_mul_m[iden, ie, iN]
                pn = pn_mul_m[iden, ie, iN]
                print(
                    f"N={N:3d} (b0e={b0e:4.1f}) eta={eta:.1f} | "
                    f"ESC fmul={np.mean(esc_fmul[iden,ie,iN]):.3f} | "
                    f"VEC ftot={np.mean(vec_ftot[iden,ie,iN]):.3f} fmul={np.mean(vec_fmul[iden,ie,iN]):.3f} "
                    f"(n={n_mul[iden,ie,iN]:3d}) | "
                    f"frad={fr:.2f} sig/R={sg:.2f} p_n={pn:.3f} | t={time.perf_counter()-t0:5.1f}s"
                    if np.isfinite(fr) else
                    f"N={N:3d} (b0e={b0e:4.1f}) eta={eta:.1f} | "
                    f"ESC fmul={np.mean(esc_fmul[iden,ie,iN]):.3f} | "
                    f"VEC ftot={np.mean(vec_ftot[iden,ie,iN]):.3f} fmul={np.mean(vec_fmul[iden,ie,iN]):.3f} "
                    f"(n=  0) | frad= n/a sig/R= n/a p_n=  n/a | t={time.perf_counter()-t0:5.1f}s"
                )

    print(f"\nBloque 2 listo en {time.perf_counter()-t0:.1f} s")

    return dict(
        b2_N_vals=np.array(N_vals),
        b2_n_lam3=np.array(n_lam3_fixed),
        b2_etas=np.array(etas),
        b2_b0_esc=b0_esc_grid,
        b2_esc_fmul=esc_fmul,
        b2_vec_ftot=vec_ftot,
        b2_vec_fmul=vec_fmul,
        b2_frad_mul_m=frad_mul_m, b2_frad_mul_s=frad_mul_s, b2_n_mul=n_mul,
        b2_pn_mul_m=pn_mul_m, b2_pn_mul_s=pn_mul_s,
        b2_sig_mul_m=sig_mul_m, b2_sig_mul_s=sig_mul_s,
    )


# ==============================================================================
# 5. GRAFICADO DE RESULTADOS (FIGURAS LIMPIAS PARA v1.0)
# ==============================================================================

def graficar_todo(npz_path, min_modes_plot=5):
    d = np.load(npz_path)
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5})

    colores = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    # --- FIGURA 1: Barrido en densidad (N=100) ---
    N = int(d["b1_N"])
    etas = d["b1_etas"]
    nl3 = d["b1_n_lam3"]
    b0e = d["b1_b0_esc"]

    def _m_sem(arr):
        return np.mean(arr, axis=-1), np.std(arr, axis=-1, ddof=1) / np.sqrt(arr.shape[-1])

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.suptitle(
        rf"Barrido en densidad $n\lambda^3$ ($N={N}$, $kr_{{\min}}={float(d['b1_kr_min'])}$, "
        rf"{int(d['b1_n_real'])} realizaciones; barras = SEM)",
        fontsize=12.5,
    )

    # Panel (0,0): f_tot
    ax = axes[0, 0]
    for ie, eta in enumerate(etas):
        c = colores[ie]
        me, _ = _m_sem(d["b1_esc_ftot"][ie])
        mv, sv = _m_sem(d["b1_vec_ftot"][ie])
        ax.errorbar(nl3, mv, yerr=sv, color=c, marker="o", lw=2.0, ms=4.5, capsize=2.5,
                    label=rf"VEC $\eta={eta:.1f}$")
        ax.plot(nl3, me, color=c, marker="s", lw=1.3, ms=3.5, ls="--", alpha=0.65,
                label=rf"ESC $\eta={eta:.1f}$")
    ax.axvline(5.0, color="gray", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_ylabel(r"$f_{\mathrm{tot}}$ ($\Gamma_n < 0.1\,\Gamma_0$)")
    ax.set_title("(a) Subradiancia total: colapso vectorial")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8, ncol=2, loc="upper left")

    # Panel (0,1): f_multi (P_n^at > 4)
    ax = axes[0, 1]
    for ie, eta in enumerate(etas):
        c = colores[ie]
        me, _ = _m_sem(d["b1_esc_fmul"][ie])
        mv, sv = _m_sem(d["b1_vec_fmul"][ie])
        ax.errorbar(nl3, mv, yerr=sv, color=c, marker="o", lw=2.0, ms=4.5, capsize=2.5,
                    label=rf"VEC $\eta={eta:.1f}$")
        ax.plot(nl3, me, color=c, marker="s", lw=1.3, ms=3.5, ls="--", alpha=0.65)
    ax.axvline(5.0, color="gray", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_ylabel(r"$f_{\mathrm{multi}}$ ($\Gamma_n < 0.1\,\Gamma_0,\; P_n^{\mathrm{at}} > 4$)")
    ax.set_title(r"(b) Modos subradiantes multi-átomo ($P_n^{\mathrm{at}} > 4$)")
    ax.grid(True, which="both", ls=":", alpha=0.4)

    # Panel (1,0): f_rad separado (multi-atomo vs localizados)
    ax = axes[1, 0]
    ax.axhline(1.0 / 3.0, color="gray", ls="--", lw=1.2, label="Isotrópico (1/3)")
    for ie, eta in enumerate(etas):
        c = colores[ie]
        m_mul = d["b1_v_frad_mul_m"][ie]
        s_mul = d["b1_v_frad_mul_s"][ie]
        n_mul = d["b1_v_n_mul"][ie]
        ok_m = n_mul >= min_modes_plot
        if np.any(ok_m):
            ax.errorbar(nl3[ok_m], m_mul[ok_m], yerr=s_mul[ok_m], color=c, marker="o",
                        lw=2.0, ms=5.0, capsize=2.5, label=rf"$P_n^{{\mathrm{{at}}}}>4$, $\eta={eta:.1f}$")
        m_loc = d["b1_v_frad_loc_m"][ie]
        n_loc = d["b1_v_n_loc"][ie]
        ok_l = n_loc >= min_modes_plot
        if np.any(ok_l):
            ax.plot(nl3[ok_l], m_loc[ok_l], color=c, ls=":", lw=1.3, alpha=0.6)
    ax.axvline(5.0, color="gray", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_ylim(0.15, 0.78)
    ax.set_xlabel(r"Densidad atómica $n\lambda^3$")
    ax.set_ylabel(r"$\langle f_{\mathrm{rad}} \rangle$")
    ax.set_title(r"(c) Polarización radial (— $P_n^{\mathrm{at}}>4$, $\cdots$ localizados)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel (1,1): Tamaño espacial sigma_n / R_ext (multi-atomo vs localizados)
    ax = axes[1, 1]
    for ie, eta in enumerate(etas):
        c = colores[ie]
        m_mul = d["b1_v_sig_mul_m"][ie]
        s_mul = d["b1_v_sig_mul_s"][ie]
        n_mul = d["b1_v_n_mul"][ie]
        ok_m = n_mul >= min_modes_plot
        if np.any(ok_m):
            ax.errorbar(nl3[ok_m], m_mul[ok_m], yerr=s_mul[ok_m], color=c, marker="o",
                        lw=2.0, ms=5.0, capsize=2.5, label=rf"VEC $P_n^{{\mathrm{{at}}}}>4$, $\eta={eta:.1f}$")
        m_loc = d["b1_v_sig_loc_m"][ie]
        n_loc = d["b1_v_n_loc"][ie]
        ok_l = n_loc >= min_modes_plot
        if np.any(ok_l):
            ax.plot(nl3[ok_l], m_loc[ok_l], color=c, ls=":", lw=1.3, alpha=0.6)
        ax.axhline(sigma_uniforme_rel(eta), color=c, ls="--", lw=0.9, alpha=0.4)
    ax.axvline(5.0, color="gray", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"Densidad atómica $n\lambda^3$")
    ax.set_ylabel(r"Extensión espacial $\langle \sigma_n / R_{\mathrm{ext}} \rangle$")
    ax.set_title(r"(d) Extensión espacial (— $P_n^{\mathrm{at}}>4$, $\cdots$ loc., -- nube unif.)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8.2, loc="lower left")

    # Eje superior con b0_esc en la fila superior
    for ax in axes[0]:
        ax_top = ax.twiny()
        ax_top.set_xscale("log")
        ax_top.set_xlim(ax.get_xlim())
        idx_t = [0, 2, 3, 5, 8]
        ax_top.set_xticks(nl3[idx_t])
        ax_top.set_xticklabels([f"{b0e[i]:.1f}" for i in idx_t], fontsize=8.5)
        ax_top.set_xlabel(r"$b_0^{\mathrm{esc}} = 6N/(kR_0)^2$", fontsize=9)

    plt.tight_layout()
    out1 = f"figs/sweep_density_v1_N{N}.png"
    plt.savefig(out1, dpi=220)
    print(f"Figura 1 guardada en: {out1}")

    # --- FIGURA 2: Control de tamaño finito a densidad fija ---
    N_vals = d["b2_N_vals"]
    nl3_fix = d["b2_n_lam3"]
    etas2 = d["b2_etas"]
    col2 = ["#1f77b4", "#ff7f0e", "#d62728"]

    fig2, axes2 = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=160)
    fig2.suptitle(
        r"Control de tamaño finito a densidad fija $n\lambda^3$ (— $n\lambda^3=50$, -- $n\lambda^3=5$; barras = SEM)",
        fontsize=12,
    )

    for iden, (nl, ls_cur) in enumerate(zip(nl3_fix, ["--", "-"])):
        for ie, eta in enumerate(etas2):
            c = col2[ie % len(col2)]
            lbl = rf"$\eta={eta:.1f}$ ($n\lambda^3={nl:.0f}$)"

            # (a) f_multi
            m, s = _m_sem(d["b2_vec_fmul"][iden, ie])
            axes2[0].errorbar(N_vals, m, yerr=s, color=c, ls=ls_cur, marker="o", lw=1.8, capsize=2.5, label=lbl)

            # (b) sigma_n / R_ext y p_n
            ok = d["b2_n_mul"][iden, ie] >= min_modes_plot
            if np.any(ok):
                axes2[1].errorbar(N_vals[ok], d["b2_sig_mul_m"][iden, ie, ok],
                                  yerr=d["b2_sig_mul_s"][iden, ie, ok],
                                  color=c, ls=ls_cur, marker="o", lw=1.8, capsize=2.5, label=lbl)
                axes2[2].errorbar(N_vals[ok], d["b2_frad_mul_m"][iden, ie, ok],
                                  yerr=d["b2_frad_mul_s"][iden, ie, ok],
                                  color=c, ls=ls_cur, marker="o", lw=1.8, capsize=2.5, label=lbl)

    axes2[0].set_title(r"(a) Fracción multi-átomo $f_{\mathrm{multi}}$")
    axes2[0].set_xlabel(r"$N$")
    axes2[0].set_ylabel(r"$f_{\mathrm{multi}}$ (VEC)")
    axes2[0].set_xticks(N_vals)
    axes2[0].grid(True, ls=":", alpha=0.45)
    axes2[0].legend(fontsize=7.8, loc="upper left")

    axes2[1].set_title(r"(b) Extensión $\langle \sigma_n / R_{\mathrm{ext}} \rangle$ ($P_n^{\mathrm{at}}>4$)")
    axes2[1].set_xlabel(r"$N$")
    axes2[1].set_ylabel(r"$\langle \sigma_n / R_{\mathrm{ext}} \rangle$")
    axes2[1].set_xticks(N_vals)
    axes2[1].set_ylim(0.0, 1.05)
    axes2[1].grid(True, ls=":", alpha=0.45)

    axes2[2].axhline(1.0 / 3.0, color="gray", ls="--", lw=1.1)
    axes2[2].set_title(r"(c) Polarización radial $\langle f_{\mathrm{rad}} \rangle$ ($P_n^{\mathrm{at}}>4$)")
    axes2[2].set_xlabel(r"$N$")
    axes2[2].set_ylabel(r"$\langle f_{\mathrm{rad}} \rangle$")
    axes2[2].set_xticks(N_vals)
    axes2[2].set_ylim(0.2, 0.78)
    axes2[2].grid(True, ls=":", alpha=0.45)

    plt.tight_layout()
    out2 = "figs/control_N_fixed_density_v1.png"
    plt.savefig(out2, dpi=220)
    print(f"Figura 2 guardada en: {out2}")
    plt.show()


if __name__ == "__main__":
    d1 = correr_bloque1_densidad(N=100, n_real=12)
    d2 = correr_bloque2_tamano_finito(N_vals=(50, 100, 150), n_lam3_fixed=(5.0, 50.0), n_real=10)
    out_npz = "data/sweep_density_v1.npz"
    np.savez(out_npz, **d1, **d2)
    print(f"\nTodos los datos guardados en: {out_npz}")
    graficar_todo(out_npz)