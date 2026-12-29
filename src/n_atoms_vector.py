import time
import numpy as np
from n_atoms_scalar import sample_shell, build_scalar_matrix


def build_vector_matrix_fast(pos, gamma_0=1.0):
    """
    Construye la matriz vectorial 3N x 3N de dipolos acoplados en 3D (vectorizada).
    pos: array (N, 3) en unidades adimensionales k * r.
    M_ij = (3i*gamma_0/4) * (e^{ix}/x) * [A(x)*I3 + B(x)*r_hat r_hat^T]
    A(x) = 1 + i/x - 1/x^2,  B(x) = -1 - 3i/x + 3/x^2.
    """
    N = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]          # (N, N, 3): r_i - r_j
    x = np.linalg.norm(diff, axis=-1)                 # (N, N): distancias kr_ij

    diag_mask = np.eye(N, dtype=bool)
    x_safe = np.where(diag_mask, 1.0, x)              # evita 0/0 en la diagonal

    r_hat = diff / x_safe[:, :, None]                 # (N, N, 3)
    rr = r_hat[:, :, :, None] * r_hat[:, :, None, :]  # (N, N, 3, 3): r_hat r_hat^T

    A = 1.0 + 1j / x_safe - 1.0 / (x_safe**2)
    B = -1.0 - 3j / x_safe + 3.0 / (x_safe**2)
    pref = 0.75j * gamma_0 * (np.exp(1j * x_safe) / x_safe)

    I3 = np.eye(3, dtype=np.complex128)
    blocks = pref[:, :, None, None] * (
        A[:, :, None, None] * I3[None, None, :, :]
        + B[:, :, None, None] * rr
    )

    idx = np.arange(N)
    blocks[idx, idx] = -0.5 * gamma_0 * I3

    # (i, j, alpha, beta) -> (i, alpha, j, beta) -> (3N, 3N)
    return blocks.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N)


def analizar_vectorial(pos, t_vals=None, gamma_0=1.0):
    """
    Diagonaliza M (3N x 3N) y devuelve:
      - gammas: tasas reales -2 Re(lambda_n)
      - deltas: corrimientos Im(lambda_n)
      - pn_atom: numero de participacion por atomo (invariante rotacional, en [1, N])
      - f_rad: fraccion de polarizacion radial por modo (en [0, 1])
      - P_t: poblacion sobreviviente para onda plana en +z polarizada linealmente en x
      - err_traza: |sum(Gamma_n) - 3*N*gamma_0|
    """
    N = pos.shape[0]
    M = build_vector_matrix_fast(pos, gamma_0=gamma_0)
    lambdas, vecs = np.linalg.eig(M)

    gammas = -2.0 * np.real(lambdas)
    deltas = np.imag(lambdas)
    err_traza = abs(np.sum(gammas) - 3.0 * N * gamma_0)
    assert err_traza < 1e-8, f"Error de traza vectorial excedido: {err_traza}"

    # Forma (N, 3, 3N): atomo j, polarizacion alpha, modo n
    vecs_3d = vecs.reshape(N, 3, 3 * N)
    p_atom = np.sum(np.abs(vecs_3d) ** 2, axis=1)
    norm_modo = np.sum(p_atom, axis=0, keepdims=True)
    p_atom /= norm_modo
    pn_atom = 1.0 / np.sum(p_atom ** 2, axis=0)

    # Fraccion de polarizacion radial respecto al origen
    r_norm = np.linalg.norm(pos, axis=1, keepdims=True)
    u_rad = np.divide(pos, r_norm, out=np.zeros_like(pos), where=r_norm > 0)
    proj_rad = np.einsum("ja,jan->jn", u_rad, vecs_3d)
    f_rad = np.sum(np.abs(proj_rad) ** 2, axis=0) / norm_modo[0]

    P_t = None
    if t_vals is not None:
        # Onda plana en +z con polarizacion lineal en x
        c0 = np.zeros(3 * N, dtype=np.complex128)
        c0[0::3] = np.exp(1j * pos[:, 2]) / np.sqrt(N)
        alpha = np.linalg.solve(vecs, c0)
        exp_lt = np.exp(lambdas[:, None] * t_vals[None, :])
        c_t = vecs @ (alpha[:, None] * exp_lt)
        P_t = np.sum(np.abs(c_t) ** 2, axis=0)
        if t_vals[0] == 0.0:
            assert abs(P_t[0] - 1.0) < 1e-8, f"Norma inicial incorrecta: {P_t[0]}"

    return gammas, deltas, pn_atom, f_rad, P_t, err_traza


def min_distancia_pares(pos):
    diff = pos[:, None, :] - pos[None, :, :]
    D = np.linalg.norm(diff, axis=-1)
    return float(np.min(D[~np.eye(len(pos), dtype=bool)]))


def validar_modulo():
    from two_atoms_vector import build_vector_matrix as build_ref

    rng = np.random.default_rng(42)
    pos_test = sample_shell(12, R_ext=4.0, eta=0.5, r_min=0.3, rng=rng)

    M_fast = build_vector_matrix_fast(pos_test)
    M_ref = build_ref(pos_test)
    err_mat = np.max(np.abs(M_fast - M_ref))

    Q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q_rot) < 0:
        Q_rot[:, 0] *= -1
    pos_rot = pos_test @ Q_rot.T

    g1, _, pn1, fr1, pt1, err_tr = analizar_vectorial(
        pos_test, t_vals=np.array([0.0, 1.0, 10.0])
    )
    g2, _, pn2, fr2, _, _ = analizar_vectorial(pos_rot)

    idx1, idx2 = np.argsort(g1), np.argsort(g2)
    err_rot_g = np.max(np.abs(g1[idx1] - g2[idx2]))
    err_rot_pn = np.max(np.abs(pn1[idx1] - pn2[idx2]))
    err_rot_fr = np.max(np.abs(fr1[idx1] - fr2[idx2]))

    # Contraste: P_n crudo (3N) NO es invariante rotacional
    _, v1 = np.linalg.eig(M_fast)
    _, v2 = np.linalg.eig(build_vector_matrix_fast(pos_rot))
    pn_crudo_1 = np.sort(1.0 / np.sum(np.abs(v1) ** 4, axis=0))
    pn_crudo_2 = np.sort(1.0 / np.sum(np.abs(v2) ** 4, axis=0))
    diff_crudo = np.max(np.abs(pn_crudo_1 - pn_crudo_2))

    print("=== VALIDACION n_atoms_vector.py ===")
    print(f"Diferencia vs build_vector_matrix (ref) : {err_mat:.3e}")
    print(f"Error traza (N=12, 3N=36)               : {err_tr:.3e}")
    print(f"Invariancia rotacional Gamma_n          : {err_rot_g:.3e}")
    print(f"Invariancia rotacional P_n^at (correcto): {err_rot_pn:.3e}")
    print(f"Invariancia rotacional f_rad            : {err_rot_fr:.3e}")
    print(f"Fallo rotacional de P_n crudo (3N)      : {diff_crudo:.3e}  <-- NO invariante")
    print(f"Chequeo P(t) pol. x [t=0, 1, 10]        : {np.round(pt1, 4)}")
    assert err_mat < 1e-13 and err_rot_g < 1e-11 and err_rot_pn < 1e-10


def benchmark_tiempos():
    print("\n=== BENCHMARK DE TIEMPOS (1 realizacion 3N x 3N) ===")
    rng = np.random.default_rng(123)
    for N in (50, 100, 150):
        pos = sample_shell(N, R_ext=8.0, eta=0.0, r_min=0.3, rng=rng)
        t0 = time.perf_counter()
        _, _, _, _, _, err_tr = analizar_vectorial(pos)
        dt = time.perf_counter() - t0
        print(f"N={N:3d} (matriz {3*N:3d}x{3*N:3d}) | tiempo={dt:.3f} s | err_traza={err_tr:.2e}")


def piloto_sensibilidad_krmin():
    print("\n=== PILOTO Y SENSIBILIDAD A kr_min (N=50, 10 realizaciones, mismas posiciones ESC/VEC) ===")
    N = 50
    n_real = 10
    kr_mins = (0.1, 0.2, 0.3, 0.5)
    t_loop0 = time.perf_counter()

    for n_lam3 in (0.1, 15.0):
        R0 = np.cbrt(6.0 * (np.pi**2) * N / n_lam3)
        b0_esc = 6.0 * N / (R0**2)
        b0_vec = 1.5 * b0_esc
        print(f"\n--- n*lambda^3 = {n_lam3:4.1f} | kR0 = {R0:.2f} | b0_esc = {b0_esc:.2f} | b0_vec = {b0_vec:.2f} ---")

        for eta in (0.0, 0.8):
            R_ext = R0 / np.cbrt(1.0 - eta**3)
            for kr_min in kr_mins:
                # Semilla reproducible por bloque
                rng = np.random.default_rng(2026)
                gmax_e, fcol_e = [], []
                gmax_v, fcol_v, frad_sub_v = [], [], []
                min_kr_obs = np.inf
                max_delta_v = 0.0

                for _ in range(n_real):
                    pos = sample_shell(N, R_ext, eta=eta, r_min=kr_min, rng=rng)
                    min_kr_obs = min(min_kr_obs, min_distancia_pares(pos))

                    # Escalar
                    M_e = build_scalar_matrix(pos)
                    le, ve = np.linalg.eig(M_e)
                    ge = -2.0 * np.real(le)
                    pe = np.abs(ve) ** 2
                    pe /= np.sum(pe, axis=0, keepdims=True)
                    pne = 1.0 / np.sum(pe ** 2, axis=0)
                    gmax_e.append(np.max(ge))
                    fcol_e.append(np.mean((ge < 0.1) & (pne > 4.0)))

                    # Vectorial
                    gv, dv, pnv, frv, _, _ = analizar_vectorial(pos)
                    gmax_v.append(np.max(gv))
                    max_delta_v = max(max_delta_v, float(np.max(np.abs(dv))))
                    mask_sub = (gv < 0.1) & (pnv > 4.0)
                    fcol_v.append(np.mean(mask_sub))
                    if np.any(mask_sub):
                        frad_sub_v.append(np.mean(frv[mask_sub]))

                fr_txt = f"{np.mean(frad_sub_v):.2f}" if frad_sub_v else "n/a "
                print(
                    f"  eta={eta:.1f} kr_min={kr_min:.1f} (min={min_kr_obs:.2f}) | "
                    f"ESC: Gmax={np.mean(gmax_e):4.2f} f_col={np.mean(fcol_e):.3f} || "
                    f"VEC: Gmax={np.mean(gmax_v):4.2f} f_col={np.mean(fcol_v):.3f} "
                    f"f_rad={fr_txt} max|D|={max_delta_v:7.2f}"
                )

    print(f"\nTiempo del piloto de sensibilidad: {time.perf_counter() - t_loop0:.2f} s")


if __name__ == "__main__":
    t_total0 = time.perf_counter()
    validar_modulo()
    benchmark_tiempos()
    piloto_sensibilidad_krmin()
    print(f"\n=== TIEMPO TOTAL DEL SCRIPT: {time.perf_counter() - t_total0:.2f} s ===")