import os
import numpy as np
import matplotlib.pyplot as plt


def sample_shell(N, R_ext, eta=0.0, r_min=0.0, rng=None, max_attempts=200000):
    """
    Genera N posiciones uniformes en volumen dentro de una cáscara esférica
    de radio exterior R_ext y radio interior R_int = eta * R_ext.
    - eta = 0.0 -> esfera llena.
    - 0 < eta < 1 -> cáscara esférica.
    - r_min > 0 -> distancia mínima permitida entre cualquier par de átomos.
    """
    if rng is None:
        rng = np.random.default_rng()
    if not (0.0 <= eta < 1.0):
        raise ValueError("eta debe cumplir 0 <= eta < 1.")

    def _draw(n):
        u = rng.random(n)
        r = R_ext * np.cbrt(eta**3 + u * (1.0 - eta**3))
        cos_theta = rng.uniform(-1.0, 1.0, size=n)
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
        x = r * sin_theta * np.cos(phi)
        y = r * sin_theta * np.sin(phi)
        z = r * cos_theta
        return np.column_stack((x, y, z))

    if r_min <= 0.0:
        return _draw(N)

    puntos = np.empty((N, 3), dtype=float)
    aceptados = 0
    intentos = 0

    while aceptados < N:
        if intentos >= max_attempts:
            raise RuntimeError(
                f"Solo se colocaron {aceptados}/{N} átomos con r_min={r_min}, "
                f"R_ext={R_ext}, eta={eta}. Reduce r_min o aumenta R_ext."
            )
        intentos += 1
        candidato = _draw(1)[0]
        if aceptados == 0:
            puntos[0] = candidato
            aceptados = 1
            continue

        dists = np.linalg.norm(puntos[:aceptados] - candidato, axis=1)
        if np.all(dists >= r_min):
            puntos[aceptados] = candidato
            aceptados += 1

    return puntos


def build_scalar_matrix(pos, gamma_0=1.0):
    N = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]
    D = np.linalg.norm(diff, axis=2)

    M = np.full((N, N), -0.5 * gamma_0, dtype=complex)
    off_diag = ~np.eye(N, dtype=bool)
    r_ij = D[off_diag]

    M[off_diag] = 1j * (0.5 * gamma_0) * np.exp(1j * r_ij) / r_ij
    return M


def _dibujar_esfera_guia(ax, R, color="steelblue", alpha=0.12):
    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 16)
    xs = R * np.outer(np.cos(u), np.sin(v))
    ys = R * np.outer(np.sin(u), np.sin(v))
    zs = R * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(xs, ys, zs, color=color, alpha=alpha, linewidth=0.6)


def _panel_3d_modo(fig, ax, pos, vec, gamma_val, R_ext, eta, titulo):
    pesos = np.abs(vec) ** 2
    pesos /= np.sum(pesos)

    _dibujar_esfera_guia(ax, R_ext, color="steelblue", alpha=0.14)
    if eta > 0.0:
        _dibujar_esfera_guia(ax, eta * R_ext, color="gray", alpha=0.10)

    # Sombra en el plano inferior z = -R_ext para facilitar la ubicación espacial
    ax.scatter(
        pos[:, 0], pos[:, 1], np.full(len(pos), -R_ext),
        color="gray", alpha=0.18, s=12
    )

    sc = ax.scatter(
        pos[:, 0], pos[:, 1], pos[:, 2],
        c=pesos, cmap="inferno", s=35 + 450 * pesos, edgecolors="k", linewidths=0.3
    )
    fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.08, label=r"$|v_{n,j}|^2$")

    lim = R_ext * 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("kx")
    ax.set_ylabel("ky")
    ax.set_zlabel("kz")
    ax.set_title(f"{titulo} ($\\Gamma={gamma_val:.3f}$)")


def visualizar_modos(pos, R_ext, eta=0.0, gamma_0=1.0, titulo="Modos colectivos", guardar_en=None):
    M = build_scalar_matrix(pos, gamma_0=gamma_0)
    lambdas, vecs = np.linalg.eig(M)

    gammas = -2.0 * np.real(lambdas)
    deltas = np.imag(lambdas)

    # Orden descendente: índice 0 = más rápido (superradiante), índice -1 = más lento (subradiante)
    idx = np.argsort(gammas)[::-1]
    gammas = gammas[idx]
    deltas = deltas[idx]
    vecs = vecs[:, idx]

    fig = plt.figure(figsize=(13, 10))
    fig.suptitle(titulo, fontsize=14)

    # --- Panel 1: Plano complejo ---
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.scatter(deltas, gammas, s=30, alpha=0.85)
    ax1.axhline(gamma_0, color="gray", linestyle="--", label=r"$\Gamma_0$")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Corrimiento $\Delta_n / \Gamma_0$")
    ax1.set_ylabel(r"Tasa de decaimiento $\Gamma_n / \Gamma_0$")
    ax1.set_title("Plano de autovalores")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    # --- Panel 2: Espectro ordenado ---
    ax2 = fig.add_subplot(2, 2, 2)
    modos = np.arange(1, len(gammas) + 1)
    ax2.semilogy(modos, gammas, "o-", markersize=4)
    ax2.axhline(gamma_0, color="gray", linestyle="--")
    ax2.set_xlabel("Índice del modo $n$ (de mayor a menor $\\Gamma_n$)")
    ax2.set_ylabel(r"$\Gamma_n / \Gamma_0$")
    ax2.set_title("Espectro de tasas")
    ax2.grid(True, which="both", alpha=0.3)

    # --- Panel 3: Modo más superradiante (n = 0) ---
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    _panel_3d_modo(fig, ax3, pos, vecs[:, 0], gammas[0], R_ext, eta, "Modo más superradiante")

    # --- Panel 4: Modo más subradiante (n = -1) ---
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    _panel_3d_modo(fig, ax4, pos, vecs[:, -1], gammas[-1], R_ext, eta, "Modo más subradiante")

    plt.tight_layout()
    if guardar_en:
        os.makedirs(os.path.dirname(guardar_en), exist_ok=True)
        plt.savefig(guardar_en, dpi=200)
    plt.show()


if __name__ == "__main__":
    gamma_0 = 1.0
    rng = np.random.default_rng(seed=42)

    # 1. Prueba rápida de exclusión r_min + traza en esfera llena vs cáscara
    N = 50
    R_ext = 5.0
    r_min = 0.5  # distancia mínima en unidades de k*r

    for nombre, eta in [("Esfera llena (eta=0.0)", 0.0), ("Cáscara (eta=0.8)", 0.8)]:
        pos = sample_shell(N, R_ext, eta=eta, r_min=r_min, rng=rng)
        diff = pos[:, None, :] - pos[None, :, :]
        D = np.linalg.norm(diff, axis=2)
        min_dist = np.min(D[~np.eye(N, dtype=bool)])

        M = build_scalar_matrix(pos, gamma_0=gamma_0)
        gammas = np.sort(-2.0 * np.real(np.linalg.eigvals(M)))[::-1]
        err_traza = abs(np.sum(gammas) - N * gamma_0)

        print(f"{nombre:24s} | min(r_ij)={min_dist:.3f} | err_traza={err_traza:.2e} "
              f"| Gamma_max={gammas[0]:.3f} | Gamma_min={gammas[-1]:.5f}")

        visualizar_modos(
            pos,
            R_ext=R_ext,
            eta=eta,
            gamma_0=gamma_0,
            titulo=f"{nombre} — N={N}, kR={R_ext}, r_min={r_min}",
            guardar_en=f"figs/modos_eta{eta:.1f}_N{N}_kR{R_ext}.png",
        )