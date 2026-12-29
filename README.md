# Single-photon superradiance and subradiance in discrete uniform spheres and finite-thickness spherical shells with vectorial dipole coupling

[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25742096.svg)](https://doi.org/10.5281/zenodo.25742096)
[![Code & Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25741311.svg)](https://doi.org/10.5281/zenodo.25741311)

Code, numerical data, and figure-generation scripts accompanying the preprint:

> **Uriel Rodríguez Serrano**, *"Single-photon superradiance and subradiance in discrete uniform spheres and finite-thickness spherical shells with vectorial dipole coupling"* (2026).

## Overview

We numerically investigate collective spontaneous emission (superradiance and subradiance) in the single-excitation linear-optics regime for discrete, randomly distributed ensembles of $N \le 150$ immobile two-level atoms at constant atomic density ($n\lambda^3 \le 66.2$, $b_0^{\mathrm{sc}} \le 30$). We compare a filled uniform sphere ($\eta = 0$) against finite-thickness spherical shells ($\eta = R_{\mathrm{in}}/R_{\mathrm{out}} \in \{0.5, 0.8, 0.9\}$), contrasting the $N\times N$ scalar approximation with the full $3N\times 3N$ vectorial electromagnetic dipole coupling.

Key results:
- **Superradiance ($\Gamma_{\max}$):** preserves the $\text{sphere} > \text{shell}$ geometric hierarchy ($\eta = 0.0, 0.5 > \eta = 0.8 > \eta = 0.9$) in both scalar and vectorial models.
- **Total vs. multi-atom subradiance ($f_{\mathrm{tot}}$ vs. $f_{\mathrm{multi}}$):** near-field $1/(kr)^3$ localized dimers ($P_n^{\mathrm{at}} \approx 2$) cause a sharp drop and geometric collapse in $f_{\mathrm{tot}}$, whereas filtering multi-atom modes ($P_n^{\mathrm{at}} > 4$) recovers the $\text{sphere} > \text{shell}$ hierarchy in the dense regime ($n\lambda^3 \sim 20\text{--}66$).
- **Radial polarization anisotropy:** localized subradiant modes remain isotropic ($\langle f_{\mathrm{rad}} \rangle \approx 1/3$), while multi-atom modes in thin shells ($\eta = 0.9$) develop predominantly radial polarization ($\langle f_{\mathrm{rad}} \rangle \approx 2/3$ at $N=100$).
- **Time evolution $P(t)$:** under a transverse plane wave, the long-time surviving population collapses across all geometries; a radial-polarization initial state with a plane-wave phase $e^{ikz_j}$ does not selectively excite the radial modes of the thin shell.

## Repository Structure

```text
.
├── manuscript/    # Compiled preprint PDF (main_en.pdf)
├── figs_en/       # Publication-ready vector PDF figures (Figs. 1–7)
├── data/          # Cached NumPy (.npz) datasets from the main numerical sweeps
├── src/           # Validation, simulation, and figure-export Python scripts
├── requirements.txt
└── LICENSE
```

## Quick Start

### 1. Install dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Regenerate all manuscript figures (~10 s)
All heavy simulation sweeps are precomputed and stored in `data/*.npz`. To regenerate the 9 publication PDFs in `figs_en/`:
```bash
python src/export_figs_en.py
```

### 3. Run validation tests and full simulations from scratch
Run commands from the repository root (with `PYTHONPATH=src` if needed):

| Paper item | Script | Cached data (`data/`) |
| :--- | :--- | :--- |
| Table I (scalar dimer) | `python src/two_atoms.py` | — |
| Table I (vectorial dimer) | `python src/two_atoms_vector.py` | — |
| Table I ($N$-atom vectorial engine) | `python src/n_atoms_vector.py` | — |
| Table I & Fig. 1 (Dicke / timed-Dicke) | `python src/compuerta1_dicke.py` | — |
| Fig. 2 ($\Gamma_{\max}$ sweep, $N=100$) | `python src/sweep_vector_vs_scalar.py` | `sweep_vec_vs_esc_N100.npz` |
| Figs. 3 & 7a (density sweep & $N$-control) | `python src/sweep_density_v1.py` | `sweep_density_v1.npz` |
| Fig. 4 ($\Gamma_n$ vs. $P_n^{\mathrm{at}}$ map) | `python src/export_figs_en.py` | `mapa_gamma_pn_N100_b30.npz` |
| Figs. 5a & 5b (radial polarization & 3D mode) | `python src/confirm_frad_and_3d.py` | `confirm_frad_N100_b30.npz`, `modo_3d_eta0.9_b30.npz` |
| Fig. 6 ($P(t)$ transverse & radial) | `python src/sweep_pt_vec_vs_esc.py` | `sweep_pt_N100_b30.npz` |
| Fig. 7b & $N=150$ check ($kr_{\min}$ sweep) | `python src/compuerta2_final_checks.py` | `sensibilidad_krmin_N100_b30.npz` |

> **Note:** Running `export_figs_en.py` after deleting `mapa_gamma_pn_N100_b30.npz` or `modo_3d_eta0.9_b30.npz` will automatically recompute them from the fixed random seeds (`seed=77` and `seed=202612`).

## Citation

If you use this work, please cite the preprint and/or the archived code and dataset:

```bibtex
@misc{rodriguez_serrano_2026_preprint,
  author       = {Rodríguez Serrano, Uriel},
  title        = {Single-photon superradiance and subradiance in discrete uniform spheres and finite-thickness spherical shells with vectorial dipole coupling},
  year         = {2026},
  howpublished = {Preprint, Zenodo},
  doi          = {10.5281/zenodo.25742096},
  url          = {[https://doi.org/10.5281/zenodo.25742096](https://doi.org/10.5281/zenodo.25742096)}
}

@misc{rodriguez_serrano_2026_code,
  author       = {Rodríguez Serrano, Uriel},
  title        = {Code and data for: Single-photon superradiance and subradiance in discrete uniform spheres and finite-thickness spherical shells with vectorial dipole coupling},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25741311},
  url          = {[https://doi.org/10.5281/zenodo.25741311](https://doi.org/10.5281/zenodo.25741311)}
}
```

## License

- Source code (`src/`): **MIT License**.
- Manuscript, figures, and datasets (`manuscript/`, `figs_en/`, `data/`): **CC BY 4.0**.
