# CHAOS: A Non-Intrusive Curvature-Informed Plug-In Stabilizer for High-Order Under-Resolved PDE Solvers

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0%20(MIT%20%2B%20No%20Claude)-blue.svg)](LICENSE)

> **Research snapshot (December 2026).** This repository releases the current CHAOS manuscript and the original experiment scripts behind its figures. It is intended mainly to share the idea and make the experiments inspectable. A clean, reusable plug-in package is not part of this snapshot. The manuscript is a research preprint and has not been peer-reviewed.

**CHAOS** (*Curvature-informed Holonomy-Adaptive Optimal Suppressor*) is a non-intrusive, post-step *plug-in* stabilizer for high-order, non-dissipative central discretizations of nonlinear advection-dominated PDEs. It targets the regime in which the cell Reynolds number is large and unresolved dispersive modes otherwise ring, alias, or thermalize.

The repository contains:

- the current CHAOS manuscript (`paper/main.pdf`, LaTeX source, figures),
- the original 1D/2D/3D benchmark scripts used for the paper,
- the same-operator ablation scripts (MER curvature adaptivity vs. static hyper-dissipation),
- the scripts that assemble the manuscript figures.

![Spectral selectivity and exact fourth-order convergence of the CHAOS plug-in](paper/figures/fig1_spectral_convergence.png)

---

## The idea in one screen

A high-order central base solver advances the state normally:

$$
\mathbf{u}^{*} = \Phi_{\Delta t}^{\text{base}}(\mathbf{u}^{n}).
$$

CHAOS only touches the result of that step. Along each coordinate direction $\ell$, it extracts the symmetric high-pass deviation $\boldsymbol{\xi}_\ell = H_{2m,\ell}\mathbf{u}^{*}$, estimates a local oscillatory curvature $\omega_\ell$ and growth rate $\gamma_{\ell,+}$ without FFTs, and applies a bounded, operator-split, symmetric positive-semidefinite (SPD) relaxation:

$$
H_{2,\ell} f = -\frac{1}{4}(f_{\mathbf{j}+\mathbf{e}_\ell}-2f_{\mathbf{j}}+f_{\mathbf{j}-\mathbf{e}_\ell}),
\qquad
H_{2m,\ell} = H_{2,\ell}^{m},
$$

$$
\Gamma_\ell = c_\omega\,\omega_\ell + c_\gamma\,\gamma_{\ell,+},
\qquad
\theta_\ell = \frac{\Delta t\,\Gamma_\ell}{1+\Delta t\,\Gamma_\ell} \in [0,1),
$$

$$
\mathbf{u}^{n+1}
=
\mathcal{P}\!\left(
\mathbf{u}^{*}
-
\frac{1}{d}\sum_{\ell=1}^{d}
H_{2m,\ell}\!\left(\theta_\ell\,H_{2m,\ell}\mathbf{u}^{*}\right)
\right).
$$

- $m=1$ uses $H_2$ (3-point stencil), giving fourth-order hyper-relaxation while preserving a second-order base scheme.
- $m=2$ uses $H_4=H_2^2$ (5-point stencil, `CHAOS-8`), giving eighth-order hyper-relaxation while preserving a fourth-order base scheme.
- $\mathcal{P}$ is optional (e.g. Helmholtz–Hodge projection); it is the identity for unconstrained PDEs.
- `CHAOS-EMA` estimates $(\omega_\ell,\gamma_{\ell,+})$ from three consecutive frames with $O(1)$ memory. `CHAOS-JVP` uses one zero-history matrix-free Jacobian-vector product and a local box average, eliminating the standing-wave blind spot of purely temporal estimators.
- The gain law is dimensionally consistent ($\mathrm{s}^{-1}$ times $\Delta t$), so $\theta_\ell$ stays bounded as $\Delta t \to 0$.

The manuscript proves exact discrete momentum conservation, unconditional $L^2$ contraction on the divergence-free tangent bundle, $\mathcal{O}(h^{4m-1})$ formal consistency (no time-dilation), and an edge-masked graph-Laplacian extension $H_{\mathrm{edge}}=\frac{1}{4}D_{\mathrm{fluid}}^T D_{\mathrm{fluid}}$ with zero cross-wall leakage and exact fluid-interior conservation.

---

## Results reported in the current manuscript

| Study | Main reported result |
| --- | --- |
| 1D Burgers, moving near-inviscid shock ($\nu=10^{-4}$, $101$ points) | Unstabilized central RK3: $L^2=0.617$. `CHAOS-EMA`: $4.65\times10^{-2}$; `CHAOS-JVP`: $4.81\times10^{-2}$; mass error $\sim10^{-14}$. |
| 2D Taylor–Green vortex, exact convergence test ($\nu=0.05$) | `CHAOS-8` EMA and JVP preserve exact 4.00-order convergence; Smagorinsky and Vreman degrade the same 4th-order base solver to 2nd order. At $N=128$: $4.12\times10^{-9}$ vs. $\approx8.7\text{–}9.8\times10^{-5}$. |
| 2D Kelvin–Helmholtz ($Re=10^4$, $256\times128$) | `CHAOS-EMA` ($c=2,4$): $L^2(6)=0.0216\text{–}0.0265$ with energy error $-0.04\%$ to $-0.17\%$; `CHAOS-JVP` tracks the DNS energy spectrum to the grid cutoff $k=64$. At $Re=200$, JVP barely activates ($\bar\theta_{x,y}\le0.011$). |
| 2D wall-bounded cylinder ($Re=100,3000$) | At $Re=100$: $St=0.1819$, $C_D=1.0757$, $C_{L,\mathrm{rms}}=0.1515$, matching the $256\times128$ central baseline; at $Re=3000$ a clean wake on $256\times128$. Fluid-interior conservation $6.0\times10^{-18}$–$6.6\times10^{-17}$ and strictly zero cross-wall leakage. |
| 3D Taylor–Green vortex ($Re=1600$, $64^3$, 4th-order base) | $L^2(\varepsilon)$ vs. $512^3$ DNS: $8.23\times10^{-4}$ (`CHAOS-8 JVP`), $8.49\times10^{-4}$ (EMA $c=6$), $8.67\times10^{-4}$ (EMA $c=3$), vs. Sigma $1.73\times10^{-3}$, Vreman $1.82\times10^{-3}$, Dynamic Smagorinsky $2.54\times10^{-3}$. Laminar-transition error (EMA $c=3$): $6.27\times10^{-5}$. On $128^3$: $L^2(\varepsilon)=3.02\times10^{-4}$ and model dissipation drops by $3.2\times$. |
| Same-operator ablation (fixing $H_4\Theta H_4$) | Static $\theta_0$ fails time-step invariance ($+121\%$ laminar-error drift); fixed-rate $\chi_0$ fails velocity-scale similarity ($+27\%$). EMA/JVP adaptivity preserves both (0.000% drift over a $25\times$ velocity span), self-adapts across $Re=100\to1600\to\infty$, and protects a $4:1$ stretched grid. |

These numbers are as reported in the manuscript; the repository provides the original scripts, not a continuously integrated benchmark harness.

---

## Repository layout

| Path | Contents |
| --- | --- |
| `paper/` | Current CHAOS manuscript: `main.pdf`, `main.tex`, `references.bib`, `figures/`, and the figure-assembly scripts. |
| `Burgers/` | 1D Burgers experiments: long-time viscous case, moving/stationary shocks, five FFT-free estimators. |
| `K-H/` | 2D Kelvin–Helmholtz ($Re=10^4, 200$) and Brinkman-penalized wall-bounded cylinder ($Re=100, 3000$). |
| `tgv/` | 3D Taylor–Green vortex: 2nd-order and 4th-order base schemes, LES baselines, 256³ pseudo-spectral DNS. |
| `ablation/` | Same-operator ablation (curvature adaptivity vs. static hyper-dissipation; $\Delta t$, velocity-scale, Reynolds-number, and stretched-grid tests). |
| `generate_figB_theta_xray.py` | Support code for the $\theta$-field / dissipation X-ray figure. |
| `LICENSE` | MIT + NO CLAUDE License (MITNC-1.0), copied from the author's [Potato](https://github.com/NACHN/Potato) repository. |
| `CITATION.cff` | Software citation metadata. |

---

## Reproducing the experiments

### Requirements

- Python 3.9+ with `numpy`, `scipy`, `matplotlib`.
- `torch` is additionally required by `tgv/run_dns_tgv3d_256.py` and `tgv/run_tgv3d_4th_all_cached.py` (the 256³ DNS uses PyTorch FFTs).
- LaTeX (with `elsarticle`, `algorithm`, `algorithmic`) to rebuild `paper/main.pdf`; `pdflatex`/`bibtex` are enough.

No large intermediate results are committed. In particular, the 512³ TGV reference history used by the 3D comparison is the public dataset of Dairay et al. (2017): it is available from [Zenodo record 2577239](https://zenodo.org/records/2577239) under CC BY 4.0. Download `TGV_Re1600.dat` and save it as `TGV_Re1600_ref512.dat` in the run directory before running the 3D scripts that need it (or point `REF512_PATH` at it).

### Quick 1D checks and figures 1–3

```bash
python Burgers/benchmark_5_estimators.py
python Burgers/test_moving_inviscid.py
python paper/regen_figs_1_2_3.py
```

The last command regenerates the 1D/2D-convergence figures into `paper/figures/` and may overwrite the released copies. It uses the original scripts, including the hard-coded 2D convergence table for panel (b).

### 2D Kelvin–Helmholtz and cylinder (figures 4–7)

These runs are substantially heavier. The original workflow used multi-core machines and cached spectral DNS. The scripts take the cache/output directory from `OUT_DIR`:

```bash
export OUT_DIR=/tmp/chaos_kh_bench
python K-H/benchmark_kh_spd_mer.py
python K-H/benchmark_kh_5_estimators.py
python K-H/benchmark_cylinder_spd_mer.py

# Assemble figures 4-7; the DNS caches are read from CHAOS_KH_DIR
# (default /tmp/chaos_kh_bench). Output goes to CHAOS_FIG_DIR.
python paper/regen_figs_4_5_6_7_remote.py
```

`regen_figs_4_5_6_7_remote.py` also computes the $\theta$-X-ray panels and can take a long time.

### 3D Taylor–Green vortex and ablation (figures 8–10)

```bash
export OUT_DIR=/tmp/chaos_tgv_bench
python tgv/benchmark_tgv3d_spd_mer.py
python tgv/benchmark_tgv3d_4th_order.py
python tgv/run_dns_tgv3d_256.py          # requires torch; heavy
python tgv/run_tgv3d_4th_all_cached.py   # requires torch; produces tgv3d_4th_all_cached.npy

export OUT_DIR=/tmp/chaos_ablation
python ablation/benchmark_mer_vs_static_hyper.py
python ablation/run_kh2d_aniso_only.py

# Expects cached TGV results in CHAOS_TGV_DIR, ablation results in
# CHAOS_ABLATION_DIR, and TGV_Re1600_ref512.dat in CHAOS_TGV_DIR.
python paper/regen_figs_8_9_10_remote.py
```

The 3D/2D production runs in the paper were executed with an explicit multi-core configuration inside the scripts; adjust `workers`/`max_workers` to your machine. Some scripts also accept `REF512_PATH` and `KH_DNS_PATH` to locate the reference and cached K-H data. The run directories (`/tmp/chaos_*` by default) are temporary and are not tracked by this repository.

### Notes on the scripts

- These are the original research scripts. They are deliberately kept close to the version used for the manuscript rather than rewritten into a framework.
- The hard-coded output paths in the two 1D plotting scripts were made relative to their own directory; the figure-assembly scripts received minimal import/environment-path fixes so they can find the K-H modules inside this repository.
- The repository does not yet contain a standalone, installable CHAOS plug-in library. The scripts are the reference implementations of the method described in the paper.

---

## Scope of this release

This is the **PDE solver/stabilizer** line of CHAOS. It does not include:

- the companion Model Error Resonance (MER) theory manuscript, which is being revised separately;
- the CHAOS neural-network optimizer experiments (GPT, ResNet, and related branches);
- older exploratory drafts or the internal planning notes;
- large cached simulation outputs or third-party PDFs.

The current CHAOS manuscript is provided for discussion and research use. If you find the idea useful, independent reimplementations, critiques, and improvements are welcome.

---

## Citation

If you use this repository or the CHAOS method, please cite the manuscript:

```bibtex
@misc{dai2026chaos,
  author       = {Dai, Yuntao},
  title        = {{CHAOS}: A Non-Intrusive Curvature-Informed Plug-In Stabilizer for
                  High-Order Under-Resolved {PDE} Solvers},
  year         = {2026},
  howpublished = {\url{https://github.com/NACHN/CHAOS}},
  note         = {Manuscript preprint}
}
```

If you use the 512³ Taylor–Green vortex reference data, please also cite Dairay et al., *Journal of Computational Physics* 337 (2017) 252–274, and follow the CC BY 4.0 terms of the Zenodo dataset.

---

## License

Released under the **MIT + NO CLAUDE License ([MITNC-1.0](LICENSE))** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — permissive MIT terms for the open community, explicitly excluding Anthropic, PBC and its affiliates/models. The license text is copied verbatim from the author's [Potato](https://github.com/NACHN/Potato) repository and covers the software, research scripts, prose, documentation, benchmarks, and datasets in this repository.

---

## Contact

Yuntao Dai (NACHN) — contact@daiyuntao.com
