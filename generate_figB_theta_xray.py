import os
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import fft as spfft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "K-H"))
sys.path.insert(0, _HERE)
from benchmark_kh_spd_mer import (
    LX as KH_LX, LY as KH_LY, U0, init_kh, make_wavenumbers,
    project_spectral, vorticity_central, lap_c, conv_skew,
    highpass_x, highpass_y,
)
from benchmark_kh_5_estimators import DirEstimator2D
from benchmark_cylinder_spd_mer import (
    D as CYL_D, R as CYL_R, U_INF, LX as CYL_LX, LY as CYL_LY, CX, CY,
    make_grid_cyl, project_2d, gradx, grady, lap_2d, conv_skew_2d,
    highpass_edge_x, highpass_edge_y, WallDirEMA2D,
)


def run_kh_xray(_):
    t0 = time.time()
    Nx, Ny, Re, T, cfl = 256, 128, 10000.0, 6.0, 0.1
    nu = U0 * KH_LY / Re
    dx, dy, KX, KY, K2, K2_inv = make_wavenumbers(Nx, Ny)
    _, _, u, v = init_kh(Nx, Ny)
    u, v = project_spectral(u, v, KX, KY, K2_inv)

    dt_raw = min(cfl * min(dx, dy) / U0, 0.2 * min(dx, dy)**2 / nu)
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    est_x = DirEstimator2D('ema_rayleigh', Nx, Ny, dt, dx, dy, nu, 2.0, 2.0)
    est_y = DirEstimator2D('ema_rayleigh', Nx, Ny, dt, dx, dy, nu, 2.0, 2.0)

    def rhs(uu, vv):
        return (nu * lap_c(uu, dx, dy) - conv_skew(uu, vv, uu, dx, dy),
                nu * lap_c(vv, dx, dy) - conv_skew(uu, vv, vv, dx, dy))

    def rk3(uu, vv):
        r1u, r1v = rhs(uu, vv)
        u1, v1 = project_spectral(uu + dt * r1u, vv + dt * r1v, KX, KY, K2_inv)
        r2u, r2v = rhs(u1, v1)
        u2, v2 = project_spectral(0.75 * uu + 0.25 * (u1 + dt * r2u),
                                  0.75 * vv + 0.25 * (v1 + dt * r2v), KX, KY, K2_inv)
        r3u, r3v = rhs(u2, v2)
        return project_spectral((1.0 / 3.0) * uu + (2.0 / 3.0) * (u2 + dt * r3u),
                                (1.0 / 3.0) * vv + (2.0 / 3.0) * (v2 + dt * r3v), KX, KY, K2_inv)

    th_x = np.zeros((Nx, Ny)); th_y = np.zeros((Nx, Ny))
    sink = np.zeros((Nx, Ny))
    for _ in range(n_steps):
        u_s, v_s = rk3(u, v)
        hxu, hxv = highpass_x(u_s), highpass_x(v_s)
        hyu, hyv = highpass_y(u_s), highpass_y(v_s)
        th_x = est_x.estimate(u_s, v_s, hxu, hxv)
        th_y = est_y.estimate(u_s, v_s, hyu, hyv)
        du = 0.5 * (highpass_x(th_x * hxu) + highpass_y(th_y * hyu))
        dv = 0.5 * (highpass_x(th_x * hxv) + highpass_y(th_y * hyv))
        sink = 0.5 * (th_x * (hxu**2 + hxv**2) + th_y * (hyu**2 + hyv**2)) / dt
        u, v = project_spectral(u_s - du, v_s - dv, KX, KY, K2_inv)

    w = vorticity_central(u, v, dx, dy)
    print(f"[K-H X-Ray 256x128] done in {time.time()-t0:.1f}s", flush=True)
    return {'w': w, 'th_x': th_x, 'th_y': th_y, 'sink': sink}


def run_cyl_xray(_):
    t0 = time.time()
    Nx, Ny, Re, T, cfl = 256, 128, 3000.0, 25.0, 0.25
    nu = U_INF * CYL_D / Re
    dx, dy, X, Y, KX, KY, K2_inv, chi_cyl, chi_sp, phi, mx, my = make_grid_cyl(Nx, Ny)

    dt_raw = min(cfl * dx / U_INF, 0.15 * dx * dx / nu)
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    lam_cyl = chi_cyl / (2.0 * dt)
    lam_sp = 25.0 * chi_sp
    pen_denom = 1.0 + dt * (lam_cyl + lam_sp)

    u = U_INF * (1.0 - chi_cyl)
    v = 0.08 * np.exp(-((X - (CX + 1.2 * CYL_D))**2 + (Y - (CY + 0.35 * CYL_D))**2) / (0.35**2)) * (1.0 - chi_cyl)
    u, v = project_2d(u, v, KX, KY, K2_inv)

    est_x = WallDirEMA2D(Nx, Ny, dt, dx, 2.0, 2.0)
    est_y = WallDirEMA2D(Nx, Ny, dt, dx, 2.0, 2.0)

    def rhs(uu, vv):
        return (nu * lap_2d(uu, dx, dy) - conv_skew_2d(uu, vv, uu, dx, dy),
                nu * lap_2d(vv, dx, dy) - conv_skew_2d(uu, vv, vv, dx, dy))

    def pen_proj(uu, vv):
        return project_2d((uu + dt * lam_sp * U_INF) / pen_denom, vv / pen_denom, KX, KY, K2_inv)

    th_x = np.zeros((Nx, Ny)); th_y = np.zeros((Nx, Ny))
    sink = np.zeros((Nx, Ny))
    for _ in range(n_steps):
        r1u, r1v = rhs(u, v)
        u1, v1 = pen_proj(u + dt * r1u, v + dt * r1v)
        r2u, r2v = rhs(u1, v1)
        u2, v2 = pen_proj(0.75 * u + 0.25 * (u1 + dt * r2u), 0.75 * v + 0.25 * (v1 + dt * r2v))
        r3u, r3v = rhs(u2, v2)
        u_s, v_s = pen_proj((1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * r3u),
                            (1.0 / 3.0) * v + (2.0 / 3.0) * (v2 + dt * r3v))

        hxu, hxv = highpass_edge_x(u_s, mx), highpass_edge_x(v_s, mx)
        hyu, hyv = highpass_edge_y(u_s, my), highpass_edge_y(v_s, my)
        th_x = est_x.estimate(hxu, hxv)
        th_y = est_y.estimate(hyu, hyv)
        du = 0.5 * (highpass_edge_x(th_x * hxu, mx) + highpass_edge_y(th_y * hyu, my))
        dv = 0.5 * (highpass_edge_x(th_x * hxv, mx) + highpass_edge_y(th_y * hyv, my))
        sink = 0.5 * (th_x * (hxu**2 + hxv**2) + th_y * (hyu**2 + hyv**2)) / dt * phi
        u, v = project_2d(u_s - du, v_s - dv, KX, KY, K2_inv)

    w = gradx(v, dx) - grady(u, dy)
    print(f"[Cylinder X-Ray 256x128] done in {time.time()-t0:.1f}s", flush=True)
    return {'w': w, 'th_x': th_x * phi, 'th_y': th_y * phi, 'sink': sink}


if __name__ == "__main__":
    out_dir = os.environ.get("OUT_DIR", ".")
    os.makedirs(out_dir, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(run_kh_xray, None)
        f2 = ex.submit(run_cyl_xray, None)
        kh = f1.result()
        cyl = f2.result()

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.2), layout='constrained')
    fig.suptitle("Mechanism X-Ray: Localized MER Activation $\\theta(\\mathbf{x}, t)$ and Surgical Energy Sink Density", fontsize=14)

    # Row 0: 2D Kelvin-Helmholtz (Re=10000, T=6s)
    w_kh = kh['w']; vm = float(np.percentile(np.abs(w_kh), 99.5))
    im0 = axes[0, 0].imshow(w_kh.T, origin='lower', extent=[0, KH_LX, 0, KH_LY], cmap='RdBu_r', vmin=-vm, vmax=vm, aspect='equal')
    axes[0, 0].set_title("(a) K-H Re=10000: Vorticity $\\omega_z$"); axes[0, 0].set_xlabel("x"); axes[0, 0].set_ylabel("y")
    fig.colorbar(im0, ax=axes[0, 0], shrink=0.8)

    th_kh = 0.5 * (kh['th_x'] + kh['th_y'])
    im1 = axes[0, 1].imshow(th_kh.T, origin='lower', extent=[0, KH_LX, 0, KH_LY], cmap='inferno', vmin=0, vmax=0.7, aspect='equal')
    axes[0, 1].set_title("(b) K-H: MER Activation $\\theta_{\\mathrm{eff}}(\\mathbf{x}, t)$"); axes[0, 1].set_xlabel("x"); axes[0, 1].set_ylabel("y")
    fig.colorbar(im1, ax=axes[0, 1], shrink=0.8)

    sk_kh = np.log10(np.maximum(kh['sink'], 1e-10))
    im2 = axes[0, 2].imshow(sk_kh.T, origin='lower', extent=[0, KH_LX, 0, KH_LY], cmap='magma', vmin=-8, vmax=-2, aspect='equal')
    axes[0, 2].set_title("(c) K-H: $\\log_{10}$ MER Dissipation Density $\\mathcal{D}_{\\mathrm{MER}}$"); axes[0, 2].set_xlabel("x"); axes[0, 2].set_ylabel("y")
    fig.colorbar(im2, ax=axes[0, 2], shrink=0.8)

    # Row 1: 2D Wall-Bounded Cylinder (Re=3000, T=25s)
    im3 = axes[1, 0].imshow(cyl['w'].T, origin='lower', extent=[0, CYL_LX, 0, CYL_LY], cmap='RdBu_r', vmin=-8, vmax=8, aspect='equal')
    axes[1, 0].add_patch(plt.Circle((CX, CY), CYL_R, color='black', zorder=5))
    axes[1, 0].set_xlim(0, 10.2); axes[1, 0].set_title("(d) Cylinder Re=3000: Vorticity $\\omega_z$"); axes[1, 0].set_xlabel("x/D"); axes[1, 0].set_ylabel("y/D")
    fig.colorbar(im3, ax=axes[1, 0], shrink=0.8)

    th_cyl = 0.5 * (cyl['th_x'] + cyl['th_y'])
    im4 = axes[1, 1].imshow(th_cyl.T, origin='lower', extent=[0, CYL_LX, 0, CYL_LY], cmap='inferno', vmin=0, vmax=0.7, aspect='equal')
    axes[1, 1].add_patch(plt.Circle((CX, CY), CYL_R, color='white', ec='black', lw=1.0, zorder=5))
    axes[1, 1].set_xlim(0, 10.2); axes[1, 1].set_title("(e) Cylinder: Wall-SPD-MER $\\theta_{\\mathrm{eff}}$ (0 in solid)"); axes[1, 1].set_xlabel("x/D"); axes[1, 1].set_ylabel("y/D")
    fig.colorbar(im4, ax=axes[1, 1], shrink=0.8)

    sk_cyl = np.log10(np.maximum(cyl['sink'], 1e-10))
    im5 = axes[1, 2].imshow(sk_cyl.T, origin='lower', extent=[0, CYL_LX, 0, CYL_LY], cmap='magma', vmin=-8, vmax=-1, aspect='equal')
    axes[1, 2].add_patch(plt.Circle((CX, CY), CYL_R, color='white', ec='black', lw=1.0, zorder=5))
    axes[1, 2].set_xlim(0, 10.2); axes[1, 2].set_title("(f) Cylinder: $\\log_{10}$ MER Dissipation Density"); axes[1, 2].set_xlabel("x/D"); axes[1, 2].set_ylabel("y/D")
    fig.colorbar(im5, ax=axes[1, 2], shrink=0.8)

    out_png = os.path.join(out_dir, "figB_theta_spatial_activation.png")
    fig.savefig(out_png, dpi=220)
    print(f"Saved Figure B to {out_png}", flush=True)
