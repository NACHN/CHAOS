import os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "K-H"))
sys.path.insert(0, _ROOT)
from benchmark_kh_spd_mer import (
    LX as KH_LX, LY as KH_LY, run_coarse_solver, eval_against_dns, isotropic_energy_spectrum,
)
from benchmark_kh_5_estimators import run_2d_estimator, load_dns_cache
from benchmark_cylinder_spd_mer import (
    LX as CYL_LX, LY as CYL_LY, CX, CY, R as CYL_R, run_cylinder,
)
from generate_figB_theta_xray import run_kh_xray, run_cyl_xray


if __name__ == "__main__":
    out_dir = os.environ.get("CHAOS_FIG_DIR", "/tmp/chaos_paper_figs")
    kh_dir = os.environ.get("CHAOS_KH_DIR", "/tmp/chaos_kh_bench")
    os.makedirs(out_dir, exist_ok=True)
    snaps_main = (2.0, 4.0, 6.0)
    dns_hi = load_dns_cache(os.path.join(kh_dir, "dns_768x384_Re10000.npz"), snaps_main)
    print("Loaded cached 768x384 K-H DNS!", flush=True)

    # All jobs for Figs 4, 5, 6, 7 in ONE parallel pool across 104 cores!
    kh_coarse_jobs = [
        ("Smagorinsky LES (RK3)", "smagorinsky_rk3", 256, 128, 10000.0, 6.0, 0.1, snaps_main, {'Cs': 0.17}),
        ("Const Hyper 0.25 (RK3)","const_hyper_rk3", 256, 128, 10000.0, 6.0, 0.1, snaps_main, {'const_theta': 0.25}),
    ]
    kh_est_specs = [
        ("Central (No Stab)", "none",         0.0, 0.0),
        ("CHAOS-EMA",         "ema_rayleigh", 2.0, 2.0),
        ("CHAOS-TKEO",        "tkeo_desa",    1.0, 1.0),
        ("CHAOS-JVP",         "jvp_op",       2.0, 2.0),
        ("CHAOS-AR2",         "rls_ar2",      2.0, 2.0),
        ("CHAOS-Frenet",      "frenet_curv",  1.0, 1.0),
    ]
    kh_est_jobs = [(lbl, k, 256, 128, 10000.0, 6.0, 0.1, snaps_main, cw, cg) for lbl, k, cw, cg in kh_est_specs]

    cyl_jobs = [
        ("Ref 512x256 (RK3)",     "central_rk3",      512, 256, 100.0, 55.0, 0.25, {}),
        ("Central 256 (RK3)",     "central_rk3",      256, 128, 100.0, 55.0, 0.25, {}),
        ("Smagorinsky 256",       "smagorinsky",      256, 128, 100.0, 55.0, 0.25, {}),
        ("Wall-Hyper 0.25",       "wall_const_hyper", 256, 128, 100.0, 55.0, 0.25, {'const_theta': 0.25}),
        ("Wall-CHAOS (c=2)",      "wall_spd_mer",     256, 128, 100.0, 55.0, 0.25, {'c_omega': 2.0, 'c_gamma': 2.0}),
        ("Central (RK3, NoStab)", "central_rk3",      256, 128, 3000.0, 30.0, 0.25, {}),
        ("Smagorinsky LES",       "smagorinsky",      256, 128, 3000.0, 30.0, 0.25, {}),
        ("Wall-CHAOS (c=2)",      "wall_spd_mer",     256, 128, 3000.0, 30.0, 0.25, {'c_omega': 2.0, 'c_gamma': 2.0}),
    ]

    with ProcessPoolExecutor(max_workers=20) as ex:
        f_khc = [ex.submit(run_coarse_solver, j) for j in kh_coarse_jobs]
        f_khe = [ex.submit(run_2d_estimator, j) for j in kh_est_jobs]
        f_cyl = [ex.submit(run_cylinder, j) for j in cyl_jobs]
        f_xkh = ex.submit(run_kh_xray, None)
        f_xcy = ex.submit(run_cyl_xray, None)

        res_khc = {r['label']: r for r in [f.result() for f in f_khc]}
        res_khe_list = [f.result() for f in f_khe]
        res_khe = {r['label']: r for r in res_khe_list}
        res_cyl = [f.result() for f in f_cyl]
        kh_x = f_xkh.result()
        cyl_x = f_xcy.result()

    # --- FIGURE 4: 2D K-H Vorticity (NO Orig CHAOS, NO SPD-MER) ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5), layout='constrained')
    fig.suptitle(r"2D Kelvin-Helmholtz ($Re=10000$) Vorticity Field at $T=6.0\mathrm{s}$: $768\times 384$ DNS vs. $256\times 128$ Coarse Grid", fontsize=14)
    w_dns = dns_hi['snaps'][6.0][2]
    vmax = float(np.percentile(np.abs(w_dns), 99.5))
    panels4 = [
        ("DNS 768x384 (Reference)",      w_dns),
        ("Central (RK3, No Stab)",       res_khe["Central (No Stab)"]['snaps'][6.0][2]),
        ("Smagorinsky LES (RK3)",        res_khc["Smagorinsky LES (RK3)"]['snaps'][6.0][2]),
        ("Const Hyper 0.25 (RK3)",       res_khc["Const Hyper 0.25 (RK3)"]['snaps'][6.0][2]),
        ("Central + CHAOS-EMA (RK3)",    res_khe["CHAOS-EMA"]['snaps'][6.0][2]),
        ("Central + CHAOS-JVP (RK3)",    res_khe["CHAOS-JVP"]['snaps'][6.0][2]),
    ]
    for ax, (title, w) in zip(axes.flat, panels4):
        ax.set_title(title, fontsize=11)
        pcm = ax.imshow(w.T, origin='lower', extent=[0, KH_LX, 0, KH_LY], cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='equal')
        ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(pcm, ax=axes, shrink=0.8, label=r"Vorticity $\omega_z$")
    fig.savefig(os.path.join(out_dir, "fig4_kh_vorticity.png"), dpi=220)
    plt.close(fig)
    print("Saved fig4_kh_vorticity.png", flush=True)

    # --- FIGURE 5: 5 FFT-Free CHAOS Estimators in 2D K-H ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), layout='constrained')
    fig.suptitle(r"Five FFT-Free Curvature Estimators in CHAOS (2D K-H, $256\times 128, Re=10000$)", fontsize=14)
    st5 = [
        ("Central (No Stab)", 'c:', 1.5),
        ("CHAOS-EMA",         'm-', 2.1),
        ("CHAOS-TKEO",        'r--', 1.8),
        ("CHAOS-JVP",         'g-', 2.0),
        ("CHAOS-AR2",         'b-.', 1.8),
        ("CHAOS-Frenet",      'darkorange', 1.8),
    ]
    ax = axes[0]
    ax.plot(dns_hi['t_hist'], dns_hi['E_hist'], 'k-', lw=2.6, label='DNS 768x384')
    for lbl, st, lw in st5:
        r = res_khe[lbl]
        ax.plot(r['t_hist'], r['E_hist'], st, lw=lw, label=lbl)
    ax.set_title("(a) Kinetic Energy $E(t)$"); ax.set_xlabel("t"); ax.set_ylabel("$E(t)$")
    ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

    ax = axes[1]
    kd, Ed = isotropic_energy_spectrum(dns_hi['snaps'][6.0][0], dns_hi['snaps'][6.0][1])
    ax.loglog(kd, Ed, 'k-', lw=2.6, label='DNS 768x384')
    for lbl, st, lw in st5:
        kc, Ec = isotropic_energy_spectrum(res_khe[lbl]['snaps'][6.0][0], res_khe[lbl]['snaps'][6.0][1])
        ax.loglog(kc, Ec, st, lw=lw, label=lbl)
    ax.set_title("(b) Isotropic Spectrum $E(k)$ at $T=6\\mathrm{s}$"); ax.set_xlabel("Wavenumber $k$"); ax.set_ylabel("$E(k)$")
    ax.set_ylim(1e-11, 1e0); ax.set_xlim(1, 160)
    ax.legend(fontsize=8.5); ax.grid(True, which='both', ls='--', alpha=0.5)

    ax = axes[2]
    cols = ['cyan', 'magenta', 'red', 'green', 'blue', 'darkorange']
    for r, col in zip(res_khe_list, cols):
        l2v = eval_against_dns(r, dns_hi, (6.0,))[6.0][0]
        ax.scatter(r['elapsed'], l2v, s=110, color=col, edgecolors='k', zorder=5)
        ax.annotate(r['label'], (r['elapsed'], l2v), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
    ax.set_title("(c) Accuracy vs. Wall-Clock Time (Lower-Left = Better)")
    ax.set_xlabel("Runtime on $256\\times 128$ (s)"); ax.set_ylabel("Velocity $L^2$ Error at $T=6\\mathrm{s}$")
    ax.grid(True, ls='--', alpha=0.5)
    fig.savefig(os.path.join(out_dir, "fig5_kh_estimators.png"), dpi=220)
    plt.close(fig)
    print("Saved fig5_kh_estimators.png", flush=True)

    # --- FIGURE 6: Wall-Bounded 2D Cylinder (Wall-CHAOS) ---
    res_100 = res_cyl[:5]
    res_3000 = res_cyl[5:]
    fig, axes = plt.subplots(3, 2, figsize=(15, 11.5), layout='constrained')
    fig.suptitle("Wall-Bounded 2D Cylinder Flow: Edge-Masked Wall-CHAOS (Zero Cross-Wall Leakage & Exact Fluid Conservation)", fontsize=13.8)

    for ax, r in zip(axes[0], [res_100[0], res_100[4]]):
        ax.imshow(r['w_end'].T, origin='lower', extent=[0, CYL_LX, 0, CYL_LY], cmap='RdBu_r', vmin=-4.0, vmax=4.0, aspect='equal')
        ax.add_patch(plt.Circle((CX, CY), CYL_R, color='black', zorder=5))
        ax.set_title(f"$Re=100$ {r['label']} ($St={r['st']:.4f}, C_D={r['cd_mean']:.3f}$)")
        ax.set_xlim(0, 10.2); ax.set_xlabel("x/D"); ax.set_ylabel("y/D")

    for ax, r in zip(axes[1], [res_3000[0], res_3000[1]]):
        ax.imshow(r['w_end'].T, origin='lower', extent=[0, CYL_LX, 0, CYL_LY], cmap='RdBu_r', vmin=-8.0, vmax=8.0, aspect='equal')
        ax.add_patch(plt.Circle((CX, CY), CYL_R, color='black', zorder=5))
        ax.set_title(f"$Re=3000$ {r['label']} ($C_D={r['cd_mean']:.3f}$)")
        ax.set_xlim(0, 10.2); ax.set_xlabel("x/D"); ax.set_ylabel("y/D")

    r_ch = res_3000[2]
    ax = axes[2, 0]
    ax.imshow(r_ch['w_end'].T, origin='lower', extent=[0, CYL_LX, 0, CYL_LY], cmap='RdBu_r', vmin=-8.0, vmax=8.0, aspect='equal')
    ax.add_patch(plt.Circle((CX, CY), CYL_R, color='black', zorder=5))
    ax.set_title(f"$Re=3000$ {r_ch['label']} ($C_D={r_ch['cd_mean']:.3f}, \\bar{{\\theta}}={np.mean(r_ch['th_hist']):.3f}$)")
    ax.set_xlim(0, 10.2); ax.set_xlabel("x/D"); ax.set_ylabel("y/D")

    ax = axes[2, 1]
    styles_100 = [('k-', 2.4), ('c:', 1.6), ('g-.', 1.7), ('b--', 1.5), ('m-', 2.1)]
    for r, (st, lw) in zip(res_100, styles_100):
        ax.plot(r['t_hist'], r['cl_hist'], st, lw=lw, label=f"{r['label']} ($St={r['st']:.4f}$)")
    ax.set_title(r"$Re=100$ Lift Coefficient $C_L(t)$ (Zero Phase/Frequency Distortion)")
    ax.set_xlim(25, 55); ax.set_xlabel(r"Time $t U_\infty / D$"); ax.set_ylabel("$C_L(t)$")
    ax.legend(fontsize=8); ax.grid(True, ls='--', alpha=0.5)
    fig.savefig(os.path.join(out_dir, "fig6_cylinder_wall.png"), dpi=220)
    plt.close(fig)
    print("Saved fig6_cylinder_wall.png", flush=True)

    # --- FIGURE 7: Spatial Mechanism X-Ray (CHAOS labels) ---
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.2), layout='constrained')
    fig.suptitle(r"Mechanism X-Ray: Localized CHAOS Activation $\theta(\mathbf{x}, t)$ and Surgical Energy Dissipation Density", fontsize=14)

    w_kh = kh_x['w']; vm = float(np.percentile(np.abs(w_kh), 99.5))
    im0 = axes[0, 0].imshow(w_kh.T, origin='lower', extent=[0, KH_LX, 0, KH_LY], cmap='RdBu_r', vmin=-vm, vmax=vm, aspect='equal')
    axes[0, 0].set_title(r"(a) K-H $Re=10000$: Vorticity $\omega_z$"); axes[0, 0].set_xlabel("x"); axes[0, 0].set_ylabel("y")
    fig.colorbar(im0, ax=axes[0, 0], shrink=0.8)

    th_kh = 0.5 * (kh_x['th_x'] + kh_x['th_y'])
    im1 = axes[0, 1].imshow(th_kh.T, origin='lower', extent=[0, KH_LX, 0, KH_LY], cmap='inferno', vmin=0, vmax=0.7, aspect='equal')
    axes[0, 1].set_title(r"(b) K-H: CHAOS Activation $\theta_{\mathrm{eff}}(\mathbf{x}, t)$"); axes[0, 1].set_xlabel("x"); axes[0, 1].set_ylabel("y")
    fig.colorbar(im1, ax=axes[0, 1], shrink=0.8)

    sk_kh = np.log10(np.maximum(kh_x['sink'], 1e-10))
    im2 = axes[0, 2].imshow(sk_kh.T, origin='lower', extent=[0, KH_LX, 0, KH_LY], cmap='magma', vmin=-8, vmax=-2, aspect='equal')
    axes[0, 2].set_title(r"(c) K-H: $\log_{10}$ CHAOS Dissipation Density $\mathcal{D}_{\mathrm{CHAOS}}$"); axes[0, 2].set_xlabel("x"); axes[0, 2].set_ylabel("y")
    fig.colorbar(im2, ax=axes[0, 2], shrink=0.8)

    im3 = axes[1, 0].imshow(cyl_x['w'].T, origin='lower', extent=[0, CYL_LX, 0, CYL_LY], cmap='RdBu_r', vmin=-8, vmax=8, aspect='equal')
    axes[1, 0].add_patch(plt.Circle((CX, CY), CYL_R, color='black', zorder=5))
    axes[1, 0].set_xlim(0, 10.2); axes[1, 0].set_title(r"(d) Cylinder $Re=3000$: Vorticity $\omega_z$"); axes[1, 0].set_xlabel("x/D"); axes[1, 0].set_ylabel("y/D")
    fig.colorbar(im3, ax=axes[1, 0], shrink=0.8)

    th_cyl = 0.5 * (cyl_x['th_x'] + cyl_x['th_y'])
    im4 = axes[1, 1].imshow(th_cyl.T, origin='lower', extent=[0, CYL_LX, 0, CYL_LY], cmap='inferno', vmin=0, vmax=0.7, aspect='equal')
    axes[1, 1].add_patch(plt.Circle((CX, CY), CYL_R, color='white', ec='black', lw=1.0, zorder=5))
    axes[1, 1].set_xlim(0, 10.2); axes[1, 1].set_title(r"(e) Cylinder: Wall-CHAOS $\theta_{\mathrm{eff}}$ (0 in solid)"); axes[1, 1].set_xlabel("x/D"); axes[1, 1].set_ylabel("y/D")
    fig.colorbar(im4, ax=axes[1, 1], shrink=0.8)

    sk_cyl = np.log10(np.maximum(cyl_x['sink'], 1e-10))
    im5 = axes[1, 2].imshow(sk_cyl.T, origin='lower', extent=[0, CYL_LX, 0, CYL_LY], cmap='magma', vmin=-8, vmax=-1, aspect='equal')
    axes[1, 2].add_patch(plt.Circle((CX, CY), CYL_R, color='white', ec='black', lw=1.0, zorder=5))
    axes[1, 2].set_xlim(0, 10.2); axes[1, 2].set_title(r"(f) Cylinder: $\log_{10}$ CHAOS Dissipation Density"); axes[1, 2].set_xlabel("x/D"); axes[1, 2].set_ylabel("y/D")
    fig.colorbar(im5, ax=axes[1, 2], shrink=0.8)
    fig.savefig(os.path.join(out_dir, "fig7_theta_xray.png"), dpi=220)
    plt.close(fig)
    print("Saved fig7_theta_xray.png", flush=True)
