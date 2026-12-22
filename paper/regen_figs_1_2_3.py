import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "Burgers"))

from benchmark_spd_mer import solve_burgers_spectral, sample_ref_on_grid, run_solver, compute_spectrum
from test_moving_inviscid import solve_ref_godunov
from benchmark_5_estimators import run_burgers_est

# ==============================================================================
# FIGURE 1: Spectral Dissipation Symbol + Exact 2D TGV 4th-Order Convergence
# ==============================================================================
L = 2.0 * np.pi
Ns = [16, 32, 64, 128]
hs = [L / N for N in Ns]
all_errs = {
    '4th Central (No Stab)':   [1.67e-5, 1.05e-6, 6.60e-8, 4.13e-9],
    '4th + Smagorinsky LES':   [5.27e-3, 1.38e-3, 3.48e-4, 8.73e-5],
    '4th + Vreman LES':        [5.93e-3, 1.55e-3, 3.92e-4, 9.83e-5],
    '4th + CHAOS-8 (EMA)':     [1.48e-5, 1.04e-6, 6.59e-8, 4.12e-9],
    '4th + CHAOS-8 (JVP)':     [4.66e-5, 1.25e-6, 6.62e-8, 4.13e-9],
}
m1 = [
    ('4th Central (No Stab)', 'k-',         'o', 2.4),
    ('4th + Smagorinsky LES', 'g-.',        's', 1.8),
    ('4th + Vreman LES',      'b--',        '^', 1.8),
    ('4th + CHAOS-8 (EMA)',   'm-',         'D', 2.2),
    ('4th + CHAOS-8 (JVP)',   'darkorange', 'v', 2.0),
]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), layout='constrained')
fig.suptitle('Spectral Selectivity and Exact 4th-Order Convergence of the CHAOS Plug-In', fontsize=13.5)

ax = axes[0]
kh = np.linspace(0, np.pi, 400)
ax.axvspan(0.0, 0.5, color='#e8f5e9', alpha=0.55, label=r'Resolved Inertial Scales ($kh \leq \pi/2$)')
ax.axvspan(0.5, 1.0, color='#ffebee', alpha=0.50, label=r'Grid-Cutoff / Aliasing Zone ($kh > \pi/2$)')
ax.plot(kh/np.pi, np.sin(0.5*kh)**2, 'g-.', lw=2.2, label=r'2nd-Order Eddy Visc. ($\sin^2(kh/2) \propto k^2$)')
ax.plot(kh/np.pi, np.sin(0.5*kh)**4, 'b--', lw=2.2, label=r'4th-Order CHAOS ($H_2^2 = \sin^4(kh/2) \propto k^4$)')
ax.plot(kh/np.pi, np.sin(0.5*kh)**8, 'm-',  lw=2.6, label=r'8th-Order CHAOS-8 ($H_4^2 = \sin^8(kh/2) \propto k^8$)')
ax.set_title('(a) Normalized Spectral Dissipation Symbol vs. Wavenumber')
ax.set_xlabel(r'Normalized Wavenumber $kh / \pi$')
ax.set_ylabel('Normalized Modal Damping Factor')
ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.05)
ax.legend(fontsize=8.5, loc='upper left'); ax.grid(True, ls='--', alpha=0.5)

ax = axes[1]
for l, st, mk, lw in m1:
    ax.loglog(hs, all_errs[l], st, marker=mk, ms=7, lw=lw, label=l)
h_ref = np.array([hs[0], hs[-1]])
ax.loglog(h_ref, 3e-2*(h_ref/hs[0])**2, 'k:',  lw=1.3, alpha=0.7, label=r'$\mathcal{O}(h^2)$ reference')
ax.loglog(h_ref, 3e-3*(h_ref/hs[0])**4, 'k--', lw=1.3, alpha=0.7, label=r'$\mathcal{O}(h^4)$ reference')
ax.set_title(r'(b) Exact 2D Taylor-Green Vortex Convergence ($\nu=0.05, T=1.0$)')
ax.set_xlabel(r'Grid Spacing $h = 2\pi / N$')
ax.set_ylabel(r'Velocity $L^2$ Error vs. Exact Analytical Solution')
ax.legend(fontsize=8.5, loc='lower right'); ax.grid(True, which='both', ls='--', alpha=0.5)
fig.savefig(os.path.join(FIG_DIR, 'fig1_spectral_convergence.png'), dpi=220)
plt.close(fig)
print("Saved fig1_spectral_convergence.png")

# ==============================================================================
# FIGURE 2: 1D Viscous Burgers Benchmarks (Clean, No "Orig CHAOS")
# ==============================================================================
snaps_1a = (1.5, 5.0, 20.0)
x_ref_1a, ref_snaps_1a, t_ref_1a, umax_ref_1a = solve_burgers_spectral(nu=0.01, T=20.0, N_ref=1024, snapshot_times=snaps_1a)
x_ref_1b, ref_snaps_1b, _, _ = solve_burgers_spectral(nu=0.002, T=5.0, N_ref=2048, snapshot_times=(1.5, 5.0))
x_101 = np.linspace(0, 2 * np.pi, 101, endpoint=False)

r_upw = run_solver('upwind_rk3', Nx=101, nu=0.01, T=20.0, cfl=0.1, snapshot_times=snaps_1a)
r_av  = run_solver('art_visc_rk3', Nx=101, nu=0.01, T=20.0, cfl=0.1, snapshot_times=snaps_1a, nu_art=0.05)
r_cen = run_solver('central_rk3', Nx=101, nu=0.01, T=20.0, cfl=0.1, snapshot_times=snaps_1a)
r_ch  = run_solver('spd_mer_rk3', Nx=101, nu=0.01, T=20.0, cfl=0.1, snapshot_times=snaps_1a, c_omega=1.0, c_gamma=1.0)
r_ch_jvp = run_burgers_est('jvp_op', np.sin, 101, 0.01, 20.0, cfl=0.1, U_scale=1.0, c_omega=2.0, c_gamma=2.0, snap_t=snaps_1a)

r_cen_b = run_solver('central_rk3', Nx=101, nu=0.002, T=5.0, cfl=0.1, snapshot_times=(1.5, 5.0))
r_upw_b = run_solver('upwind_rk3', Nx=101, nu=0.002, T=5.0, cfl=0.1, snapshot_times=(1.5, 5.0))
r_av_b  = run_solver('art_visc_rk3', Nx=101, nu=0.002, T=5.0, cfl=0.1, snapshot_times=(1.5, 5.0), nu_art=0.05)
r_ema_b = run_burgers_est('ema_rayleigh', np.sin, 101, 0.002, 5.0, cfl=0.15, U_scale=1.0, c_omega=3.0, c_gamma=3.0, snap_t=(1.5, 5.0))
r_jvp_b = run_burgers_est('jvp_op', np.sin, 101, 0.002, 5.0, cfl=0.15, U_scale=1.0, c_omega=3.0, c_gamma=3.0, snap_t=(1.5, 5.0))

fig, axes = plt.subplots(2, 2, figsize=(14, 9.8), layout='constrained')
fig.suptitle("1D Viscous Burgers Verification ($N_x=101$ Coarse Grid vs. Exact Pseudo-Spectral Reference)", fontsize=14)

ax = axes[0, 0]
ax.plot(x_ref_1a, ref_snaps_1a[5.0], 'k-', lw=2.6, label='Exact Spectral Ref')
ax.plot(x_101, r_upw['snaps'][5.0], 'b--', lw=1.8, label='Upwind (1st-order)')
ax.plot(x_101, r_av['snaps'][5.0], 'g-.', lw=1.8, label='Artificial Viscosity ($\\nu_{\\mathrm{art}}=0.05$)')
ax.plot(x_101, r_ch['snaps'][5.0], 'm-', lw=2.2, label='Central + CHAOS-EMA')
ax.plot(x_101, r_ch_jvp['snaps'][5.0], color='darkorange', ls=':', lw=2.2, label='Central + CHAOS-JVP')
ax.set_title(r"(a) Solution Profile at $T=5.0\mathrm{s}$ ($\nu=0.01$)")
ax.set_xlabel("x"); ax.set_ylabel("u(x, t)")
ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

ax = axes[0, 1]
ax.plot(t_ref_1a, umax_ref_1a, 'k-', lw=2.6, label='Exact Spectral Ref')
ax.plot(r_upw['t_hist'], r_upw['umax_hist'], 'b--', lw=1.8, label='Upwind (1st-order)')
ax.plot(r_av['t_hist'], r_av['umax_hist'], 'g-.', lw=1.8, label='Artificial Viscosity (Over-damped)')
ax.plot(r_ch['t_hist'], r_ch['umax_hist'], 'm-', lw=2.2, label='Central + CHAOS-EMA (Zero Time-Dilation)')
ax.set_title(r"(b) Long-Time Amplitude Decay $\max |u(x,t)|$ over $t \in [0, 20\mathrm{s}]$")
ax.set_xlabel("Time t (s)"); ax.set_ylabel(r"$\max |u(x, t)|$")
ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

ax = axes[1, 0]
ax.plot(x_ref_1b, ref_snaps_1b[1.5], 'k-', lw=2.6, label='Exact Spectral Ref')
ax.plot(x_101, r_cen_b['snaps'][1.5], 'c:', lw=1.6, label='Central (No Stab, Gibbs)')
ax.plot(x_101, r_upw_b['snaps'][1.5], 'b--', lw=1.7, label='Upwind (Diffusive)')
ax.plot(x_101, r_ema_b['snaps'][1.5], 'm-', lw=2.1, label='Central + CHAOS-EMA')
ax.plot(x_101, r_jvp_b['snaps'][1.5], 'g-.', lw=1.9, label='Central + CHAOS-JVP')
ax.set_title(r"(c) Sharp Under-Resolved Shock at $T=1.5\mathrm{s}$ ($\nu=0.002, \mathrm{Re}_{\mathrm{cell}} \approx 31$)")
ax.set_xlabel("x"); ax.set_ylabel("u(x, t)"); ax.set_xlim(1.8, 4.5); ax.set_ylim(-1.3, 1.3)
ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

ax = axes[1, 1]
kr, Er = compute_spectrum(ref_snaps_1a[5.0])
ax.loglog(kr[:55], Er[:55], 'k-', lw=2.6, label='Exact Spectral Ref')
for lbl, u_s, st, lw in [
    ('Central (No Stab)', r_cen['snaps'][5.0], 'c:', 1.7),
    ('Upwind (1st-order)', r_upw['snaps'][5.0], 'b--', 1.7),
    ('Artificial Viscosity', r_av['snaps'][5.0], 'g-.', 1.7),
    ('Central + CHAOS-EMA', r_ch['snaps'][5.0], 'm-', 2.2),
    ('Central + CHAOS-JVP', r_ch_jvp['snaps'][5.0], 'darkorange', 2.0),
]:
    kc, Ec = compute_spectrum(u_s)
    ax.loglog(kc, Ec, st, lw=lw, label=lbl)
ax.set_title(r"(d) Kinetic Energy Spectrum $E(k)$ at $T=5.0\mathrm{s}$ ($\nu=0.01$)")
ax.set_xlabel("Wavenumber k"); ax.set_ylabel("E(k)"); ax.set_ylim(1e-12, 1e1)
ax.legend(fontsize=8.5); ax.grid(True, which='both', ls='--', alpha=0.5)
fig.savefig(os.path.join(FIG_DIR, 'fig2_burgers_diagnostic.png'), dpi=220)
plt.close(fig)
print("Saved fig2_burgers_diagnostic.png")

# ==============================================================================
# FIGURE 3: 5 FFT-Free CHAOS Curvature Estimators on 1D Moving & Stationary Shocks
# ==============================================================================
x_ref_m, ref_m = solve_ref_godunov(nu=1e-4, T=3.0, N_ref=4096, snapshot_times=(3.0,))
est_list = [
    ("Central (No Stab)", "none",         'c:',         1.4),
    ("CHAOS-EMA",         "ema_rayleigh", 'm-',         2.1),
    ("CHAOS-TKEO",        "tkeo_desa",    'r--',        1.8),
    ("CHAOS-JVP",         "jvp_op",       'g-',         2.0),
    ("CHAOS-AR2",         "rls_ar2",      'b-.',        1.7),
    ("CHAOS-Frenet",      "frenet_curv",  'darkorange', 1.7),
]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), layout='constrained')
fig.suptitle("Comparison of Five FFT-Free Local Curvature Estimators in the CHAOS Plug-In (1D Burgers, $N_x=101$)", fontsize=13.5)

axes[0].plot(x_ref_m, ref_m[3.0], 'k-', lw=2.5, label='Exact Ref ($N=4096$)')
axes[1].plot(x_ref_1b, ref_snaps_1b[1.5], 'k-', lw=2.5, label='Exact Spectral Ref')
for lbl, k, st, lw in est_list:
    rm = run_burgers_est(k, lambda x: 0.5 + np.sin(x), 101, 1e-4, 3.0, cfl=0.2, U_scale=1.5, c_omega=3.0, c_gamma=3.0, snap_t=(3.0,))
    rs = run_burgers_est(k, np.sin, 101, 0.002, 1.5, cfl=0.15, U_scale=1.0, c_omega=3.0, c_gamma=3.0, snap_t=(1.5,))
    axes[0].plot(x_101, rm['snaps'][3.0], st, lw=lw, label=lbl)
    axes[1].plot(x_101, rs['snaps'][1.5], st, lw=lw, label=lbl)

axes[0].set_title(r"(a) Moving Near-Inviscid Shock ($\nu=10^{-4}, \mathrm{Re}_{\mathrm{cell}} \approx 600, T=3.0\mathrm{s}$)")
axes[0].set_xlabel("x"); axes[0].set_ylabel("u(x, t)"); axes[0].set_ylim(-0.8, 1.8)
axes[0].legend(fontsize=8.5); axes[0].grid(True, ls='--', alpha=0.5)

axes[1].set_title(r"(b) Stationary Under-Resolved Shock ($\nu=0.002, T=1.5\mathrm{s}$)")
axes[1].set_xlabel("x"); axes[1].set_ylabel("u(x, t)"); axes[1].set_xlim(2.0, 4.3); axes[1].set_ylim(-1.25, 1.25)
axes[1].legend(fontsize=8.5); axes[1].grid(True, ls='--', alpha=0.5)
fig.savefig(os.path.join(FIG_DIR, 'fig3_burgers_estimators.png'), dpi=220)
plt.close(fig)
print("Saved fig3_burgers_estimators.png")
