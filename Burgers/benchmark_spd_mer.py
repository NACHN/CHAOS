import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# ==============================================================================
# 1. High-Resolution Pseudo-Spectral RK4 Ground Truth (Exact Reference)
# ==============================================================================
def solve_burgers_spectral(nu, T, N_ref=1024, dt_ref=None, snapshot_times=()):
    L = 2.0 * np.pi
    x = np.linspace(0, L, N_ref, endpoint=False)
    dx = L / N_ref
    k = 2.0 * np.pi * np.fft.rfftfreq(N_ref, d=dx)
    # 2/3 dealiasing mask
    dealias = np.ones_like(k)
    dealias[len(k) * 2 // 3 :] = 0.0

    if dt_ref is None:
        # Integrating factor / exact viscous decay or small RK4 dt
        dt_adv = 0.2 * dx / 1.0
        dt_ref = min(dt_adv, 0.002)

    # Use ETD-RK4 / integrating factor for viscosity so stiffness never limits dt
    # du_hat/dt + nu*k^2 u_hat = N(u_hat)
    # Let v_hat = exp(nu*k^2*t) u_hat -> classic RK4 on integrating factor
    def nonlin_hat(u_hat):
        u = np.fft.irfft(u_hat, n=N_ref)
        f_hat = np.fft.rfft(0.5 * u * u) * dealias
        return -1j * k * f_hat

    u = np.sin(x)
    u_hat = np.fft.rfft(u)

    snap_targets = sorted(set(snapshot_times))
    snaps = {}
    t_hist = [0.0]
    umax_hist = [np.max(np.abs(u))]

    t = 0.0
    n_steps = int(np.ceil(T / dt_ref))
    dt = T / n_steps
    E = np.exp(-nu * k**2 * dt)
    E2 = np.exp(-nu * k**2 * (0.5 * dt))

    snap_idx = 0
    for step in range(1, n_steps + 1):
        # RK4 with integrating factor
        k1 = nonlin_hat(u_hat)
        k2 = nonlin_hat(E2 * (u_hat + 0.5 * dt * k1))
        k3 = nonlin_hat(E2 * u_hat + 0.5 * dt * k2)
        k4 = nonlin_hat(E * u_hat + dt * E2 * k3)
        u_hat = E * u_hat + (dt / 6.0) * (E * k1 + 2.0 * E2 * (k2 + k3) + k4)

        t = step * dt
        if step % max(1, n_steps // 200) == 0 or step == n_steps:
            u_cur = np.fft.irfft(u_hat, n=N_ref)
            t_hist.append(t)
            umax_hist.append(np.max(np.abs(u_cur)))

        while snap_idx < len(snap_targets) and t >= snap_targets[snap_idx] - 0.5 * dt:
            snaps[snap_targets[snap_idx]] = np.fft.irfft(u_hat, n=N_ref).copy()
            snap_idx += 1

    return x, snaps, np.array(t_hist), np.array(umax_hist)


def sample_ref_on_grid(x_ref, u_ref, x_coarse):
    # Spectral interpolation of periodic reference onto x_coarse
    N_ref = len(x_ref)
    u_hat = np.fft.rfft(u_ref) / N_ref
    k = np.arange(len(u_hat))
    # Direct evaluation at x_coarse
    phases = np.exp(1j * np.outer(x_coarse, k))
    res = u_hat[0].real + 2.0 * np.real(phases[:, 1:-1] @ u_hat[1:-1])
    if N_ref % 2 == 0:
        res += np.real(phases[:, -1] * u_hat[-1])
    return res


# ==============================================================================
# 2. Spatial Operators & Coarse-Grid Solvers
# ==============================================================================
def rhs_central_noncons(u, dx, nu):
    u_bc = np.pad(u, 1, 'wrap')
    conv = u * (u_bc[2:] - u_bc[:-2]) / (2.0 * dx)
    visc = nu * (u_bc[2:] - 2.0 * u_bc[1:-1] + u_bc[:-2]) / (dx * dx)
    return visc - conv


def rhs_central_skew(u, dx, nu):
    """Skew-symmetric (split) conservative central flux:
    (1/3)*(u*u_x + (u^2)_x) = (1/3)*u*u_x + (2/3)*(0.5*u^2)_x
    Wait: for exact discrete momentum conservation sum(RHS)=0, use pure
    conservative flux (0.5*u^2)_x = (u_{j+1}^2 - u_{j-1}^2)/(4*dx).
    Let's provide pure conservative central flux for exact momentum conservation!
    """
    u_bc = np.pad(u, 1, 'wrap')
    conv = (0.5 * u_bc[2:]**2 - 0.5 * u_bc[:-2]**2) / (2.0 * dx)
    visc = nu * (u_bc[2:] - 2.0 * u_bc[1:-1] + u_bc[:-2]) / (dx * dx)
    return visc - conv


def rhs_upwind_cons(u, dx, nu):
    """Conservative Engquist-Osher / Godunov-like 1st-order upwind flux for Burgers."""
    u_p = np.roll(u, -1)
    # Flux at i+1/2: f_upwind(u_L, u_R)
    f_pos = 0.5 * np.maximum(u, 0.0)**2
    f_neg = 0.5 * np.minimum(u_p, 0.0)**2
    f_half = f_pos + f_neg
    conv = (f_half - np.roll(f_half, 1)) / dx
    visc = nu * (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) / (dx * dx)
    return visc - conv


def highpass_H(u):
    """Exact symmetric 3-point high-pass operator H = I - G:
    (H u)_j = -0.25 * (u_{j+1} - 2 u_j + u_{j-1})
    Properties: H^T = H, 1^T H = 0, eig(H) = sin^2(kh/2) in [0, 1].
    """
    return -0.25 * (np.roll(u, -1) - 2.0 * u + np.roll(u, 1))


def ssp_rk3_step(u, dt, rhs_fn):
    u1 = u + dt * rhs_fn(u)
    u2 = 0.75 * u + 0.25 * (u1 + dt * rhs_fn(u1))
    u3 = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs_fn(u2))
    return u3


def run_solver(method, Nx=101, nu=0.01, T=20.0, cfl=0.1, snapshot_times=(),
               c_omega=1.0, c_gamma=1.0, const_theta=0.2, nu_art=0.05,
               window_phys=None):
    L = 2.0 * np.pi
    x = np.linspace(0, L, Nx, endpoint=False)
    dx = L / Nx

    # Match BgsV7 dt rule for fair comparison
    dt_raw = min(cfl * dx / 1.0, cfl * dx * dx / max(nu, 1e-12))
    if method == 'art_visc_rk3':
        dt_raw = min(cfl * dx / 1.0, cfl * dx * dx / max(nu + nu_art, 1e-12))
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    u = np.sin(x)
    mass0 = np.mean(u)

    # Original CHAOS state (exact BgsV7.py settings)
    orig_alpha = 2.5
    orig_sigma = 0.43
    orig_window = 20
    orig_warmup = int(0.1 / dt)
    orig_thresh = 1e-7

    # SPD-MER state: physical window duration independent of dt
    if window_phys is None:
        window_phys = 2.0 * dx / 1.0  # ~2 grid-crossing times
    W_spd = max(6, int(round(window_phys / dt)))
    # Cap W_spd for memory/speed while keeping even number for half-window split
    W_spd = min(W_spd, 200)
    if W_spd % 2 == 1:
        W_spd += 1

    xi_hist_orig = np.zeros((orig_window, Nx))
    xi_hist_spd = np.zeros((W_spd, Nx))
    spd_count = 0

    snap_targets = sorted(set(snapshot_times))
    snaps = {}
    t_hist = [0.0]
    umax_hist = [np.max(np.abs(u))]
    mass_err_hist = [0.0]
    theta_mean_hist = [0.0]

    diverged = False
    div_time = None
    snap_idx = 0

    for n in range(1, n_steps + 1):
        t = n * dt
        theta_mean = 0.0

        if method == 'central_fe':
            u = u + dt * rhs_central_noncons(u, dx, nu)

        elif method == 'central_rk3':
            u = ssp_rk3_step(u, dt, lambda v: rhs_central_skew(v, dx, nu))

        elif method == 'upwind_rk3':
            u = ssp_rk3_step(u, dt, lambda v: rhs_upwind_cons(v, dx, nu))

        elif method == 'art_visc_rk3':
            u = ssp_rk3_step(u, dt, lambda v: rhs_central_skew(v, dx, nu + nu_art))

        elif method == 'const_hyper_rk3':
            u_star = ssp_rk3_step(u, dt, lambda v: rhs_central_skew(v, dx, nu))
            xi = highpass_H(u_star)
            u = u_star - highpass_H(const_theta * xi)
            theta_mean = const_theta

        elif method == 'orig_chaos_fe':
            u_n = u
            rhs_phys = rhs_central_noncons(u_n, dx, nu)
            if n > orig_warmup:
                u_low = gaussian_filter(u_n, sigma=orig_sigma, mode='wrap')
                xi = u_n - u_low
                xi_hist_orig = np.roll(xi_hist_orig, -1, axis=0)
                xi_hist_orig[-1, :] = xi

                K_obs = np.zeros(Nx)
                if np.mean(xi**2) > orig_thresh and n >= orig_warmup + orig_window:
                    accel = (xi_hist_orig[2:] - 2.0 * xi_hist_orig[1:-1] + xi_hist_orig[:-2]) / (dt * dt)
                    disp = xi_hist_orig[1:-1]
                    num = -np.sum(disp * accel, axis=0)
                    den = np.sum(disp**2, axis=0) + 1e-12
                    mask = den > 1e-10
                    K_obs[mask] = num[mask] / den[mask]
                    K_obs[K_obs < 0] = 0.0

                u = (u_n + dt * (rhs_phys + orig_alpha * K_obs * u_low)) / (1.0 + dt * orig_alpha * K_obs)
                beta = dt * orig_alpha * K_obs
                theta_mean = float(np.mean(beta / (1.0 + beta)))
            else:
                u = u_n + dt * rhs_phys

        elif method == 'spd_mer_rk3':
            # Step 1: Conservative high-order physical push (zero time-dilation)
            u_star = ssp_rk3_step(u, dt, lambda v: rhs_central_skew(v, dx, nu))

            # Step 2: Extract exact symmetric high-pass deviation xi = H u*
            xi = highpass_H(u_star)
            xi_hist_spd = np.roll(xi_hist_spd, -1, axis=0)
            xi_hist_spd[-1, :] = xi
            spd_count += 1

            theta = np.zeros(Nx)
            if spd_count >= W_spd:
                # 2-parameter MER diagnosis:
                # (a) Positive curvature / oscillatory frequency omega_obs [1/s]
                accel = (xi_hist_spd[2:] - 2.0 * xi_hist_spd[1:-1] + xi_hist_spd[:-2]) / (dt * dt)
                disp = xi_hist_spd[1:-1]
                den = np.sum(disp * disp, axis=0)
                # Activate only where local high-pass energy is above floating-point noise
                active = den > 1e-16
                K_obs = np.zeros(Nx)
                K_obs[active] = -np.sum(disp[:, active] * accel[:, active], axis=0) / den[active]
                omega_obs = np.sqrt(np.maximum(0.0, K_obs))

                # (b) Envelope growth/decay rate gamma_obs [1/s] (robust even at Nyquist)
                half = W_spd // 2
                E1 = np.mean(xi_hist_spd[:half]**2, axis=0)
                E2 = np.mean(xi_hist_spd[half:]**2, axis=0)
                gamma_obs = np.zeros(Nx)
                mask_g = (E1 + E2) > 1e-16
                gamma_obs[mask_g] = np.log((E2[mask_g] + 1e-20) / (E1[mask_g] + 1e-20)) / (W_spd * dt)
                gamma_pos = np.maximum(0.0, gamma_obs)

                # Dimensionally consistent damping rate [1/s] -> dimensionless theta in [0, 1)
                Gamma_eff = c_omega * omega_obs + c_gamma * gamma_pos
                beta = dt * Gamma_eff
                theta = beta / (1.0 + beta)

            # Step 3: Exact conservative, L2-contractive SPD operator u^{n+1} = u* - H(theta * H u*)
            u = u_star - highpass_H(theta * xi)
            theta_mean = float(np.mean(theta))

        else:
            raise ValueError(f"Unknown method: {method}")

        if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 5.0:
            diverged = True
            div_time = t
            break

        if n % max(1, n_steps // 200) == 0 or n == n_steps:
            t_hist.append(t)
            umax_hist.append(np.max(np.abs(u)))
            mass_err_hist.append(abs(np.mean(u) - mass0))
            theta_mean_hist.append(theta_mean)

        while snap_idx < len(snap_targets) and t >= snap_targets[snap_idx] - 0.5 * dt:
            snaps[snap_targets[snap_idx]] = u.copy()
            snap_idx += 1

    return {
        'x': x, 'dx': dx, 'dt': dt, 'W_spd': W_spd,
        'snaps': snaps,
        't_hist': np.array(t_hist),
        'umax_hist': np.array(umax_hist),
        'mass_err_hist': np.array(mass_err_hist),
        'theta_mean_hist': np.array(theta_mean_hist),
        'diverged': diverged, 'div_time': div_time,
    }


def compute_spectrum(u):
    N = len(u)
    yf = np.fft.rfft(u)
    E = (1.0 / (N * N)) * np.abs(yf)**2
    k = np.arange(len(yf))
    return k[1:], E[1:]


def l2_linf(u_num, u_ref):
    diff = u_num - u_ref
    l2 = np.sqrt(np.mean(diff**2))
    linf = np.max(np.abs(diff))
    return l2, linf


# ==============================================================================
# 3. Run All Four Scientific Benchmarks
# ==============================================================================
if __name__ == "__main__":
    print("=" * 78)
    print("TEST 1A: Canonical Viscous Burgers (nu=0.01, Nx=101, T=20s)")
    print("=" * 78)
    snaps_1a = (1.5, 5.0, 20.0)
    x_ref_1a, ref_snaps_1a, t_ref_1a, umax_ref_1a = solve_burgers_spectral(
        nu=0.01, T=20.0, N_ref=1024, snapshot_times=snaps_1a
    )

    methods_1a = [
        ('Central (FE)', 'central_fe'),
        ('Central (RK3)', 'central_rk3'),
        ('Orig CHAOS (FE)', 'orig_chaos_fe'),
        ('Upwind (RK3)', 'upwind_rk3'),
        ('Art.Visc 0.05', 'art_visc_rk3'),
        ('Const Hyper 0.3', 'const_hyper_rk3'),
        ('SPD-MER (RK3)', 'spd_mer_rk3'),
    ]
    res_1a = {}
    x_101 = np.linspace(0, 2 * np.pi, 101, endpoint=False)
    ref_101_1a = {ts: sample_ref_on_grid(x_ref_1a, ref_snaps_1a[ts], x_101) for ts in snaps_1a}

    header = f"{'Method':<18} | {'Status':<10} | {'L2(1.5s)':>9} | {'L2(5.0s)':>9} | {'L2(20s)':>9} | {'u_max(20)':>9} | {'MassErr':>9} | {'avg_th':>7}"
    print(header)
    print("-" * len(header))
    print(f"{'Ground Truth':<18} | {'EXACT':<10} | {'0.00e+00':>9} | {'0.00e+00':>9} | {'0.00e+00':>9} | {np.max(np.abs(ref_101_1a[20.0])):9.4f} | {'0.00e+00':>9} | {'---':>7}")

    for label, m in methods_1a:
        r = run_solver(m, Nx=101, nu=0.01, T=20.0, cfl=0.1, snapshot_times=snaps_1a,
                       c_omega=1.0, c_gamma=1.0, const_theta=0.3, nu_art=0.05)
        res_1a[label] = r
        status = f"DIV@{r['div_time']:.2f}s" if r['diverged'] else "OK"
        vals = []
        for ts in snaps_1a:
            if ts in r['snaps']:
                l2, _ = l2_linf(r['snaps'][ts], ref_101_1a[ts])
                vals.append(f"{l2:9.2e}")
            else:
                vals.append(f"{'---':>9}")
        umax20 = f"{np.max(np.abs(r['snaps'][20.0])):9.4f}" if 20.0 in r['snaps'] else f"{'---':>9}"
        merr = f"{np.max(r['mass_err_hist']):9.2e}"
        th = f"{np.mean(r['theta_mean_hist']):7.4f}"
        print(f"{label:<18} | {status:<10} | {vals[0]} | {vals[1]} | {vals[2]} | {umax20} | {merr} | {th}")

    print("\n" + "=" * 78)
    print("TEST 1B: Severe Under-Resolved Shock (nu=0.002, Nx=101, Re_cell~31, T=5s)")
    print("=" * 78)
    snaps_1b = (1.5, 5.0)
    x_ref_1b, ref_snaps_1b, t_ref_1b, umax_ref_1b = solve_burgers_spectral(
        nu=0.002, T=5.0, N_ref=2048, snapshot_times=snaps_1b
    )
    ref_101_1b = {ts: sample_ref_on_grid(x_ref_1b, ref_snaps_1b[ts], x_101) for ts in snaps_1b}
    res_1b = {}
    header_b = f"{'Method':<18} | {'Status':<10} | {'L2(1.5s)':>9} | {'Linf(1.5)':>9} | {'L2(5.0s)':>9} | {'u_max(5s)':>9} | {'MassErr':>9}"
    print(header_b)
    print("-" * len(header_b))
    print(f"{'Ground Truth':<18} | {'EXACT':<10} | {'0.00e+00':>9} | {'0.00e+00':>9} | {'0.00e+00':>9} | {np.max(np.abs(ref_101_1b[5.0])):9.4f} | {'0.00e+00':>9}")
    for label, m in methods_1a:
        r = run_solver(m, Nx=101, nu=0.002, T=5.0, cfl=0.1, snapshot_times=snaps_1b,
                       c_omega=1.0, c_gamma=1.0, const_theta=0.3, nu_art=0.05)
        res_1b[label] = r
        status = f"DIV@{r['div_time']:.2f}s" if r['diverged'] else "OK"
        if 1.5 in r['snaps']:
            l2_15, linf_15 = l2_linf(r['snaps'][1.5], ref_101_1b[1.5])
            s15, s15i = f"{l2_15:9.2e}", f"{linf_15:9.2e}"
        else:
            s15 = s15i = f"{'---':>9}"
        if 5.0 in r['snaps']:
            l2_5, _ = l2_linf(r['snaps'][5.0], ref_101_1b[5.0])
            s5 = f"{l2_5:9.2e}"
            um5 = f"{np.max(np.abs(r['snaps'][5.0])):9.4f}"
        else:
            s5 = um5 = f"{'---':>9}"
        merr = f"{np.max(r['mass_err_hist']):9.2e}"
        print(f"{label:<18} | {status:<10} | {s15} | {s15i} | {s5} | {um5} | {merr}")

    print("\n" + "=" * 78)
    print("TEST 2: High-Viscosity Adaptivity (nu=0.05, Nx=101, T=5s)")
    print("=" * 78)
    x_ref_2, ref_snaps_2, _, _ = solve_burgers_spectral(nu=0.05, T=5.0, N_ref=512, snapshot_times=(5.0,))
    ref_101_2 = sample_ref_on_grid(x_ref_2, ref_snaps_2[5.0], x_101)
    print(f"{'Method':<18} | {'Status':<10} | {'L2(5.0s)':>9} | {'Linf(5.0)':>9} | {'avg_theta':>9}")
    print("-" * 66)
    for label, m in methods_1a[1:]:
        r = run_solver(m, Nx=101, nu=0.05, T=5.0, cfl=0.1, snapshot_times=(5.0,),
                       c_omega=1.0, c_gamma=1.0, const_theta=0.3, nu_art=0.05)
        status = f"DIV@{r['div_time']:.2f}s" if r['diverged'] else "OK"
        l2, linf = l2_linf(r['snaps'][5.0], ref_101_2) if 5.0 in r['snaps'] else (np.nan, np.nan)
        th = float(np.mean(r['theta_mean_hist']))
        print(f"{label:<18} | {status:<10} | {l2:9.2e} | {linf:9.2e} | {th:9.4f}")

    print("\n" + "=" * 78)
    print("TEST 3: Grid Convergence Order (Smooth Regime: nu=0.05, T=1.0s)")
    print("=" * 78)
    x_ref_3, ref_snaps_3, _, _ = solve_burgers_spectral(nu=0.05, T=1.0, N_ref=512, snapshot_times=(1.0,))
    Ns = [32, 64, 128, 256]
    conv_methods = [
        ('Central (RK3)', 'central_rk3'),
        ('Upwind (RK3)', 'upwind_rk3'),
        ('Orig CHAOS (FE)', 'orig_chaos_fe'),
        ('SPD-MER (RK3)', 'spd_mer_rk3'),
    ]
    for label, m in conv_methods:
        errs = []
        for N in Ns:
            r = run_solver(m, Nx=N, nu=0.05, T=1.0, cfl=0.1, snapshot_times=(1.0,),
                           c_omega=1.0, c_gamma=1.0)
            ref_N = sample_ref_on_grid(x_ref_3, ref_snaps_3[1.0], r['x'])
            l2, _ = l2_linf(r['snaps'][1.0], ref_N)
            errs.append(l2)
        orders = [np.log2(errs[i] / errs[i+1]) for i in range(len(Ns) - 1)]
        err_str = "  ".join(f"{e:8.2e}" for e in errs)
        ord_str = "  ".join(f"{o:5.2f}" for o in orders)
        print(f"{label:<16} | L2: {err_str} | Orders: {ord_str}")

    print("\n" + "=" * 78)
    print("TEST 4: Time-Step (dt) Invariance (Nx=101, nu=0.01, T=5.0s)")
    print("=" * 78)
    cfls = [0.2, 0.1, 0.05, 0.025]
    for label, m in [('Orig CHAOS (FE)', 'orig_chaos_fe'), ('SPD-MER (RK3)', 'spd_mer_rk3')]:
        row = []
        umaxs = []
        for cfl_v in cfls:
            r = run_solver(m, Nx=101, nu=0.01, T=5.0, cfl=cfl_v, snapshot_times=(5.0,),
                           c_omega=1.0, c_gamma=1.0)
            if 5.0 in r['snaps']:
                l2, _ = l2_linf(r['snaps'][5.0], ref_101_1a[5.0])
                row.append(f"{l2:8.2e}")
                umaxs.append(f"{np.max(np.abs(r['snaps'][5.0])):.4f}")
            else:
                row.append("     DIV")
                umaxs.append("   DIV")
        print(f"{label:<16} | CFL {cfls} -> L2: {' '.join(row)} | u_max(5s): {' '.join(umaxs)}")
    print(f"{'Ground Truth':<16} | u_max(5s) = {np.max(np.abs(ref_101_1a[5.0])):.4f}")

    # ==========================================================================
    # 4. Generate Clean Diagnostic Figure
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout='constrained')
    fig.suptitle("MER-to-PDE Diagnostic Benchmark: Original CHAOS vs. Rigorous SPD-MER", fontsize=15)

    # Panel (a): Profiles at T=5.0s (nu=0.01)
    ax = axes[0, 0]
    ax.plot(x_ref_1a, ref_snaps_1a[5.0], 'k-', lw=2.5, label='Exact Spectral Ref (T=5s)')
    if 5.0 in res_1a['Orig CHAOS (FE)']['snaps']:
        ax.plot(x_101, res_1a['Orig CHAOS (FE)']['snaps'][5.0], 'r--', lw=1.8, label='Orig CHAOS (FE) - time dilated')
    ax.plot(x_101, res_1a['Upwind (RK3)']['snaps'][5.0], 'b:', lw=1.8, label='Upwind (RK3)')
    ax.plot(x_101, res_1a['SPD-MER (RK3)']['snaps'][5.0], 'm-', lw=2.0, label='SPD-MER (RK3)')
    ax.set_title("(a) Burgers Profile at T=5.0s (nu=0.01, Nx=101)")
    ax.set_xlabel("x"); ax.set_ylabel("u(x, t)")
    ax.legend(fontsize=9); ax.grid(True, ls='--', alpha=0.5)

    # Panel (b): Peak Amplitude Decay u_max(t) over [0, 20s] (Time-dilation test)
    ax = axes[0, 1]
    ax.plot(t_ref_1a, umax_ref_1a, 'k-', lw=2.5, label='Exact Spectral Ref')
    for label, style in [('Orig CHAOS (FE)', 'r--'), ('Upwind (RK3)', 'b:'),
                         ('Art.Visc 0.05', 'g-.'), ('SPD-MER (RK3)', 'm-')]:
        r = res_1a[label]
        ax.plot(r['t_hist'], r['umax_hist'], style, lw=1.8, label=label)
    ax.set_title("(b) Amplitude Decay u_max(t) (Detects Time-Dilation)")
    ax.set_xlabel("Time t (s)"); ax.set_ylabel("max |u(x, t)|")
    ax.legend(fontsize=9); ax.grid(True, ls='--', alpha=0.5)

    # Panel (c): Severe Under-Resolved Shock (nu=0.002, T=1.5s)
    ax = axes[1, 0]
    ax.plot(x_ref_1b, ref_snaps_1b[1.5], 'k-', lw=2.5, label='Exact Spectral Ref (T=1.5s)')
    if 1.5 in res_1b['Central (RK3)']['snaps']:
        ax.plot(x_101, res_1b['Central (RK3)']['snaps'][1.5], 'c:', lw=1.5, label='Central (RK3, Gibbs)')
    if 1.5 in res_1b['Orig CHAOS (FE)']['snaps']:
        ax.plot(x_101, res_1b['Orig CHAOS (FE)']['snaps'][1.5], 'r--', lw=1.8, label='Orig CHAOS (FE)')
    if 1.5 in res_1b['Upwind (RK3)']['snaps']:
        ax.plot(x_101, res_1b['Upwind (RK3)']['snaps'][1.5], 'b:', lw=1.8, label='Upwind (RK3)')
    if 1.5 in res_1b['SPD-MER (RK3)']['snaps']:
        ax.plot(x_101, res_1b['SPD-MER (RK3)']['snaps'][1.5], 'm-', lw=2.0, label='SPD-MER (RK3)')
    ax.set_title("(c) Severe Shock at T=1.5s (nu=0.002, Re_cell~31, Nx=101)")
    ax.set_xlabel("x"); ax.set_ylabel("u(x, t)")
    ax.set_ylim(-1.3, 1.3)
    ax.legend(fontsize=9); ax.grid(True, ls='--', alpha=0.5)

    # Panel (d): Kinetic Energy Spectrum at T=5.0s (nu=0.01)
    ax = axes[1, 1]
    kr, Er = compute_spectrum(ref_snaps_1a[5.0])
    ax.loglog(kr[:60], Er[:60], 'k-', lw=2.5, label='Exact Spectral Ref')
    for label, style in [('Orig CHAOS (FE)', 'r--'), ('Upwind (RK3)', 'b:'),
                         ('Central (RK3)', 'c-.'), ('SPD-MER (RK3)', 'm-')]:
        if 5.0 in res_1a[label]['snaps']:
            kc, Ec = compute_spectrum(res_1a[label]['snaps'][5.0])
            ax.loglog(kc, Ec, style, lw=1.8, label=label)
    ax.set_title("(d) Energy Spectrum E(k) at T=5.0s (nu=0.01)")
    ax.set_xlabel("Wavenumber k"); ax.set_ylabel("E(k)")
    ax.set_ylim(1e-12, 1e1)
    ax.legend(fontsize=9); ax.grid(True, which='both', ls='--', alpha=0.5)

    out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_spd_mer.png")
    plt.savefig(out_png, dpi=200)
    print(f"\nSaved diagnostic plot to: {out_png}")
