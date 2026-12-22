import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Import exact reference helpers from existing scripts
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_spd_mer import solve_burgers_spectral, sample_ref_on_grid, highpass_H, ssp_rk3_step
from test_moving_inviscid import solve_ref_godunov


def rhs_burgers_split(u, dx, nu):
    """Exact momentum- and energy-conserving split central flux for 1D Burgers."""
    up = np.roll(u, -1)
    um = np.roll(u, 1)
    f_p = (up**2 + up * u + u**2) / 6.0
    f_m = np.roll(f_p, 1)
    conv = (f_p - f_m) / dx
    visc = nu * (up - 2.0 * u + um) / (dx * dx)
    return visc - conv


def jvp_burgers_split(u, xi, dx, nu):
    """Exact analytical Frechet derivative D(rhs_burgers_split)(u)[xi]."""
    up = np.roll(u, -1)
    xip = np.roll(xi, -1)
    xim = np.roll(xi, 1)
    df_p = (2.0 * up * xip + up * xi + u * xip + 2.0 * u * xi) / 6.0
    df_m = np.roll(df_p, 1)
    dconv = (df_p - df_m) / dx
    dvisc = nu * (xip - 2.0 * xi + xim) / (dx * dx)
    return dvisc - dconv


def box_avg_1d(f):
    """3-point symmetric spatial average G_1 = [0.25, 0.5, 0.25]."""
    return 0.25 * np.roll(f, -1) + 0.5 * f + 0.25 * np.roll(f, 1)


class Estimator1D:
    def __init__(self, kind, Nx, dt, dx, nu, U_scale=1.0, c_omega=2.0, c_gamma=2.0):
        self.kind = kind
        self.Nx = Nx
        self.dt = dt
        self.dx = dx
        self.nu = nu
        self.c_omega = c_omega
        self.c_gamma = c_gamma

        self.tau_W = 2.0 * dx / U_scale
        self.lam = 1.0 - np.exp(-dt / self.tau_W)
        self.lam_f = 1.0 - np.exp(-dt / (0.5 * self.tau_W))
        self.lam_s = 1.0 - np.exp(-dt / (1.5 * self.tau_W))
        self.lam_t = 1.0 - np.exp(-dt / (0.5 * self.tau_W))

        # O(1) history buffers (at most 4 frames!)
        self.xi_m1 = np.zeros(Nx)
        self.xi_m2 = np.zeros(Nx)
        self.xi_m3 = np.zeros(Nx)
        self.step_cnt = 0

        # EMA states
        self.N = np.zeros(Nx)
        self.D = np.zeros(Nx)
        self.Ef = np.zeros(Nx)
        self.Es = np.zeros(Nx)

        # TKEO states
        self.P_del = np.zeros(Nx)
        self.P_xi = np.zeros(Nx)

        # RLS-AR2 Gram states
        self.g11 = np.zeros(Nx)
        self.g22 = np.zeros(Nx)
        self.g12 = np.zeros(Nx)
        self.b1 = np.zeros(Nx)
        self.b2 = np.zeros(Nx)

        # Frenet states
        self.V2 = np.zeros(Nx)
        self.A2 = np.zeros(Nx)
        self.VA = np.zeros(Nx)

    def _update_env_gamma(self, e_now):
        self.Ef = (1.0 - self.lam_f) * self.Ef + self.lam_f * e_now
        self.Es = (1.0 - self.lam_s) * self.Es + self.lam_s * e_now
        gamma = np.zeros(self.Nx)
        m = (self.Ef + self.Es) > 1e-18
        # tau_s - tau_f = tau_W => 2*(tau_s - tau_f) = 2*tau_W
        gamma[m] = np.log((self.Ef[m] + 1e-22) / (self.Es[m] + 1e-22)) / (2.0 * self.tau_W)
        return np.maximum(0.0, gamma)

    def estimate_theta(self, u_star, xi):
        dt = self.dt
        self.step_cnt += 1

        if self.kind == 'jvp_op':
            # Zero time history! Exact instantaneous operator JVP
            w = jvp_burgers_split(u_star, xi, self.dx, self.nu)
            den = box_avg_1d(xi * xi)
            active = den > 1e-18
            gamma_op = np.zeros(self.Nx)
            omega_op = np.zeros(self.Nx)
            gamma_op[active] = box_avg_1d(xi * w)[active] / den[active]
            w_perp = w - gamma_op * xi
            K_op = np.zeros(self.Nx)
            K_op[active] = box_avg_1d(w_perp * w_perp)[active] / den[active]
            omega_op = np.sqrt(np.maximum(0.0, K_op))
            gamma_pos = np.maximum(0.0, gamma_op)
            Gamma = self.c_omega * omega_op + self.c_gamma * gamma_pos
            beta = dt * Gamma
            return beta / (1.0 + beta)

        # Trajectory-based O(1) estimators
        gamma_env = self._update_env_gamma(xi * xi)
        omega_obs = np.zeros(self.Nx)
        gamma_pos = np.zeros(self.Nx)

        if self.kind == 'ema_rayleigh':
            if self.step_cnt >= 3:
                a = (xi - 2.0 * self.xi_m1 + self.xi_m2) / (dt * dt)
                d = self.xi_m1
                self.N = (1.0 - self.lam) * self.N - self.lam * (d * a)
                self.D = (1.0 - self.lam) * self.D + self.lam * (d * d)
                active = self.D > 1e-18
                K = np.zeros(self.Nx)
                K[active] = self.N[active] / self.D[active]
                omega_obs = np.sqrt(np.maximum(0.0, K))
                gamma_pos = gamma_env

        elif self.kind == 'tkeo_desa':
            if self.step_cnt >= 4:
                psi_xi = self.xi_m1**2 - xi * self.xi_m2
                d0 = xi - self.xi_m1
                d1 = self.xi_m1 - self.xi_m2
                d2 = self.xi_m2 - self.xi_m3
                psi_d = d1**2 - d0 * d2
                self.P_del = (1.0 - self.lam_t) * self.P_del + self.lam_t * psi_d
                self.P_xi = (1.0 - self.lam_t) * self.P_xi + self.lam_t * psi_xi
                pos = self.P_xi > 1e-18
                lam_mer = np.zeros(self.Nx)
                lam_mer[pos] = np.clip(self.P_del[pos] / self.P_xi[pos], 0.0, 4.0)
                omega_obs = np.sqrt(lam_mer) / dt
                gamma_pos = gamma_env

        elif self.kind == 'rls_ar2':
            if self.step_cnt >= 3:
                l = self.lam
                x1, x2 = self.xi_m1, self.xi_m2
                self.g11 = (1.0 - l) * self.g11 + l * (x1 * x1)
                self.g22 = (1.0 - l) * self.g22 + l * (x2 * x2)
                self.g12 = (1.0 - l) * self.g12 + l * (x1 * x2)
                self.b1 = (1.0 - l) * self.b1 + l * (xi * x1)
                self.b2 = (1.0 - l) * self.b2 + l * (xi * x2)

                active = (self.g11 + self.g22) > 1e-18
                if np.any(active):
                    ridge = 1e-4 * (self.g11 + self.g22) + 1e-20
                    G11 = self.g11 + ridge
                    G22 = self.g22 + ridge
                    G12 = self.g12
                    det = G11 * G22 - G12 * G12 + 1e-30
                    a1 = (G22 * self.b1 - G12 * self.b2) / det
                    a2 = (-G12 * self.b1 + G11 * self.b2) / det

                    disc = a1 * a1 + 4.0 * a2
                    # Complex conjugate roots (oscillatory MER)
                    c_mask = active & (disc < 0.0) & (a2 < -1e-12)
                    if np.any(c_mask):
                        r = np.sqrt(np.maximum(-a2[c_mask], 1e-12))
                        cos_th = np.clip(a1[c_mask] / (2.0 * r), -1.0, 1.0)
                        omega_obs[c_mask] = np.arccos(cos_th) / dt
                        gamma_pos[c_mask] = np.maximum(0.0, np.log(np.maximum(r, 1e-6)) / dt)
                    # Real roots
                    r_mask = active & (disc >= 0.0)
                    if np.any(r_mask):
                        sq = np.sqrt(disc[r_mask])
                        mu1 = 0.5 * (a1[r_mask] + sq)
                        mu2 = 0.5 * (a1[r_mask] - sq)
                        mu_max = np.where(np.abs(mu1) >= np.abs(mu2), mu1, mu2)
                        gamma_pos[r_mask] = np.maximum(0.0, np.log(np.maximum(np.abs(mu_max), 1e-6)) / dt)
                        # Negative real pole => Nyquist oscillation
                        nyq = mu_max < -0.1
                        w_tmp = np.zeros_like(mu_max)
                        w_tmp[nyq] = np.pi / dt
                        omega_obs[r_mask] = w_tmp

        elif self.kind == 'frenet_curv':
            if self.step_cnt >= 3:
                v_hi = (xi - self.xi_m1) / dt
                v_lo = (self.xi_m1 - self.xi_m2) / dt
                v_cent = 0.5 * (v_hi + v_lo)
                v2_sym = 0.5 * (v_hi * v_hi + v_lo * v_lo)
                a = (xi - 2.0 * self.xi_m1 + self.xi_m2) / (dt * dt)
                l = self.lam
                self.V2 = (1.0 - l) * self.V2 + l * v2_sym
                self.A2 = (1.0 - l) * self.A2 + l * (a * a)
                self.VA = (1.0 - l) * self.VA + l * (v_cent * a)
                active = self.V2 > 1e-18
                g = np.zeros(self.Nx)
                g[active] = self.VA[active] / self.V2[active]
                w2 = np.zeros(self.Nx)
                w2[active] = self.A2[active] / self.V2[active] - g[active]**2
                omega_obs = np.sqrt(np.maximum(0.0, w2))
                gamma_pos = np.maximum(0.0, g)

        # Shift O(1) buffers
        self.xi_m3[:] = self.xi_m2
        self.xi_m2[:] = self.xi_m1
        self.xi_m1[:] = xi

        Gamma = self.c_omega * omega_obs + self.c_gamma * gamma_pos
        beta = dt * Gamma
        return beta / (1.0 + beta)


def run_burgers_est(kind, u0_fn, Nx, nu, T, cfl=0.15, U_scale=1.0,
                    c_omega=2.0, c_gamma=2.0, snap_t=()):
    L = 2.0 * np.pi
    x = np.linspace(0, L, Nx, endpoint=False)
    dx = L / Nx
    dt_raw = min(cfl * dx / U_scale, 0.2 * dx * dx / max(nu, 1e-12))
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    u = u0_fn(x)
    mass0 = np.mean(u)
    est = Estimator1D(kind, Nx, dt, dx, nu, U_scale=U_scale, c_omega=c_omega, c_gamma=c_gamma) if kind != 'none' else None

    targets = sorted(set(snap_t))
    snaps = {}
    sidx = 0
    th_sum = 0.0
    t0 = time.perf_counter()

    for n in range(1, n_steps + 1):
        u_star = ssp_rk3_step(u, dt, lambda v: rhs_burgers_split(v, dx, nu))
        if est is not None:
            xi = highpass_H(u_star)
            th = est.estimate_theta(u_star, xi)
            u = u_star - highpass_H(th * xi)
            th_sum += float(np.mean(th))
        else:
            u = u_star

        t = n * dt
        while sidx < len(targets) and t >= targets[sidx] - 0.5 * dt:
            snaps[targets[sidx]] = u.copy()
            sidx += 1

    elapsed = (time.perf_counter() - t0) * 1000.0
    return {
        'x': x, 'snaps': snaps, 'ms': elapsed,
        'mass_err': abs(np.mean(u) - mass0),
        'avg_th': th_sum / n_steps,
    }


if __name__ == "__main__":
    kinds = [
        ("Central (No Stab)", "none"),
        ("1. EMA-Rayleigh",   "ema_rayleigh"),
        ("2. TKEO-DESA",      "tkeo_desa"),
        ("3. JVP-Operator",   "jvp_op"),
        ("4. RLS-AR2",        "rls_ar2"),
        ("5. Frenet-Curv",    "frenet_curv"),
    ]

    # --- Test A: Moving Near-Inviscid Shock (nu=1e-4, u0=0.5+sin(x)) ---
    print("=" * 94)
    print("1D TEST A: Moving Near-Inviscid Shock (nu=1e-4, Nx=101, u0=0.5+sin(x), T=3.0s)")
    print("=" * 94)
    x_ref_m, ref_m = solve_ref_godunov(nu=1e-4, T=3.0, N_ref=4096, snapshot_times=(1.5, 3.0))
    x_101 = np.linspace(0, 2 * np.pi, 101, endpoint=False)
    ref_m_101 = {t: np.interp(x_101, x_ref_m, ref_m[t]) for t in (1.5, 3.0)}
    tv_ref_m = np.sum(np.abs(np.diff(ref_m_101[3.0])))

    print(f"{'Estimator':<20} | {'L2(1.5s)':>9} | {'L2(3.0s)':>9} | {'TV(3.0s)':>8} | {'MassErr':>8} | {'avg_th':>7} | {'Time(ms)':>8}")
    print("-" * 86)
    print(f"{'Exact Ref (N=4096)':<20} | {'0.00e+00':>9} | {'0.00e+00':>9} | {tv_ref_m:8.3f} | {'0.0e+00':>8} | {'---':>7} | {'---':>8}")
    res_m = {}
    for lbl, k in kinds:
        r = run_burgers_est(k, lambda x: 0.5 + np.sin(x), 101, 1e-4, 3.0, cfl=0.2,
                            U_scale=1.5, c_omega=3.0, c_gamma=3.0, snap_t=(1.5, 3.0))
        res_m[lbl] = r
        l15 = np.sqrt(np.mean((r['snaps'][1.5] - ref_m_101[1.5])**2))
        l30 = np.sqrt(np.mean((r['snaps'][3.0] - ref_m_101[3.0])**2))
        tv = np.sum(np.abs(np.diff(r['snaps'][3.0])))
        print(f"{lbl:<20} | {l15:9.2e} | {l30:9.2e} | {tv:8.3f} | {r['mass_err']:8.1e} | {r['avg_th']:7.4f} | {r['ms']:8.1f}")

    # --- Test B: Stationary Under-Resolved Shock (nu=0.002, u0=sin(x), T=1.5s & 5.0s) ---
    print("\n" + "=" * 94)
    print("1D TEST B: Stationary Shock (Standing-Wave Test: nu=0.002, Nx=101, u0=sin(x))")
    print("=" * 94)
    x_ref_s, ref_s, _, _ = solve_burgers_spectral(nu=0.002, T=5.0, N_ref=2048, snapshot_times=(1.5, 5.0))
    ref_s_101 = {t: sample_ref_on_grid(x_ref_s, ref_s[t], x_101) for t in (1.5, 5.0)}
    tv_ref_s = np.sum(np.abs(np.diff(ref_s_101[1.5])))
    print(f"{'Estimator':<20} | {'L2(1.5s)':>9} | {'Linf(1.5)':>9} | {'TV(1.5s)':>8} | {'L2(5.0s)':>9} | {'avg_th':>7}")
    print("-" * 78)
    print(f"{'Exact Ref':<20} | {'0.00e+00':>9} | {'0.00e+00':>9} | {tv_ref_s:8.3f} | {'0.00e+00':>9} | {'---':>7}")
    res_s = {}
    for lbl, k in kinds:
        r = run_burgers_est(k, np.sin, 101, 0.002, 5.0, cfl=0.15,
                            U_scale=1.0, c_omega=3.0, c_gamma=3.0, snap_t=(1.5, 5.0))
        res_s[lbl] = r
        l15 = np.sqrt(np.mean((r['snaps'][1.5] - ref_s_101[1.5])**2))
        li15 = np.max(np.abs(r['snaps'][1.5] - ref_s_101[1.5]))
        l50 = np.sqrt(np.mean((r['snaps'][5.0] - ref_s_101[5.0])**2))
        tv = np.sum(np.abs(np.diff(r['snaps'][1.5])))
        print(f"{lbl:<20} | {l15:9.2e} | {li15:9.2e} | {tv:8.3f} | {l50:9.2e} | {r['avg_th']:7.4f}")

    # --- Test C: Smooth Grid Convergence Order (nu=0.05, T=1.0s) ---
    print("\n" + "=" * 94)
    print("1D TEST C: Smooth Grid Convergence Order (nu=0.05, T=1.0s, N=32->64->128->256)")
    print("=" * 94)
    x_ref_c, ref_c, _, _ = solve_burgers_spectral(nu=0.05, T=1.0, N_ref=512, snapshot_times=(1.0,))
    Ns = [32, 64, 128, 256]
    for lbl, k in kinds:
        errs = []
        for N in Ns:
            r = run_burgers_est(k, np.sin, N, 0.05, 1.0, cfl=0.15, U_scale=1.0,
                                c_omega=3.0, c_gamma=3.0, snap_t=(1.0,))
            ref_N = sample_ref_on_grid(x_ref_c, ref_c[1.0], r['x'])
            errs.append(np.sqrt(np.mean((r['snaps'][1.0] - ref_N)**2)))
        ords = [np.log2(errs[i] / errs[i + 1]) for i in range(len(Ns) - 1)]
        print(f"{lbl:<20} | L2: {' '.join(f'{e:8.2e}' for e in errs)} | Orders: {' '.join(f'{o:5.2f}' for o in ords)}")

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    styles = [
        ("Central (No Stab)", 'c:', 1.4),
        ("1. EMA-Rayleigh",   'm-', 2.0),
        ("2. TKEO-DESA",      'r--', 1.8),
        ("3. JVP-Operator",   'g-', 2.0),
        ("4. RLS-AR2",        'b-.', 1.7),
        ("5. Frenet-Curv",    'orange', 1.7),
    ]
    ax = axes[0]
    ax.plot(x_ref_m, ref_m[3.0], 'k-', lw=2.5, label='Exact Ref')
    for lbl, st, lw in styles:
        ax.plot(x_101, res_m[lbl]['snaps'][3.0], st, lw=lw, label=lbl)
    ax.set_title("1D Moving Shock (nu=1e-4, T=3.0s)")
    ax.set_ylim(-0.8, 1.8); ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

    ax = axes[1]
    ax.plot(x_ref_s, ref_s[1.5], 'k-', lw=2.5, label='Exact Ref')
    for lbl, st, lw in styles:
        ax.plot(x_101, res_s[lbl]['snaps'][1.5], st, lw=lw, label=lbl)
    ax.set_title("1D Stationary Shock (nu=0.002, T=1.5s)")
    ax.set_xlim(2.0, 4.3); ax.set_ylim(-1.25, 1.25)
    ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

    out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_5_estimators_1d.png")
    plt.savefig(out_png, dpi=200)
    print(f"\nSaved 1D plot to {out_png}")
