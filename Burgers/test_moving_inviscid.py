import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Test: Moving near-inviscid Burgers shock: u0(x) = 0.5 + sin(x), nu = 1e-4 (Re_cell ~ 600!)
# Here pure conservative Central RK3 genuinely blows up (nonlinear aliasing instability),
# and the shock moves at speed s = 0.5 so spatial Gibbs ringing creates strong temporal MER!

def solve_ref_godunov(nu, T, N_ref=4096, snapshot_times=(1.5, 3.0)):
    L = 2.0 * np.pi
    x = np.linspace(0, L, N_ref, endpoint=False)
    dx = L / N_ref
    u = 0.5 + np.sin(x)
    dt_raw = min(0.4 * dx / 1.5, 0.2 * dx * dx / max(nu, 1e-12))
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    def rhs(v):
        vp = np.roll(v, -1)
        f_half = 0.5 * np.maximum(v, 0.0)**2 + 0.5 * np.minimum(vp, 0.0)**2
        conv = (f_half - np.roll(f_half, 1)) / dx
        visc = nu * (vp - 2.0 * v + np.roll(v, 1)) / (dx * dx)
        return visc - conv

    snaps = {}
    targets = sorted(snapshot_times)
    idx = 0
    for n in range(1, n_steps + 1):
        u1 = u + dt * rhs(u)
        u = 0.5 * u + 0.5 * (u1 + dt * rhs(u1))
        t = n * dt
        while idx < len(targets) and t >= targets[idx] - 0.5 * dt:
            snaps[targets[idx]] = u.copy()
            idx += 1
    return x, snaps


def rhs_central_cons(u, dx, nu):
    up = np.roll(u, -1)
    um = np.roll(u, 1)
    conv = (0.5 * up**2 - 0.5 * um**2) / (2.0 * dx)
    visc = nu * (up - 2.0 * u + um) / (dx * dx)
    return visc - conv


def rhs_central_split(u, dx, nu):
    """Kinetic-energy-preserving split form: (1/3)*(u*u_x + (u^2)_x) -> conserves energy, NOT momentum?
    Actually (1/3)*(u_j*(u_{j+1}-u_{j-1}) + (u_{j+1}^2 - u_{j-1}^2))/(2*dx) =
    (u_{j+1}*(u_{j+1}+u_j) - u_{j-1}*(u_{j-1}+u_j))/(6*dx) -> EXACTLY conserves BOTH momentum AND L2 energy!
    """
    up = np.roll(u, -1)
    um = np.roll(u, 1)
    f_p = (up**2 + up * u + u**2) / 6.0  # flux at j+1/2
    f_m = np.roll(f_p, 1)
    conv = (f_p - f_m) / dx
    visc = nu * (up - 2.0 * u + um) / (dx * dx)
    return visc - conv


def rhs_upwind(u, dx, nu):
    up = np.roll(u, -1)
    f_half = 0.5 * np.maximum(u, 0.0)**2 + 0.5 * np.minimum(up, 0.0)**2
    conv = (f_half - np.roll(f_half, 1)) / dx
    visc = nu * (up - 2.0 * u + np.roll(u, 1)) / (dx * dx)
    return visc - conv


def highpass_H(u):
    return -0.25 * (np.roll(u, -1) - 2.0 * u + np.roll(u, 1))


def ssp_rk3(u, dt, rhs_fn):
    u1 = u + dt * rhs_fn(u)
    u2 = 0.75 * u + 0.25 * (u1 + dt * rhs_fn(u1))
    return (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs_fn(u2))


def run_case(mode, flux='cons', Nx=101, nu=1e-4, T=3.0, cfl=0.2,
             c_omega=2.0, c_gamma=2.0, const_theta=0.2, snaps_t=(1.5, 3.0)):
    L = 2.0 * np.pi
    x = np.linspace(0, L, Nx, endpoint=False)
    dx = L / Nx
    dt_raw = cfl * dx / 1.5
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    u = 0.5 + np.sin(x)
    mass0 = np.mean(u)

    W = max(6, int(round((2.0 * dx / 1.5) / dt)))
    if W % 2 == 1:
        W += 1
    xi_hist = np.zeros((W, Nx))
    cnt = 0

    rhs_map = {
        'cons': lambda v: rhs_central_cons(v, dx, nu),
        'split': lambda v: rhs_central_split(v, dx, nu),
        'upwind': lambda v: rhs_upwind(v, dx, nu),
    }
    rhs_fn = rhs_map[flux]

    snaps = {}
    targets = sorted(snaps_t)
    idx = 0
    diverged = False
    div_t = None
    th_list = []

    for n in range(1, n_steps + 1):
        t = n * dt
        u_star = ssp_rk3(u, dt, rhs_fn)

        if mode == 'none':
            u = u_star
            th_list.append(0.0)
        elif mode == 'const_hyper':
            xi = highpass_H(u_star)
            u = u_star - highpass_H(const_theta * xi)
            th_list.append(const_theta)
        elif mode == 'spd_mer':
            xi = highpass_H(u_star)
            xi_hist = np.roll(xi_hist, -1, axis=0)
            xi_hist[-1, :] = xi
            cnt += 1
            theta = np.zeros(Nx)
            if cnt >= W:
                accel = (xi_hist[2:] - 2.0 * xi_hist[1:-1] + xi_hist[:-2]) / (dt * dt)
                disp = xi_hist[1:-1]
                den = np.sum(disp * disp, axis=0)
                active = den > 1e-16
                K_obs = np.zeros(Nx)
                K_obs[active] = -np.sum(disp[:, active] * accel[:, active], axis=0) / den[active]
                omega_obs = np.sqrt(np.maximum(0.0, K_obs))

                half = W // 2
                E1 = np.mean(xi_hist[:half]**2, axis=0)
                E2 = np.mean(xi_hist[half:]**2, axis=0)
                gamma_obs = np.zeros(Nx)
                mg = (E1 + E2) > 1e-16
                gamma_obs[mg] = np.log((E2[mg] + 1e-20) / (E1[mg] + 1e-20)) / (W * dt)
                gamma_pos = np.maximum(0.0, gamma_obs)

                Gamma_eff = c_omega * omega_obs + c_gamma * gamma_pos
                beta = dt * Gamma_eff
                theta = beta / (1.0 + beta)
            u = u_star - highpass_H(theta * xi)
            th_list.append(float(np.mean(theta)))

        if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 10.0:
            diverged = True
            div_t = t
            break

        while idx < len(targets) and t >= targets[idx] - 0.5 * dt:
            snaps[targets[idx]] = u.copy()
            idx += 1

    return {
        'x': x, 'snaps': snaps, 'diverged': diverged, 'div_t': div_t,
        'mass_err': abs(np.mean(u) - mass0) if not diverged else np.nan,
        'avg_th': float(np.mean(th_list)) if th_list else 0.0,
    }


if __name__ == "__main__":
    print("Computing high-res reference (N=4096) for moving shock nu=1e-4...")
    x_ref, ref_snaps = solve_ref_godunov(nu=1e-4, T=3.0, N_ref=4096, snapshot_times=(1.5, 3.0))
    x_101 = np.linspace(0, 2 * np.pi, 101, endpoint=False)
    ref_101 = {t: np.interp(x_101, x_ref, ref_snaps[t]) for t in (1.5, 3.0)}

    configs = [
        ("Central-Cons (RK3)",       'none',        'cons',   {}),
        ("Central-Split (RK3)",      'none',        'split',  {}),
        ("Upwind (RK3)",             'none',        'upwind', {}),
        ("Const Hyper th=0.5 (Cons)",'const_hyper', 'cons',   {'const_theta': 0.5}),
        ("SPD-MER c=2 (Cons)",       'spd_mer',     'cons',   {'c_omega': 2.0, 'c_gamma': 2.0}),
        ("SPD-MER c=5 (Cons)",       'spd_mer',     'cons',   {'c_omega': 5.0, 'c_gamma': 5.0}),
        ("SPD-MER c=5 (Split)",      'spd_mer',     'split',  {'c_omega': 5.0, 'c_gamma': 5.0}),
    ]

    print(f"\n{'Method':<26} | {'Status':<10} | {'L2(1.5s)':>9} | {'L2(3.0s)':>9} | {'TV(3.0s)':>8} | {'MassErr':>9} | {'avg_th':>7}")
    print("-" * 95)
    tv_ref = np.sum(np.abs(np.diff(ref_101[3.0])))
    print(f"{'Exact Ref (N=4096)':<26} | {'EXACT':<10} | {'0.00e+00':>9} | {'0.00e+00':>9} | {tv_ref:8.3f} | {'0.00e+00':>9} | {'---':>7}")

    results = {}
    for name, mode, flux, kw in configs:
        r = run_case(mode, flux=flux, Nx=101, nu=1e-4, T=3.0, cfl=0.2, **kw)
        results[name] = r
        st = f"DIV@{r['div_t']:.2f}s" if r['diverged'] else "OK"
        l15 = f"{np.sqrt(np.mean((r['snaps'][1.5]-ref_101[1.5])**2)):9.2e}" if 1.5 in r['snaps'] else f"{'---':>9}"
        l30 = f"{np.sqrt(np.mean((r['snaps'][3.0]-ref_101[3.0])**2)):9.2e}" if 3.0 in r['snaps'] else f"{'---':>9}"
        tv = f"{np.sum(np.abs(np.diff(r['snaps'][3.0]))):8.3f}" if 3.0 in r['snaps'] else f"{'---':>8}"
        me = f"{r['mass_err']:9.2e}" if np.isfinite(r['mass_err']) else f"{'---':>9}"
        print(f"{name:<26} | {st:<10} | {l15} | {l30} | {tv} | {me} | {r['avg_th']:7.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for ax, ts in zip(axes, (1.5, 3.0)):
        ax.plot(x_ref, ref_snaps[ts], 'k-', lw=2.5, label='Exact Ref (N=4096)')
        for name, style in [
            ("Central-Cons (RK3)", 'c:'),
            ("Upwind (RK3)", 'b--'),
            ("SPD-MER c=5 (Cons)", 'm-'),
            ("SPD-MER c=5 (Split)", 'g-.'),
        ]:
            if ts in results[name]['snaps']:
                ax.plot(x_101, results[name]['snaps'][ts], style, lw=1.8, label=name)
        ax.set_title(f"Moving Near-Inviscid Shock (nu=1e-4, Nx=101) @ T={ts}s")
        ax.set_xlabel("x"); ax.set_ylabel("u(x,t)")
        ax.set_ylim(-1.0, 2.0)
        ax.legend(fontsize=9); ax.grid(True, ls='--', alpha=0.5)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_moving_inviscid.png")
    plt.savefig(out, dpi=200)
    print(f"\nSaved plot to {out}")
