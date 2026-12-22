import os
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import fft as spfft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_kh_spd_mer import (
    LX, LY, U0, init_kh, make_wavenumbers, project_spectral,
    vorticity_central, downsample_spectral, isotropic_energy_spectrum,
    gradx_c, grady_c, lap_c, conv_skew, highpass_x, highpass_y,
    eval_against_dns, print_table,
)


def box_avg_2d(f):
    """Separable 3x3 symmetric stencil G_x G_y with weights [0.25, 0.5, 0.25]."""
    gx = 0.25 * np.roll(f, -1, axis=0) + 0.5 * f + 0.25 * np.roll(f, 1, axis=0)
    return 0.25 * np.roll(gx, -1, axis=1) + 0.5 * gx + 0.25 * np.roll(gx, 1, axis=1)


def jvp_ns_skew(u, v, xiu, xiv, dx, dy, nu):
    """Exact analytical Frechet derivative of 2D skew-symmetric NS RHS:
    D(nu*lap(u) - C(u, u))[xi] = nu*lap(xi) - C(xi, u) - C(u, xi).
    """
    wu = nu * lap_c(xiu, dx, dy) - conv_skew(xiu, xiv, u, dx, dy) - conv_skew(u, v, xiu, dx, dy)
    wv = nu * lap_c(xiv, dx, dy) - conv_skew(xiu, xiv, v, dx, dy) - conv_skew(u, v, xiv, dx, dy)
    return wu, wv


class DirEstimator2D:
    """O(1)-memory vector-invariant directional MER estimator for 2D velocity fields."""
    def __init__(self, kind, Nx, Ny, dt, dx, dy, nu, c_omega=2.0, c_gamma=2.0):
        self.kind = kind
        self.Nx, self.Ny = Nx, Ny
        self.dt, self.dx, self.dy, self.nu = dt, dx, dy, nu
        self.c_omega, self.c_gamma = c_omega, c_gamma

        self.tau_W = 2.0 * min(dx, dy) / U0
        self.lam = 1.0 - np.exp(-dt / self.tau_W)
        self.lam_f = 1.0 - np.exp(-dt / (0.5 * self.tau_W))
        self.lam_s = 1.0 - np.exp(-dt / (1.5 * self.tau_W))
        self.lam_t = 1.0 - np.exp(-dt / (0.5 * self.tau_W))

        self.step_cnt = 0
        if kind != 'jvp_op':
            sh = (Nx, Ny)
            self.u1 = np.zeros(sh); self.v1 = np.zeros(sh)
            self.u2 = np.zeros(sh); self.v2 = np.zeros(sh)
            self.u3 = np.zeros(sh); self.v3 = np.zeros(sh)
            self.Ef = np.zeros(sh); self.Es = np.zeros(sh)
            if kind == 'ema_rayleigh':
                self.N = np.zeros(sh); self.D = np.zeros(sh)
            elif kind == 'tkeo_desa':
                self.P_del = np.zeros(sh); self.P_xi = np.zeros(sh)
            elif kind == 'rls_ar2':
                self.g11 = np.zeros(sh); self.g22 = np.zeros(sh); self.g12 = np.zeros(sh)
                self.b1 = np.zeros(sh); self.b2 = np.zeros(sh)
            elif kind == 'frenet_curv':
                self.V2 = np.zeros(sh); self.A2 = np.zeros(sh); self.VA = np.zeros(sh)

    def _env_gamma(self, e_now):
        self.Ef = (1.0 - self.lam_f) * self.Ef + self.lam_f * e_now
        self.Es = (1.0 - self.lam_s) * self.Es + self.lam_s * e_now
        gamma = np.zeros((self.Nx, self.Ny))
        m = (self.Ef + self.Es) > 1e-18
        gamma[m] = np.log((self.Ef[m] + 1e-22) / (self.Es[m] + 1e-22)) / (2.0 * self.tau_W)
        return np.maximum(0.0, gamma)

    def estimate(self, u_star, v_star, xiu, xiv):
        dt = self.dt
        self.step_cnt += 1

        if self.kind == 'jvp_op':
            wu, wv = jvp_ns_skew(u_star, v_star, xiu, xiv, self.dx, self.dy, self.nu)
            den = box_avg_2d(xiu * xiu + xiv * xiv)
            active = den > 1e-18
            gamma_op = np.zeros((self.Nx, self.Ny))
            gamma_op[active] = box_avg_2d(xiu * wu + xiv * wv)[active] / den[active]
            wpu = wu - gamma_op * xiu
            wpv = wv - gamma_op * xiv
            K_op = np.zeros((self.Nx, self.Ny))
            K_op[active] = box_avg_2d(wpu * wpu + wpv * wpv)[active] / den[active]
            omega_obs = np.sqrt(np.maximum(0.0, K_op))
            gamma_pos = np.maximum(0.0, gamma_op)
            beta = dt * (self.c_omega * omega_obs + self.c_gamma * gamma_pos)
            return beta / (1.0 + beta)

        gamma_env = self._env_gamma(xiu * xiu + xiv * xiv)
        omega_obs = np.zeros((self.Nx, self.Ny))
        gamma_pos = np.zeros((self.Nx, self.Ny))

        if self.kind == 'ema_rayleigh':
            if self.step_cnt >= 3:
                au = (xiu - 2.0 * self.u1 + self.u2) / (dt * dt)
                av = (xiv - 2.0 * self.v1 + self.v2) / (dt * dt)
                l = self.lam
                self.N = (1.0 - l) * self.N - l * (self.u1 * au + self.v1 * av)
                self.D = (1.0 - l) * self.D + l * (self.u1 * self.u1 + self.v1 * self.v1)
                active = self.D > 1e-18
                K = np.zeros((self.Nx, self.Ny))
                K[active] = self.N[active] / self.D[active]
                omega_obs = np.sqrt(np.maximum(0.0, K))
                gamma_pos = gamma_env

        elif self.kind == 'tkeo_desa':
            if self.step_cnt >= 4:
                psi_xi = (self.u1 * self.u1 + self.v1 * self.v1) - (xiu * self.u2 + xiv * self.v2)
                du0, dv0 = xiu - self.u1, xiv - self.v1
                du1, dv1 = self.u1 - self.u2, self.v1 - self.v2
                du2, dv2 = self.u2 - self.u3, self.v2 - self.v3
                psi_d = (du1 * du1 + dv1 * dv1) - (du0 * du2 + dv0 * dv2)
                lt = self.lam_t
                self.P_del = (1.0 - lt) * self.P_del + lt * psi_d
                self.P_xi = (1.0 - lt) * self.P_xi + lt * psi_xi
                pos = self.P_xi > 1e-18
                lam_mer = np.zeros((self.Nx, self.Ny))
                lam_mer[pos] = np.clip(self.P_del[pos] / self.P_xi[pos], 0.0, 4.0)
                omega_obs = np.sqrt(lam_mer) / dt
                gamma_pos = gamma_env

        elif self.kind == 'rls_ar2':
            if self.step_cnt >= 3:
                l = self.lam
                self.g11 = (1.0 - l) * self.g11 + l * (self.u1 * self.u1 + self.v1 * self.v1)
                self.g22 = (1.0 - l) * self.g22 + l * (self.u2 * self.u2 + self.v2 * self.v2)
                self.g12 = (1.0 - l) * self.g12 + l * (self.u1 * self.u2 + self.v1 * self.v2)
                self.b1 = (1.0 - l) * self.b1 + l * (xiu * self.u1 + xiv * self.v1)
                self.b2 = (1.0 - l) * self.b2 + l * (xiu * self.u2 + xiv * self.v2)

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
                    c_mask = active & (disc < 0.0) & (a2 < -1e-12)
                    if np.any(c_mask):
                        r = np.sqrt(np.maximum(-a2[c_mask], 1e-12))
                        cos_th = np.clip(a1[c_mask] / (2.0 * r), -1.0, 1.0)
                        omega_obs[c_mask] = np.arccos(cos_th) / dt
                        gamma_pos[c_mask] = np.maximum(0.0, np.log(np.maximum(r, 1e-6)) / dt)
                    r_mask = active & (disc >= 0.0)
                    if np.any(r_mask):
                        sq = np.sqrt(disc[r_mask])
                        mu1 = 0.5 * (a1[r_mask] + sq)
                        mu2 = 0.5 * (a1[r_mask] - sq)
                        mu_max = np.where(np.abs(mu1) >= np.abs(mu2), mu1, mu2)
                        gamma_pos[r_mask] = np.maximum(0.0, np.log(np.maximum(np.abs(mu_max), 1e-6)) / dt)
                        w_tmp = np.zeros_like(mu_max)
                        w_tmp[mu_max < -0.1] = np.pi / dt
                        omega_obs[r_mask] = w_tmp

        elif self.kind == 'frenet_curv':
            if self.step_cnt >= 3:
                vu_hi, vv_hi = (xiu - self.u1) / dt, (xiv - self.v1) / dt
                vu_lo, vv_lo = (self.u1 - self.u2) / dt, (self.v1 - self.v2) / dt
                vu_c, vv_c = 0.5 * (vu_hi + vu_lo), 0.5 * (vv_hi + vv_lo)
                v2_s = 0.5 * (vu_hi**2 + vv_hi**2 + vu_lo**2 + vv_lo**2)
                au = (xiu - 2.0 * self.u1 + self.u2) / (dt * dt)
                av = (xiv - 2.0 * self.v1 + self.v2) / (dt * dt)
                l = self.lam
                self.V2 = (1.0 - l) * self.V2 + l * v2_s
                self.A2 = (1.0 - l) * self.A2 + l * (au * au + av * av)
                self.VA = (1.0 - l) * self.VA + l * (vu_c * au + vv_c * av)
                active = self.V2 > 1e-18
                g = np.zeros((self.Nx, self.Ny))
                g[active] = self.VA[active] / self.V2[active]
                w2 = np.zeros((self.Nx, self.Ny))
                w2[active] = self.A2[active] / self.V2[active] - g[active]**2
                omega_obs = np.sqrt(np.maximum(0.0, w2))
                gamma_pos = np.maximum(0.0, g)

        self.u3[:] = self.u2; self.v3[:] = self.v2
        self.u2[:] = self.u1; self.v2[:] = self.v1
        self.u1[:] = xiu;     self.v1[:] = xiv

        beta = dt * (self.c_omega * omega_obs + self.c_gamma * gamma_pos)
        return beta / (1.0 + beta)


def run_2d_estimator(args):
    (label, kind, Nx, Ny, Re, T, cfl, snapshot_times, c_omega, c_gamma) = args
    t0 = time.time()
    nu = U0 * LY / Re
    dx, dy, KX, KY, K2, K2_inv = make_wavenumbers(Nx, Ny)
    _, _, u, v = init_kh(Nx, Ny)
    u, v = project_spectral(u, v, KX, KY, K2_inv)
    mom_u0, mom_v0 = float(np.mean(u)), float(np.mean(v))

    dt_raw = min(cfl * min(dx, dy) / U0, 0.2 * min(dx, dy)**2 / max(nu, 1e-12))
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    est_x = DirEstimator2D(kind, Nx, Ny, dt, dx, dy, nu, c_omega, c_gamma) if kind != 'none' else None
    est_y = DirEstimator2D(kind, Nx, Ny, dt, dx, dy, nu, c_omega, c_gamma) if kind != 'none' else None

    def rhs_skew(uu, vv):
        return (nu * lap_c(uu, dx, dy) - conv_skew(uu, vv, uu, dx, dy),
                nu * lap_c(vv, dx, dy) - conv_skew(uu, vv, vv, dx, dy))

    def rk3_step(uu, vv):
        r1u, r1v = rhs_skew(uu, vv)
        u1, v1 = project_spectral(uu + dt * r1u, vv + dt * r1v, KX, KY, K2_inv)
        r2u, r2v = rhs_skew(u1, v1)
        u2, v2 = project_spectral(0.75 * uu + 0.25 * (u1 + dt * r2u),
                                  0.75 * vv + 0.25 * (v1 + dt * r2v), KX, KY, K2_inv)
        r3u, r3v = rhs_skew(u2, v2)
        return project_spectral((1.0 / 3.0) * uu + (2.0 / 3.0) * (u2 + dt * r3u),
                                (1.0 / 3.0) * vv + (2.0 / 3.0) * (v2 + dt * r3v), KX, KY, K2_inv)

    targets = sorted(set(snapshot_times))
    snaps = {}
    t_hist, E_hist, Z_hist, thx_hist, thy_hist = [], [], [], [], []
    max_mom_err = 0.0
    diverged = False
    div_time = None
    diag_every = max(1, n_steps // 120)
    sidx = 0

    def rec(cur_t, uu, vv, tx, ty):
        w = vorticity_central(uu, vv, dx, dy)
        t_hist.append(cur_t)
        E_hist.append(0.5 * float(np.mean(uu**2 + vv**2)))
        Z_hist.append(0.5 * float(np.mean(w**2)))
        thx_hist.append(tx); thy_hist.append(ty)

    rec(0.0, u, v, 0.0, 0.0)

    for n in range(1, n_steps + 1):
        cur_t = n * dt
        u_s, v_s = rk3_step(u, v)
        tx, ty = 0.0, 0.0
        if est_x is not None:
            hxu, hxv = highpass_x(u_s), highpass_x(v_s)
            hyu, hyv = highpass_y(u_s), highpass_y(v_s)
            th_x = est_x.estimate(u_s, v_s, hxu, hxv)
            th_y = est_y.estimate(u_s, v_s, hyu, hyv)
            du = 0.5 * (highpass_x(th_x * hxu) + highpass_y(th_y * hyu))
            dv = 0.5 * (highpass_x(th_x * hxv) + highpass_y(th_y * hyv))
            u, v = project_spectral(u_s - du, v_s - dv, KX, KY, K2_inv)
            tx, ty = float(np.mean(th_x)), float(np.mean(th_y))
        else:
            u, v = u_s, v_s

        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))) or max(np.max(np.abs(u)), np.max(np.abs(v))) > 10.0:
            diverged = True; div_time = cur_t; break

        if n % diag_every == 0 or n == n_steps:
            rec(cur_t, u, v, tx, ty)
            me = max(abs(float(np.mean(u)) - mom_u0), abs(float(np.mean(v)) - mom_v0))
            if me > max_mom_err:
                max_mom_err = me

        while sidx < len(targets) and cur_t >= targets[sidx] - 0.5 * dt:
            snaps[targets[sidx]] = (u.copy(), v.copy(), vorticity_central(u, v, dx, dy).copy())
            sidx += 1

    elapsed = time.time() - t0
    print(f"[{label:<18} {Nx}x{Ny} Re={Re:.0f}] {'DIV' if diverged else 'OK':<3} in {elapsed:5.1f}s (th_x={np.mean(thx_hist):.3f}, th_y={np.mean(thy_hist):.3f})", flush=True)
    return {
        'label': label, 'kind': kind, 'Nx': Nx, 'Ny': Ny, 'Re': Re,
        'elapsed': elapsed, 'diverged': diverged, 'div_time': div_time,
        'snaps': snaps, 't_hist': np.array(t_hist),
        'E_hist': np.array(E_hist), 'Z_hist': np.array(Z_hist),
        'thx_hist': np.array(thx_hist), 'thy_hist': np.array(thy_hist),
        'max_mom_err': max_mom_err,
    }


def load_dns_cache(path, snaps_t):
    d = np.load(path)
    return {
        'Nx': int(d['Nx']), 'Ny': int(d['Ny']),
        't_hist': d['t_hist'], 'E_hist': d['E_hist'], 'Z_hist': d['Z_hist'],
        'snaps': {ts: (d[f'u_{ts}'], d[f'v_{ts}'], d[f'w_{ts}']) for ts in snaps_t},
    }


def print_table_with_time(title, results, dns_res, snapshot_times):
    print("\n" + "=" * 114)
    print(title)
    print("=" * 114)
    ts_str = " | ".join([f"L2({t:.0f}s)" for t in snapshot_times])
    print(f"{'Estimator':<20} | {'Time(s)':>7} | {ts_str} | {'dE/E(T)':>8} | {'Z/Z_d(T)':>8} | {'MomErr':>8} | {'th_x':>6} | {'th_y':>6}")
    print("-" * 114)
    t_end = snapshot_times[-1]
    for r in results:
        m = eval_against_dns(r, dns_res, snapshot_times)
        l2s = " | ".join([f"{m[t][0]:7.4f}" if m[t] is not None else "    ---" for t in snapshot_times])
        de = f"{m[t_end][1]:+8.2%}" if m[t_end] is not None else f"{'---':>8}"
        zr = f"{m[t_end][2]:8.3f}" if m[t_end] is not None else f"{'---':>8}"
        print(f"{r['label']:<20} | {r['elapsed']:7.1f} | {l2s} | {de} | {zr} | {r['max_mom_err']:8.1e} | {np.mean(r['thx_hist']):6.4f} | {np.mean(r['thy_hist']):6.4f}")


if __name__ == "__main__":
    out_dir = os.environ.get("OUT_DIR", ".")
    snaps_main = (2.0, 4.0, 6.0)
    dns_hi = load_dns_cache(os.path.join(out_dir, "dns_768x384_Re10000.npz"), snaps_main)
    dns_lo = load_dns_cache(os.path.join(out_dir, "dns_512x256_Re200.npz"), (2.0, 4.0))
    print("Loaded cached DNS references!", flush=True)

    # Fair gains: note TKEO/Frenet have higher instantaneous gain so we also test tuned gain
    est_specs = [
        ("Central (No Stab)", "none",         0.0, 0.0),
        ("1. EMA-Rayleigh",   "ema_rayleigh", 2.0, 2.0),
        ("2. TKEO-DESA",      "tkeo_desa",    1.0, 1.0),
        ("3. JVP-Operator",   "jvp_op",       2.0, 2.0),
        ("4. RLS-AR2",        "rls_ar2",      2.0, 2.0),
        ("5. Frenet-Curv",    "frenet_curv",  1.0, 1.0),
    ]

    jobs_256 = [(lbl, k, 256, 128, 10000.0, 6.0, 0.1, snaps_main, cw, cg) for lbl, k, cw, cg in est_specs]
    jobs_128 = [(lbl, k, 128,  64, 10000.0, 6.0, 0.1, snaps_main, cw, cg) for lbl, k, cw, cg in est_specs]
    jobs_200 = [(lbl, k, 128,  64,   200.0, 4.0, 0.1, (2.0, 4.0), cw, cg) for lbl, k, cw, cg in est_specs]

    all_jobs = jobs_256 + jobs_128 + jobs_200
    with ProcessPoolExecutor(max_workers=len(all_jobs)) as ex:
        all_res = list(ex.map(run_2d_estimator, all_jobs))

    n = len(est_specs)
    res_256, res_128, res_200 = all_res[:n], all_res[n:2*n], all_res[2*n:]

    print_table_with_time("2D K-H CASE A: Re=10000, 256x128 (vs 768x384 DNS) — 5 FFT-Free K Estimators", res_256, dns_hi, snaps_main)
    print_table_with_time("2D K-H CASE B: Re=10000, 128x64 (vs 768x384 DNS) — Severe Coarse Grid", res_128, dns_hi, snaps_main)
    print_table_with_time("2D K-H CASE C: Re=200, 128x64 (vs 512x256 DNS) — Viscous Adaptivity", res_200, dns_lo, (2.0, 4.0))

    # Plot 2D Vorticity & Spectrum + Speed Comparison
    by256 = {r['label']: r for r in res_256}
    fig1, axes = plt.subplots(2, 3, figsize=(16, 7.5), layout='constrained')
    fig1.suptitle("5 FFT-Free K-Estimators in 2D K-H (Re=10000, 256x128, T=6.0s) vs 768x384 DNS", fontsize=14)
    w_dns = dns_hi['snaps'][6.0][2]
    vmax = float(np.percentile(np.abs(w_dns), 99.5))
    panels = [
        ("DNS 768x384 (Exact Ref)", w_dns),
        ("1. EMA-Rayleigh (O(1))",  by256["1. EMA-Rayleigh"]['snaps'][6.0][2]),
        ("2. TKEO-DESA (4-step)",   by256["2. TKEO-DESA"]['snaps'][6.0][2]),
        ("3. JVP-Operator (0-mem)", by256["3. JVP-Operator"]['snaps'][6.0][2]),
        ("4. RLS-AR2 (Poles)",      by256["4. RLS-AR2"]['snaps'][6.0][2]),
        ("5. Frenet-Curv (Geom)",   by256["5. Frenet-Curv"]['snaps'][6.0][2]),
    ]
    for ax, (title, w) in zip(axes.flat, panels):
        ax.set_title(title, fontsize=11)
        pcm = ax.imshow(w.T, origin='lower', extent=[0, LX, 0, LY], cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='equal')
        ax.set_xlabel("x"); ax.set_ylabel("y")
    fig1.colorbar(pcm, ax=axes, shrink=0.8, label="Vorticity $\\omega_z$")
    fig1.savefig(os.path.join(out_dir, "kh_5_estimators_vorticity.png"), dpi=200)

    fig2, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    fig2.suptitle("5 FFT-Free K-Estimators: Energy, Spectrum & Runtime (256x128, Re=10000)", fontsize=14)
    styles = [
        ("Central (No Stab)", 'c:', 1.5),
        ("1. EMA-Rayleigh",   'm-', 2.0),
        ("2. TKEO-DESA",      'r--', 1.8),
        ("3. JVP-Operator",   'g-', 2.0),
        ("4. RLS-AR2",        'b-.', 1.8),
        ("5. Frenet-Curv",    'orange', 1.8),
    ]
    ax = axes[0]
    ax.plot(dns_hi['t_hist'], dns_hi['E_hist'], 'k-', lw=2.5, label='DNS 768x384')
    for lbl, st, lw in styles:
        r = by256[lbl]
        ax.plot(r['t_hist'], r['E_hist'], st, lw=lw, label=lbl)
    ax.set_title("(a) Kinetic Energy E(t)"); ax.set_xlabel("t"); ax.set_ylabel("E(t)")
    ax.legend(fontsize=8); ax.grid(True, ls='--', alpha=0.5)

    ax = axes[1]
    kd, Ed = isotropic_energy_spectrum(dns_hi['snaps'][6.0][0], dns_hi['snaps'][6.0][1])
    ax.loglog(kd, Ed, 'k-', lw=2.5, label='DNS 768x384')
    for lbl, st, lw in styles:
        kc, Ec = isotropic_energy_spectrum(by256[lbl]['snaps'][6.0][0], by256[lbl]['snaps'][6.0][1])
        ax.loglog(kc, Ec, st, lw=lw, label=lbl)
    ax.set_title("(b) Energy Spectrum E(k) @ T=6s"); ax.set_xlabel("k"); ax.set_ylabel("E(k)")
    ax.set_ylim(1e-11, 1e0); ax.set_xlim(1, 160)
    ax.legend(fontsize=8); ax.grid(True, which='both', ls='--', alpha=0.5)

    ax = axes[2]
    labels_short = [r['label'] for r in res_256]
    times = [r['elapsed'] for r in res_256]
    l2s = [eval_against_dns(r, dns_hi, (6.0,))[6.0][0] for r in res_256]
    colors = ['cyan', 'magenta', 'red', 'green', 'blue', 'orange']
    for l_s, tm, l2v, col in zip(labels_short, times, l2s, colors):
        ax.scatter(tm, l2v, s=110, color=col, edgecolors='k', zorder=5, label=l_s)
        ax.annotate(l_s, (tm, l2v), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
    ax.set_title("(c) Accuracy vs. Wall-Clock Time (Lower-Left = Better)")
    ax.set_xlabel("Runtime on 256x128 (s)"); ax.set_ylabel("Velocity L2 Error @ T=6s")
    ax.grid(True, ls='--', alpha=0.5)
    fig2.savefig(os.path.join(out_dir, "kh_5_estimators_summary.png"), dpi=200)
    print("Saved 2D 5-estimator plots!", flush=True)
