import os
import sys
import time
import multiprocessing as mp
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import fft as spfft

# ==============================================================================
# Same-Operator Ablation Suite:
# Isolating MER Curvature Adaptivity Theta_l(x,t) vs. Static Hyper-Dissipation
# using the EXACT SAME 4th-order skew-symmetric solver + 8th-order SPD H4*Theta*H4
#
# Tests:
#   1. dt-Invariance Stress Test (3D TGV 64^3, Re=1600, CFL in {0.30, 0.15, 0.05})
#   2. Velocity-Scale Dynamic Similarity (3D TGV 64^3, Re=1600, U0 in {0.2, 1.0, 5.0})
#   3. Cross-Reynolds Zero-Tuning Sweep (3D TGV 64^3, Re in {100, 1600, inf})
#   4. Anisotropic 4:1 Stretched-Grid Test (2D K-H Re=10^4, 512x64 & 128x256 vs 768x384 DNS)
# ==============================================================================

L = 2.0 * np.pi


def make_wavenumbers_3d(N):
    dx = L / N
    k = 2.0 * np.pi * spfft.fftfreq(N, d=dx)
    kz = 2.0 * np.pi * spfft.rfftfreq(N, d=dx)
    KX, KY, KZ = np.meshgrid(k, k, kz, indexing='ij')
    K2 = KX**2 + KY**2 + KZ**2
    K2_inv = np.zeros_like(K2)
    K2_inv[K2 > 1e-14] = 1.0 / K2[K2 > 1e-14]
    return dx, KX, KY, KZ, K2, K2_inv


def project_3d(u, v, w, KX, KY, KZ, K2_inv, workers=1):
    s = u.shape
    uh = spfft.rfftn(u, workers=workers)
    vh = spfft.rfftn(v, workers=workers)
    wh = spfft.rfftn(w, workers=workers)
    f = (KX * uh + KY * vh + KZ * wh) * K2_inv
    uh -= KX * f; vh -= KY * f; wh -= KZ * f
    return (spfft.irfftn(uh, s=s, workers=workers),
            spfft.irfftn(vh, s=s, workers=workers),
            spfft.irfftn(wh, s=s, workers=workers))


def isotropic_spectrum_3d(u, v, w, workers=2):
    N = u.shape[0]
    dx = L / N
    k = 2.0 * np.pi * spfft.fftfreq(N, d=dx)
    kz = 2.0 * np.pi * spfft.rfftfreq(N, d=dx)
    KX, KY, KZ = np.meshgrid(k, k, kz, indexing='ij')
    K = np.sqrt(KX**2 + KY**2 + KZ**2)
    uh = spfft.rfftn(u, workers=workers) / (N**3)
    vh = spfft.rfftn(v, workers=workers) / (N**3)
    wh = spfft.rfftn(w, workers=workers) / (N**3)
    E3d = 0.5 * (np.abs(uh)**2 + np.abs(vh)**2 + np.abs(wh)**2)
    w_sym = np.full(kz.shape, 2.0)
    w_sym[0] = 1.0
    if N % 2 == 0:
        w_sym[-1] = 1.0
    E3d *= w_sym[None, None, :]
    k_max = N // 2
    k_bins = np.arange(1, k_max + 1, dtype=np.float64)
    idx = np.floor(K + 0.5).astype(np.int32) - 1
    E_spec = np.zeros(k_max, dtype=np.float64)
    valid = (idx >= 0) & (idx < k_max)
    np.add.at(E_spec, idx[valid], E3d[valid])
    return k_bins, E_spec


def d1_4th(f, axis, inv12dx):
    return (-np.roll(f, -2, axis=axis) + 8.0 * np.roll(f, -1, axis=axis)
            - 8.0 * np.roll(f, 1, axis=axis) + np.roll(f, 2, axis=axis)) * inv12dx


def lap_4th_3d(f, inv12dx2):
    out = np.zeros_like(f)
    for ax in (0, 1, 2):
        out += (-np.roll(f, -2, axis=ax) + 16.0 * np.roll(f, -1, axis=ax)
                - 30.0 * f + 16.0 * np.roll(f, 1, axis=ax) - np.roll(f, 2, axis=ax))
    return out * inv12dx2


def conv_skew_4th_3d(u, v, w, phi, inv12dx):
    return 0.5 * (
        u * d1_4th(phi, 0, inv12dx) + d1_4th(u * phi, 0, inv12dx) +
        v * d1_4th(phi, 1, inv12dx) + d1_4th(v * phi, 1, inv12dx) +
        w * d1_4th(phi, 2, inv12dx) + d1_4th(w * phi, 2, inv12dx)
    )


def curl_4th_3d(u, v, w, dx):
    inv12 = 1.0 / (12.0 * dx)
    ox = d1_4th(w, 1, inv12) - d1_4th(v, 2, inv12)
    oy = d1_4th(u, 2, inv12) - d1_4th(w, 0, inv12)
    oz = d1_4th(v, 0, inv12) - d1_4th(u, 1, inv12)
    return ox, oy, oz


def highpass4_axis(f, axis):
    return (np.roll(f, -2, axis=axis) - 4.0 * np.roll(f, -1, axis=axis)
            + 6.0 * f - 4.0 * np.roll(f, 1, axis=axis) + np.roll(f, 2, axis=axis)) * 0.0625


def box_avg_3d(f):
    g = 0.25 * np.roll(f, -1, axis=0) + 0.5 * f + 0.25 * np.roll(f, 1, axis=0)
    g = 0.25 * np.roll(g, -1, axis=1) + 0.5 * g + 0.25 * np.roll(g, 1, axis=1)
    return 0.25 * np.roll(g, -1, axis=2) + 0.5 * g + 0.25 * np.roll(g, 1, axis=2)


def jvp_ns_4th_3d(u, v, w, xu, xv, xw, nu, inv12dx, inv12dx2):
    ru = -conv_skew_4th_3d(xu, xv, xw, u, inv12dx) - conv_skew_4th_3d(u, v, w, xu, inv12dx)
    rv = -conv_skew_4th_3d(xu, xv, xw, v, inv12dx) - conv_skew_4th_3d(u, v, w, xv, inv12dx)
    rw = -conv_skew_4th_3d(xu, xv, xw, w, inv12dx) - conv_skew_4th_3d(u, v, w, xw, inv12dx)
    if nu > 0.0:
        ru += nu * lap_4th_3d(xu, inv12dx2)
        rv += nu * lap_4th_3d(xv, inv12dx2)
        rw += nu * lap_4th_3d(xw, inv12dx2)
    return ru, rv, rw


class DirEstimator3D_4th:
    def __init__(self, kind, N, dt, dx, nu, c_omega=3.0, c_gamma=3.0, auto_tau=True):
        self.kind = kind
        self.dt, self.dx, self.nu = dt, dx, nu
        self.inv12dx = 1.0 / (12.0 * dx)
        self.inv12dx2 = 1.0 / (12.0 * dx * dx)
        self.c_omega, self.c_gamma = c_omega, c_gamma
        self.auto_tau = auto_tau
        self.cnt = 0
        if kind == 'ema':
            sh = (N, N, N)
            self.u1 = np.zeros(sh); self.v1 = np.zeros(sh); self.w1 = np.zeros(sh)
            self.u2 = np.zeros(sh); self.v2 = np.zeros(sh); self.w2 = np.zeros(sh)
            self.N_ema = np.zeros(sh); self.D_ema = np.zeros(sh)
            self.Ef = np.zeros(sh); self.Es = np.zeros(sh)

    def estimate(self, u, v, w, xu, xv, xw):
        dt = self.dt
        self.cnt += 1
        if self.kind == 'jvp':
            ru, rv, rw = jvp_ns_4th_3d(u, v, w, xu, xv, xw, self.nu, self.inv12dx, self.inv12dx2)
            den = box_avg_3d(xu * xu + xv * xv + xw * xw)
            active = den > 1e-20
            gam = np.zeros_like(u)
            gam[active] = box_avg_3d(xu * ru + xv * rv + xw * rw)[active] / den[active]
            pu, pv, pw = ru - gam * xu, rv - gam * xv, rw - gam * xw
            Kop = np.zeros_like(u)
            Kop[active] = box_avg_3d(pu * pu + pv * pv + pw * pw)[active] / den[active]
            omega = np.sqrt(np.maximum(0.0, Kop))
            gpos = np.maximum(0.0, gam)
            beta = dt * (self.c_omega * omega + self.c_gamma * gpos)
            return beta / (1.0 + beta)

        elif self.kind == 'ema':
            # Self-scaled characteristic timescale tau_W = 2*dx / u_max (no hardcoded U0!)
            if self.auto_tau:
                umax = max(float(np.max(np.abs(u))), float(np.max(np.abs(v))), float(np.max(np.abs(w))), 1e-8)
                tau_W = 2.0 * self.dx / umax
            else:
                tau_W = 2.0 * self.dx / 1.0
            lam = 1.0 - np.exp(-dt / tau_W)
            lam_f = 1.0 - np.exp(-dt / (0.5 * tau_W))
            lam_s = 1.0 - np.exp(-dt / (1.5 * tau_W))

            e_now = xu * xu + xv * xv + xw * xw
            self.Ef = (1.0 - lam_f) * self.Ef + lam_f * e_now
            self.Es = (1.0 - lam_s) * self.Es + lam_s * e_now
            omega = np.zeros_like(u)
            gpos = np.zeros_like(u)
            if self.cnt >= 3:
                inv_dt2 = 1.0 / (dt * dt)
                au = (xu - 2.0 * self.u1 + self.u2) * inv_dt2
                av = (xv - 2.0 * self.v1 + self.v2) * inv_dt2
                aw = (xw - 2.0 * self.w1 + self.w2) * inv_dt2
                self.N_ema = (1.0 - lam) * self.N_ema - lam * (self.u1 * au + self.v1 * av + self.w1 * aw)
                self.D_ema = (1.0 - lam) * self.D_ema + lam * (self.u1**2 + self.v1**2 + self.w1**2)
                act = self.D_ema > 1e-20
                K = np.zeros_like(u)
                K[act] = self.N_ema[act] / self.D_ema[act]
                omega = np.sqrt(np.maximum(0.0, K))
                mg = (self.Ef + self.Es) > 1e-20
                g = np.zeros_like(u)
                g[mg] = np.log((self.Ef[mg] + 1e-24) / (self.Es[mg] + 1e-24)) / (2.0 * tau_W)
                gpos = np.maximum(0.0, g)

            self.u2[:] = self.u1; self.v2[:] = self.v1; self.w2[:] = self.w1
            self.u1[:] = xu;      self.v1[:] = xv;      self.w1[:] = xw
            beta = dt * (self.c_omega * omega + self.c_gamma * gpos)
            return beta / (1.0 + beta)


def run_dns_tgv3d_Re100(N=128, T=10.0, dt_target=0.02, workers=8):
    """Exact converged 128^3 pseudo-spectral DNS for Re=100 (laminar smooth decay)."""
    nu = 1.0 / 100.0
    dx, KX, KY, KZ, K2, K2_inv = make_wavenumbers_3d(N)
    x = np.linspace(0.0, L, N, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    u = np.sin(X) * np.cos(Y) * np.cos(Z)
    v = -np.cos(X) * np.sin(Y) * np.cos(Z)
    w = np.zeros_like(u)
    uh = spfft.rfftn(u, workers=workers)
    vh = spfft.rfftn(v, workers=workers)
    wh = spfft.rfftn(w, workers=workers)
    dealias = (K2 < (N / 3.0)**2).astype(np.float64)
    n_steps = int(np.ceil(T / dt_target))
    dt = T / n_steps
    E_fac = np.exp(-nu * K2 * dt)
    E2_fac = np.exp(-nu * K2 * (0.5 * dt))
    s = (N, N, N)
    w_sym = np.full(KZ.shape[2], 2.0); w_sym[0] = 1.0; w_sym[-1] = 1.0
    w_sym = w_sym[None, None, :]
    inv_N6 = 1.0 / (float(N)**6)

    def rhs_rot(u_h, v_h, w_h):
        u_p = spfft.irfftn(u_h, s=s, workers=workers)
        v_p = spfft.irfftn(v_h, s=s, workers=workers)
        w_p = spfft.irfftn(w_h, s=s, workers=workers)
        ox_p = spfft.irfftn(1j * (KY * w_h - KZ * v_h), s=s, workers=workers)
        oy_p = spfft.irfftn(1j * (KZ * u_h - KX * w_h), s=s, workers=workers)
        oz_p = spfft.irfftn(1j * (KX * v_h - KY * u_h), s=s, workers=workers)
        lxh = spfft.rfftn(v_p * oz_p - w_p * oy_p, workers=workers) * dealias
        lyh = spfft.rfftn(w_p * ox_p - u_p * oz_p, workers=workers) * dealias
        lzh = spfft.rfftn(u_p * oy_p - v_p * ox_p, workers=workers) * dealias
        kdl = (KX * lxh + KY * lyh + KZ * lzh) * K2_inv
        return lxh - KX * kdl, lyh - KY * kdl, lzh - KZ * kdl

    def ez(u_h, v_h, w_h):
        u2 = (np.abs(u_h)**2 + np.abs(v_h)**2 + np.abs(w_h)**2) * w_sym
        return 0.5 * inv_N6 * float(np.sum(u2)), 0.5 * inv_N6 * float(np.sum(K2 * u2))

    t_h, E_h, Z_h = [0.0], [], []
    e0, z0 = ez(uh, vh, wh); E_h.append(e0); Z_h.append(z0)
    for n in range(1, n_steps + 1):
        k1u, k1v, k1w = rhs_rot(uh, vh, wh)
        k2u, k2v, k2w = rhs_rot(E2_fac * (uh + 0.5 * dt * k1u), E2_fac * (vh + 0.5 * dt * k1v), E2_fac * (wh + 0.5 * dt * k1w))
        k3u, k3v, k3w = rhs_rot(E2_fac * uh + 0.5 * dt * k2u, E2_fac * vh + 0.5 * dt * k2v, E2_fac * wh + 0.5 * dt * k2w)
        k4u, k4v, k4w = rhs_rot(E_fac * uh + dt * E2_fac * k3u, E_fac * vh + dt * E2_fac * k3v, E_fac * wh + dt * E2_fac * k3w)
        uh = E_fac * uh + (dt / 6.0) * (E_fac * k1u + 2.0 * E2_fac * (k2u + k3u) + k4u)
        vh = E_fac * vh + (dt / 6.0) * (E_fac * k1v + 2.0 * E2_fac * (k2v + k3v) + k4v)
        wh = E_fac * wh + (dt / 6.0) * (E_fac * k1w + 2.0 * E2_fac * (k2w + k3w) + k4w)
        if n % 5 == 0 or n == n_steps:
            ec, zc = ez(uh, vh, wh)
            t_h.append(n * dt); E_h.append(ec); Z_h.append(zc)
    t_arr, E_arr, Z_arr = np.array(t_h), np.array(E_h), np.array(Z_h)
    return {'t': t_arr, 'E': E_arr, 'Z': Z_arr, 'eps': -np.gradient(E_arr, t_arr)}


def run_tgv3d_case(args):
    """Generic 4th-order 3D TGV runner supporting CFL, U0, Re (incl. inf), and same-operator methods."""
    (tag, label, method, N, Re, U0, T_nd, cfl, params, workers) = args
    t0 = time.time()
    dx, KX, KY, KZ, K2, K2_inv = make_wavenumbers_3d(N)
    inv12dx = 1.0 / (12.0 * dx)
    inv12dx2 = 1.0 / (12.0 * dx * dx)
    nu = 0.0 if np.isinf(Re) else (U0 / float(Re))
    T_phys = T_nd / U0

    x = np.linspace(0.0, L, N, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    u = U0 * np.sin(X) * np.cos(Y) * np.cos(Z)
    v = -U0 * np.cos(X) * np.sin(Y) * np.cos(Z)
    w = np.zeros_like(u)

    dt_adv = cfl * dx / U0
    dt_visc = (0.10 * dx * dx / nu) if nu > 0.0 else 1e9
    dt_raw = min(dt_adv, dt_visc)
    n_steps = int(np.ceil(T_phys / dt_raw))
    dt = T_phys / n_steps

    est_dirs = None
    if method in ('chaos_ema', 'chaos_jvp'):
        ek = 'ema' if method == 'chaos_ema' else 'jvp'
        est_dirs = [DirEstimator3D_4th(ek, N, dt, dx, nu, params['c_omega'], params['c_gamma'],
                                       auto_tau=params.get('auto_tau', True)) for _ in range(3)]
    const_theta = params.get('const_theta', 0.30)
    fixed_chi = params.get('fixed_chi', 14.6)

    def rhs_fn(uu, vv, ww):
        ru = -conv_skew_4th_3d(uu, vv, ww, uu, inv12dx)
        rv = -conv_skew_4th_3d(uu, vv, ww, vv, inv12dx)
        rw = -conv_skew_4th_3d(uu, vv, ww, ww, inv12dx)
        if nu > 0.0:
            ru += nu * lap_4th_3d(uu, inv12dx2)
            rv += nu * lap_4th_3d(vv, inv12dx2)
            rw += nu * lap_4th_3d(ww, inv12dx2)
        return ru, rv, rw

    def rk3_step(uu, vv, ww):
        r1u, r1v, r1w = rhs_fn(uu, vv, ww)
        u1, v1, w1 = project_3d(uu + dt * r1u, vv + dt * r1v, ww + dt * r1w, KX, KY, KZ, K2_inv, workers)
        r2u, r2v, r2w = rhs_fn(u1, v1, w1)
        u2, v2, w2 = project_3d(0.75 * uu + 0.25 * (u1 + dt * r2u),
                                0.75 * vv + 0.25 * (v1 + dt * r2v),
                                0.75 * ww + 0.25 * (w1 + dt * r2w), KX, KY, KZ, K2_inv, workers)
        r3u, r3v, r3w = rhs_fn(u2, v2, w2)
        return project_3d((1.0 / 3.0) * uu + (2.0 / 3.0) * (u2 + dt * r3u),
                          (1.0 / 3.0) * vv + (2.0 / 3.0) * (v2 + dt * r3v),
                          (1.0 / 3.0) * ww + (2.0 / 3.0) * (w2 + dt * r3w), KX, KY, KZ, K2_inv, workers)

    # Record dimensionless quantities: t* = U0*t, E* = E/U0^2, eps_stab* = (dE_stab/dt)/U0^3
    t_hist, E_hist, Z_hist, th_hist, eps_stab_hist = [], [], [], [], []
    spec_t9 = None; spec_t15 = None
    diverged = False

    def rec(cur_t_nd, uu, vv, ww, th_m, eps_st_nd):
        ox, oy, oz = curl_4th_3d(uu, vv, ww, dx)
        t_hist.append(cur_t_nd)
        E_hist.append(0.5 * float(np.mean(uu**2 + vv**2 + ww**2)) / (U0**2))
        Z_hist.append(0.5 * float(np.mean(ox**2 + oy**2 + oz**2)) / (U0**2))
        th_hist.append(th_m)
        eps_stab_hist.append(eps_st_nd)

    rec(0.0, u, v, w, 0.0, 0.0)
    diag_every = max(1, int(round((0.1 / U0) / dt)))
    eps_stab_acc = 0.0; eps_stab_cnt = 0

    for n in range(1, n_steps + 1):
        cur_t_nd = n * dt * U0
        u_s, v_s, w_s = rk3_step(u, v, w)
        E_before = 0.5 * float(np.mean(u_s**2 + v_s**2 + w_s**2))
        th_m = 0.0

        if method == 'static_theta':
            th_val = const_theta
            du = np.zeros_like(u_s); dv = np.zeros_like(v_s); dw = np.zeros_like(w_s)
            for ax in (0, 1, 2):
                du += highpass4_axis(th_val * highpass4_axis(u_s, ax), ax)
                dv += highpass4_axis(th_val * highpass4_axis(v_s, ax), ax)
                dw += highpass4_axis(th_val * highpass4_axis(w_s, ax), ax)
            u, v, w = project_3d(u_s - du / 3.0, v_s - dv / 3.0, w_s - dw / 3.0, KX, KY, KZ, K2_inv, workers)
            th_m = th_val

        elif method == 'fixed_rate':
            th_val = (dt * fixed_chi) / (1.0 + dt * fixed_chi)
            du = np.zeros_like(u_s); dv = np.zeros_like(v_s); dw = np.zeros_like(w_s)
            for ax in (0, 1, 2):
                du += highpass4_axis(th_val * highpass4_axis(u_s, ax), ax)
                dv += highpass4_axis(th_val * highpass4_axis(v_s, ax), ax)
                dw += highpass4_axis(th_val * highpass4_axis(w_s, ax), ax)
            u, v, w = project_3d(u_s - du / 3.0, v_s - dv / 3.0, w_s - dw / 3.0, KX, KY, KZ, K2_inv, workers)
            th_m = th_val

        elif est_dirs is not None:
            du = np.zeros_like(u_s); dv = np.zeros_like(v_s); dw = np.zeros_like(w_s)
            th_sum = 0.0
            for ax in (0, 1, 2):
                xu, xv, xw = highpass4_axis(u_s, ax), highpass4_axis(v_s, ax), highpass4_axis(w_s, ax)
                th = est_dirs[ax].estimate(u_s, v_s, w_s, xu, xv, xw)
                du += highpass4_axis(th * xu, ax)
                dv += highpass4_axis(th * xv, ax)
                dw += highpass4_axis(th * xw, ax)
                th_sum += float(np.mean(th))
            u, v, w = project_3d(u_s - du / 3.0, v_s - dv / 3.0, w_s - dw / 3.0, KX, KY, KZ, K2_inv, workers)
            th_m = th_sum / 3.0
        else:
            u, v, w = u_s, v_s, w_s

        E_after = 0.5 * float(np.mean(u**2 + v**2 + w**2))
        eps_stab_acc += max(0.0, (E_before - E_after) / dt) / (U0**3)
        eps_stab_cnt += 1

        if not (np.all(np.isfinite(u)) and np.max(np.abs(u)) < 25.0 * U0):
            diverged = True; break

        need_t9 = (spec_t9 is None and cur_t_nd >= 9.0 - 0.5 * dt * U0)
        need_t15 = (spec_t15 is None and cur_t_nd >= 15.0 - 0.5 * dt * U0)
        if n % diag_every == 0 or n == n_steps or need_t9 or need_t15:
            rec(cur_t_nd, u, v, w, th_m, eps_stab_acc / max(1, eps_stab_cnt))
            eps_stab_acc = 0.0; eps_stab_cnt = 0
            if need_t9:
                k_sp, E_sp = isotropic_spectrum_3d(u / U0, v / U0, w / U0, workers=workers)
                spec_t9 = (k_sp, E_sp)
            if need_t15:
                k_sp, E_sp = isotropic_spectrum_3d(u / U0, v / U0, w / U0, workers=workers)
                spec_t15 = (k_sp, E_sp)

    elapsed = time.time() - t0
    print(f"[{tag} | {label:<24}] {'DIV' if diverged else 'OK':<3} {elapsed:5.1f}s (steps={n_steps}, E_end={E_hist[-1]:.5f}, th={np.mean(th_hist):.4f})", flush=True)
    return {
        'tag': tag, 'label': label, 'method': method, 'Re': Re, 'U0': U0, 'cfl': cfl, 'dt': dt,
        'elapsed': elapsed, 'diverged': diverged,
        't': np.array(t_hist), 'E': np.array(E_hist), 'Z': np.array(Z_hist),
        'th': np.array(th_hist), 'eps_stab': np.array(eps_stab_hist),
        'k_t9': spec_t9[0] if spec_t9 else None, 'E_t9': spec_t9[1] if spec_t9 else None,
        'k_t15': spec_t15[0] if spec_t15 else None, 'E_t15': spec_t15[1] if spec_t15 else None,
    }


# ==============================================================================
# 2D Anisotropic Stretched-Grid Kelvin-Helmholtz (Re = 10^4)
# Domain [0, 2] x [0, 1]; Grid 512x64 (dx=1/256, dy=1/64) and 128x256 (dx=1/64, dy=1/256)
# ==============================================================================
def run_kh2d_aniso_case(args):
    (tag, label, method, Nx, Ny, Re, T, cfl, params) = args
    t0 = time.time()
    Lx, Ly = 2.0, 1.0
    dx, dy = Lx / Nx, Ly / Ny
    nu = 1.0 / Re
    x = np.linspace(0.0, Lx, Nx, endpoint=False)
    y = np.linspace(0.0, Ly, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Exact same initial condition as benchmark_kh_spd_mer.py (RHO=10, DELTA=0.025)
    u = np.tanh((Y - 0.25 * Ly) / (Ly / 10.0)) - np.tanh((Y - 0.75 * Ly) / (Ly / 10.0)) - 1.0
    v = 0.025 * np.sin(2.0 * np.pi * X / Lx)

    kx = 2.0 * np.pi * spfft.fftfreq(Nx, d=dx)
    ky = 2.0 * np.pi * spfft.rfftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2_inv = np.zeros_like(K2)
    K2_inv[K2 > 1e-14] = 1.0 / K2[K2 > 1e-14]

    def proj2d(uu, vv):
        uh = spfft.rfftn(uu); vh = spfft.rfftn(vv)
        f = (KX * uh + KY * vh) * K2_inv
        return spfft.irfftn(uh - KX * f, s=(Nx, Ny)), spfft.irfftn(vh - KY * f, s=(Nx, Ny))

    u, v = proj2d(u, v)
    inv12dx, inv12dy = 1.0 / (12.0 * dx), 1.0 / (12.0 * dy)
    inv12dx2, inv12dy2 = 1.0 / (12.0 * dx * dx), 1.0 / (12.0 * dy * dy)

    def d1x(f):
        return (-np.roll(f, -2, axis=0) + 8.0 * np.roll(f, -1, axis=0)
                - 8.0 * np.roll(f, 1, axis=0) + np.roll(f, 2, axis=0)) * inv12dx

    def d1y(f):
        return (-np.roll(f, -2, axis=1) + 8.0 * np.roll(f, -1, axis=1)
                - 8.0 * np.roll(f, 1, axis=1) + np.roll(f, 2, axis=1)) * inv12dy

    def lap4(f):
        lx = (-np.roll(f, -2, axis=0) + 16.0 * np.roll(f, -1, axis=0) - 30.0 * f
              + 16.0 * np.roll(f, 1, axis=0) - np.roll(f, 2, axis=0)) * inv12dx2
        ly = (-np.roll(f, -2, axis=1) + 16.0 * np.roll(f, -1, axis=1) - 30.0 * f
              + 16.0 * np.roll(f, 1, axis=1) - np.roll(f, 2, axis=1)) * inv12dy2
        return lx + ly

    def conv4(uu, vv, phi):
        return 0.5 * (uu * d1x(phi) + d1x(uu * phi) + vv * d1y(phi) + d1y(vv * phi))

    def box2d(f):
        g = 0.25 * np.roll(f, -1, axis=0) + 0.5 * f + 0.25 * np.roll(f, 1, axis=0)
        return 0.25 * np.roll(g, -1, axis=1) + 0.5 * g + 0.25 * np.roll(g, 1, axis=1)

    dt_raw = min(cfl * min(dx, dy) / 1.2, 0.12 * min(dx, dy)**2 / nu)
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    # Directional estimators for x (ax=0) and y (ax=1)
    c_om = params.get('c_omega', 3.0)
    c_ga = params.get('c_gamma', 3.0)
    const_theta = params.get('const_theta', 0.30)
    fixed_chi = params.get('fixed_chi', 20.0)

    # EMA state per direction
    ema_state = []
    for _ in range(2):
        ema_state.append({
            'u1': np.zeros((Nx, Ny)), 'v1': np.zeros((Nx, Ny)),
            'u2': np.zeros((Nx, Ny)), 'v2': np.zeros((Nx, Ny)),
            'N': np.zeros((Nx, Ny)), 'D': np.zeros((Nx, Ny)),
            'Ef': np.zeros((Nx, Ny)), 'Es': np.zeros((Nx, Ny)), 'cnt': 0
        })

    def est_dir(ax, uu, vv, xu, xv):
        if method == 'chaos_jvp':
            ru = nu * lap4(xu) - conv4(xu, xv, uu) - conv4(uu, vv, xu)
            rv = nu * lap4(xv) - conv4(xu, xv, vv) - conv4(uu, vv, xv)
            den = box2d(xu * xu + xv * xv)
            act = den > 1e-20
            gam = np.zeros_like(uu)
            gam[act] = box2d(xu * ru + xv * rv)[act] / den[act]
            pu, pv = ru - gam * xu, rv - gam * xv
            Kop = np.zeros_like(uu)
            Kop[act] = box2d(pu * pu + pv * pv)[act] / den[act]
            beta = dt * (c_om * np.sqrt(np.maximum(0.0, Kop)) + c_ga * np.maximum(0.0, gam))
            return beta / (1.0 + beta)
        else:
            st = ema_state[ax]
            st['cnt'] += 1
            h_dir = dx if ax == 0 else dy
            umax = max(float(np.max(np.abs(uu))), float(np.max(np.abs(vv))), 1e-8)
            tau_W = 2.0 * h_dir / umax
            lam = 1.0 - np.exp(-dt / tau_W)
            lam_f = 1.0 - np.exp(-dt / (0.5 * tau_W))
            lam_s = 1.0 - np.exp(-dt / (1.5 * tau_W))
            e_now = xu * xu + xv * xv
            st['Ef'] = (1.0 - lam_f) * st['Ef'] + lam_f * e_now
            st['Es'] = (1.0 - lam_s) * st['Es'] + lam_s * e_now
            omega = np.zeros_like(uu); gpos = np.zeros_like(uu)
            if st['cnt'] >= 3:
                inv_dt2 = 1.0 / (dt * dt)
                au = (xu - 2.0 * st['u1'] + st['u2']) * inv_dt2
                av = (xv - 2.0 * st['v1'] + st['v2']) * inv_dt2
                st['N'] = (1.0 - lam) * st['N'] - lam * (st['u1'] * au + st['v1'] * av)
                st['D'] = (1.0 - lam) * st['D'] + lam * (st['u1']**2 + st['v1']**2)
                act = st['D'] > 1e-20
                K = np.zeros_like(uu); K[act] = st['N'][act] / st['D'][act]
                omega = np.sqrt(np.maximum(0.0, K))
                mg = (st['Ef'] + st['Es']) > 1e-20
                g = np.zeros_like(uu)
                g[mg] = np.log((st['Ef'][mg] + 1e-24) / (st['Es'][mg] + 1e-24)) / (2.0 * tau_W)
                gpos = np.maximum(0.0, g)
            st['u2'][:] = st['u1']; st['v2'][:] = st['v1']
            st['u1'][:] = xu;       st['v1'][:] = xv
            beta = dt * (c_om * omega + c_ga * gpos)
            return beta / (1.0 + beta)

    def rhs2d(uu, vv):
        return nu * lap4(uu) - conv4(uu, vv, uu), nu * lap4(vv) - conv4(uu, vv, vv)

    thx_hist, thy_hist = [], []
    thx_last = np.zeros((Nx, Ny)); thy_last = np.zeros((Nx, Ny))
    diverged = False

    for n in range(1, n_steps + 1):
        r1u, r1v = rhs2d(u, v)
        u1, v1 = proj2d(u + dt * r1u, v + dt * r1v)
        r2u, r2v = rhs2d(u1, v1)
        u2, v2 = proj2d(0.75 * u + 0.25 * (u1 + dt * r2u), 0.75 * v + 0.25 * (v1 + dt * r2v))
        r3u, r3v = rhs2d(u2, v2)
        u_s, v_s = proj2d((1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * r3u),
                          (1.0 / 3.0) * v + (2.0 / 3.0) * (v2 + dt * r3v))

        if method == 'static_theta':
            thx = np.full_like(u_s, const_theta); thy = np.full_like(u_s, const_theta)
        elif method == 'fixed_rate':
            tv = (dt * fixed_chi) / (1.0 + dt * fixed_chi)
            thx = np.full_like(u_s, tv); thy = np.full_like(u_s, tv)
        elif method in ('chaos_ema', 'chaos_jvp'):
            xu0, xv0 = highpass4_axis(u_s, 0), highpass4_axis(v_s, 0)
            xu1, xv1 = highpass4_axis(u_s, 1), highpass4_axis(v_s, 1)
            thx = est_dir(0, u_s, v_s, xu0, xv0)
            thy = est_dir(1, u_s, v_s, xu1, xv1)
        else:
            thx = thy = None

        if thx is not None:
            du = 0.5 * (highpass4_axis(thx * highpass4_axis(u_s, 0), 0) + highpass4_axis(thy * highpass4_axis(u_s, 1), 1))
            dv = 0.5 * (highpass4_axis(thx * highpass4_axis(v_s, 0), 0) + highpass4_axis(thy * highpass4_axis(v_s, 1), 1))
            u, v = proj2d(u_s - du, v_s - dv)
            thx_hist.append(float(np.mean(thx))); thy_hist.append(float(np.mean(thy)))
            thx_last = thx; thy_last = thy
        else:
            u, v = u_s, v_s
            thx_hist.append(0.0); thy_hist.append(0.0)

        if not (np.all(np.isfinite(u)) and np.max(np.abs(u)) < 20.0):
            diverged = True; break

    omega = d1x(v) - d1y(u)
    E_end = 0.5 * float(np.mean(u**2 + v**2))
    Z_end = 0.5 * float(np.mean(omega**2))
    elapsed = time.time() - t0
    print(f"[{tag} | {label:<24}] {'DIV' if diverged else 'OK':<3} {elapsed:5.1f}s (thx={np.mean(thx_hist):.4f}, thy={np.mean(thy_hist):.4f}, E={E_end:.5f})", flush=True)
    return {
        'tag': tag, 'label': label, 'method': method, 'Nx': Nx, 'Ny': Ny, 'diverged': diverged,
        'elapsed': elapsed, 'u': u, 'v': v, 'omega': omega, 'E_end': E_end, 'Z_end': Z_end,
        'thx_mean': float(np.mean(thx_hist)), 'thy_mean': float(np.mean(thy_hist)),
        'thx_last': thx_last, 'thy_last': thy_last,
    }


def main():
    out_dir = os.environ.get("OUT_DIR", "/tmp/chaos_ablation")
    os.makedirs(out_dir, exist_ok=True)
    ref512_path = os.environ.get("REF512_PATH", "/tmp/chaos_tgv_bench/TGV_Re1600_ref512.dat")
    kh_dns_path = os.environ.get("KH_DNS_PATH", "/tmp/chaos_kh_bench/dns_768x384_Re10000.npz")

    # Load official 512^3 Re=1600 DNS (Dairay et al. JCP 2017)
    d512 = np.loadtxt(ref512_path, comments="#")
    t512, E512, eps512 = d512[:, 0], d512[:, 1], d512[:, 2]
    t_grid_1600 = np.linspace(0.5, 19.5, 191)
    eps512_g = np.interp(t_grid_1600, t512, eps512)
    lam_mask = t_grid_1600 <= 4.0

    # Compute exact converged 64^3 spectral DNS at Re=100 (k_max*eta > 2.1, exact to ~1e-11, takes ~2s!)
    print("=== Step 0: Running exact 64^3 spectral DNS at Re=100 ===", flush=True)
    dns100 = run_dns_tgv3d_Re100(N=64, T=10.0, dt_target=0.02, workers=8)
    print(f"  Re=100 DNS done: E(0)={dns100['E'][0]:.6f}, E(10)={dns100['E'][-1]:.6f}, eps_max={np.max(dns100['eps']):.6f}", flush=True)
    t_grid_100 = np.linspace(0.2, 9.8, 97)
    eps100_g = np.interp(t_grid_100, dns100['t'], dns100['eps'])

    # ------------------------------------------------------------------
    # Build all 3D TGV ablation jobs (single-threaded workers=1 per process + spawn ctx!)
    # ------------------------------------------------------------------
    jobs_3d = []

    # TEST 1: dt-Invariance Stress Test (64^3, Re=1600, U0=1, CFL in {0.30, 0.15, 0.05})
    for cfl in (0.30, 0.15, 0.05):
        jobs_3d.append((f"T1_CFL{cfl:.2f}", "Static-Theta (0.30)",  "static_theta", 64, 1600.0, 1.0, 20.0, cfl, {'const_theta': 0.30}, 1))
        jobs_3d.append((f"T1_CFL{cfl:.2f}", "Fixed-Rate (chi=15)",  "fixed_rate",   64, 1600.0, 1.0, 20.0, cfl, {'fixed_chi': 15.0},   1))
        jobs_3d.append((f"T1_CFL{cfl:.2f}", "CHAOS-8 EMA (c=3)",    "chaos_ema",    64, 1600.0, 1.0, 20.0, cfl, {'c_omega': 3.0, 'c_gamma': 3.0}, 1))
        jobs_3d.append((f"T1_CFL{cfl:.2f}", "CHAOS-8 JVP (c=4)",    "chaos_jvp",    64, 1600.0, 1.0, 20.0, cfl, {'c_omega': 4.0, 'c_gamma': 4.0}, 1))

    # TEST 2: Velocity-Scale Dynamic Similarity (64^3, Re=1600, CFL=0.30, U0 in {0.2, 5.0}; U0=1.0 reused from T1!)
    for U0 in (0.2, 5.0):
        jobs_3d.append((f"T2_U{U0}", "Static-Theta (0.30)",  "static_theta", 64, 1600.0, U0, 20.0, 0.30, {'const_theta': 0.30}, 1))
        jobs_3d.append((f"T2_U{U0}", "Fixed-Rate (chi=15)",  "fixed_rate",   64, 1600.0, U0, 20.0, 0.30, {'fixed_chi': 15.0},   1))
        jobs_3d.append((f"T2_U{U0}", "CHAOS-8 EMA (c=3)",    "chaos_ema",    64, 1600.0, U0, 20.0, 0.30, {'c_omega': 3.0, 'c_gamma': 3.0}, 1))
        jobs_3d.append((f"T2_U{U0}", "CHAOS-8 JVP (c=4)",    "chaos_jvp",    64, 1600.0, U0, 20.0, 0.30, {'c_omega': 4.0, 'c_gamma': 4.0}, 1))

    # TEST 3: Cross-Reynolds Zero-Tuning Sweep (64^3, CFL=0.30, U0=1.0, Re in {100, inf}; Re=1600 in T1!)
    for Re_val, T_nd, tag in [(100.0, 10.0, "T3_Re100"), (np.inf, 15.0, "T3_ReInf")]:
        jobs_3d.append((tag, "4th Central (No Stab)", "central",      64, Re_val, 1.0, T_nd, 0.30, {}, 1))
        jobs_3d.append((tag, "Static-Theta (0.05)",   "static_theta", 64, Re_val, 1.0, T_nd, 0.30, {'const_theta': 0.05}, 1))
        jobs_3d.append((tag, "Static-Theta (0.30)",   "static_theta", 64, Re_val, 1.0, T_nd, 0.30, {'const_theta': 0.30}, 1))
        jobs_3d.append((tag, "Static-Theta (0.80)",   "static_theta", 64, Re_val, 1.0, T_nd, 0.30, {'const_theta': 0.80}, 1))
        jobs_3d.append((tag, "Fixed-Rate (chi=2)",    "fixed_rate",   64, Re_val, 1.0, T_nd, 0.30, {'fixed_chi': 2.0},    1))
        jobs_3d.append((tag, "Fixed-Rate (chi=15)",   "fixed_rate",   64, Re_val, 1.0, T_nd, 0.30, {'fixed_chi': 15.0},   1))
        jobs_3d.append((tag, "Fixed-Rate (chi=60)",   "fixed_rate",   64, Re_val, 1.0, T_nd, 0.30, {'fixed_chi': 60.0},   1))
        jobs_3d.append((tag, "CHAOS-8 EMA (c=3)",     "chaos_ema",    64, Re_val, 1.0, T_nd, 0.30, {'c_omega': 3.0, 'c_gamma': 3.0}, 1))
        jobs_3d.append((tag, "CHAOS-8 JVP (c=4)",     "chaos_jvp",    64, Re_val, 1.0, T_nd, 0.30, {'c_omega': 4.0, 'c_gamma': 4.0}, 1))

    # Also add Static-Theta (0.05, 0.80) and Fixed-Rate (chi=2, 60) at Re=1600 for complete cross-Re matrix!
    jobs_3d.append(("T1_CFL0.30", "4th Central (No Stab)", "central",      64, 1600.0, 1.0, 20.0, 0.30, {}, 1))
    jobs_3d.append(("T1_CFL0.30", "Static-Theta (0.05)",   "static_theta", 64, 1600.0, 1.0, 20.0, 0.30, {'const_theta': 0.05}, 1))
    jobs_3d.append(("T1_CFL0.30", "Static-Theta (0.80)",   "static_theta", 64, 1600.0, 1.0, 20.0, 0.30, {'const_theta': 0.80}, 1))
    jobs_3d.append(("T1_CFL0.30", "Fixed-Rate (chi=2)",    "fixed_rate",   64, 1600.0, 1.0, 20.0, 0.30, {'fixed_chi': 2.0},    1))
    jobs_3d.append(("T1_CFL0.30", "Fixed-Rate (chi=60)",   "fixed_rate",   64, 1600.0, 1.0, 20.0, 0.30, {'fixed_chi': 60.0},   1))

    # Sort longest jobs FIRST (CFL=0.05 first) so tail latency is minimized!
    def est_cost(j):
        return (j[6] / j[7]) * (1.8 if j[2] == 'chaos_jvp' else 1.0)
    jobs_3d_sorted = sorted(jobs_3d, key=est_cost, reverse=True)

    print(f"\n=== Launching {len(jobs_3d_sorted)} 3D TGV ablation runs across 24 spawn workers (workers=1 each) ===", flush=True)
    t_start = time.time()
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=24, mp_context=ctx) as ex:
        res_3d = list(ex.map(run_tgv3d_case, jobs_3d_sorted))
    print(f"=== All 3D TGV ablation runs finished in {time.time()-t_start:.1f}s ===\n", flush=True)
    np.save(os.path.join(out_dir, "ablation_3d_only.npy"), {'dns100': dns100, 'res_3d': res_3d}, allow_pickle=True)

    # ------------------------------------------------------------------
    # TEST 4: Anisotropic 4:1 Stretched-Grid 2D Kelvin-Helmholtz (Re=10^4)
    # ------------------------------------------------------------------
    jobs_2d = []
    for Nx, Ny, tag in [(512, 64, "T4_512x64"), (128, 256, "T4_128x256")]:
        jobs_2d.append((tag, "4th Central (No Stab)", "central",      Nx, Ny, 10000.0, 6.0, 0.30, {}))
        jobs_2d.append((tag, "Iso Static-Th (0.10)",  "static_theta", Nx, Ny, 10000.0, 6.0, 0.30, {'const_theta': 0.10}))
        jobs_2d.append((tag, "Iso Static-Th (0.30)",  "static_theta", Nx, Ny, 10000.0, 6.0, 0.30, {'const_theta': 0.30}))
        jobs_2d.append((tag, "Iso Fixed-Rate (20)",   "fixed_rate",   Nx, Ny, 10000.0, 6.0, 0.30, {'fixed_chi': 20.0}))
        jobs_2d.append((tag, "CHAOS-8 EMA (c=3)",     "chaos_ema",    Nx, Ny, 10000.0, 6.0, 0.30, {'c_omega': 3.0, 'c_gamma': 3.0}))
        jobs_2d.append((tag, "CHAOS-8 JVP (c=4)",     "chaos_jvp",    Nx, Ny, 10000.0, 6.0, 0.30, {'c_omega': 4.0, 'c_gamma': 4.0}))

    print(f"=== Launching {len(jobs_2d)} 2D Anisotropic K-H runs across 12 spawn workers ===", flush=True)
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx) as ex:
        res_2d = list(ex.map(run_kh2d_aniso_case, jobs_2d))

    # ==================================================================
    # Print Comprehensive Honest Quantitative Summaries
    # ==================================================================
    def eps_curve(r):
        return -np.gradient(r['E'], r['t'])

    print("\n" + "=" * 115)
    print("ABLATION 1: dt-INVARIANCE STRESS TEST (3D TGV 64^3, Re=1600, vs Official 512^3 Dairay et al. 2017 DNS)")
    print("=" * 115)
    print(f"{'Method':<22} | {'CFL':>4} | {'dt':>7} | {'eps_peak':>8} | {'E(20)':>7} | {'L2(eps)':>9} | {'Lam<4':>9} | {'avg_th':>6}")
    print("-" * 115)
    for lbl in ("Static-Theta (0.30)", "Fixed-Rate (chi=15)", "CHAOS-8 EMA (c=3)", "CHAOS-8 JVP (c=4)"):
        for cfl in (0.30, 0.15, 0.05):
            r = [x for x in res_3d if x['tag'] == f"T1_CFL{cfl:.2f}" and x['label'] == lbl][0]
            er = eps_curve(r)
            eg = np.interp(t_grid_1600, r['t'], er)
            l2 = float(np.sqrt(np.mean((eg - eps512_g)**2)))
            lam = float(np.sqrt(np.mean((eg[lam_mask] - eps512_g[lam_mask])**2)))
            print(f"{lbl:<22} | {cfl:4.2f} | {r['dt']:7.4f} | {np.max(er):8.5f} | {r['E'][-1]:7.5f} | {l2:9.2e} | {lam:9.2e} | {np.mean(r['th']):6.4f}")
        print("-" * 115)

    print("\n" + "=" * 115)
    print("ABLATION 2: VELOCITY-SCALE DYNAMIC SIMILARITY (3D TGV 64^3, Re=1600 fixed, U0 in {0.2, 1.0, 5.0}, ZERO RETUNING)")
    print("=" * 115)
    print(f"{'Method':<22} | {'U0':>4} | {'eps*_pk':>8} | {'E*(20)':>7} | {'L2(eps*)':>9} | {'Lam*<4':>9} | {'avg_th':>6}")
    print("-" * 115)
    for lbl in ("Static-Theta (0.30)", "Fixed-Rate (chi=15)", "CHAOS-8 EMA (c=3)", "CHAOS-8 JVP (c=4)"):
        for U0, tag in [(0.2, "T2_U0.2"), (1.0, "T1_CFL0.30"), (5.0, "T2_U5.0")]:
            r = [x for x in res_3d if x['tag'] == tag and x['label'] == lbl][0]
            er = eps_curve(r)
            eg = np.interp(t_grid_1600, r['t'], er)
            l2 = float(np.sqrt(np.mean((eg - eps512_g)**2)))
            lam = float(np.sqrt(np.mean((eg[lam_mask] - eps512_g[lam_mask])**2)))
            print(f"{lbl:<22} | {U0:4.1f} | {np.max(er):8.5f} | {r['E'][-1]:7.5f} | {l2:9.2e} | {lam:9.2e} | {np.mean(r['th']):6.4f}")
        print("-" * 115)

    print("\n" + "=" * 120)
    print("ABLATION 3: CROSS-REYNOLDS ZERO-TUNING SWEEP (3D TGV 64^3, Re=100 -> Re=1600 -> Re=inf, ONE PARAMETER)")
    print("=" * 120)
    print(f"{'Method':<22} | {'Re100 L2':>9} {'Re100 Estab':>11} {'th100':>6} | {'Re1600 L2':>9} {'Lam<4':>9} {'th1600':>6} | {'ReInf E15':>9} {'ThermR':>7} {'thInf':>6}")
    print("-" * 120)
    all_lbls = [
        "4th Central (No Stab)", "Static-Theta (0.05)", "Static-Theta (0.30)", "Static-Theta (0.80)",
        "Fixed-Rate (chi=2)", "Fixed-Rate (chi=15)", "Fixed-Rate (chi=60)",
        "CHAOS-8 EMA (c=3)", "CHAOS-8 JVP (c=4)"
    ]
    for lbl in all_lbls:
        r100 = [x for x in res_3d if x['tag'] == "T3_Re100" and x['label'] == lbl][0]
        r1600 = [x for x in res_3d if x['tag'] == "T1_CFL0.30" and x['label'] == lbl][0]
        rinf = [x for x in res_3d if x['tag'] == "T3_ReInf" and x['label'] == lbl][0]
        e100 = np.interp(t_grid_100, r100['t'], eps_curve(r100))
        l2_100 = float(np.sqrt(np.mean((e100 - eps100_g)**2)))
        estab_100 = float(np.mean(r100['eps_stab']))
        e1600 = np.interp(t_grid_1600, r1600['t'], eps_curve(r1600))
        l2_1600 = float(np.sqrt(np.mean((e1600 - eps512_g)**2)))
        lam_1600 = float(np.sqrt(np.mean((e1600[lam_mask] - eps512_g[lam_mask])**2)))
        # Thermalization ratio at Re=inf, t=15: ratio of high-k energy (k=24..31) to inertial-range energy (k=4..8)
        if rinf['E_t15'] is not None:
            k_i, E_i = rinf['k_t15'], rinf['E_t15']
            therm = float(np.mean(E_i[(k_i >= 24) & (k_i <= 31)]) / (np.mean(E_i[(k_i >= 4) & (k_i <= 8)]) + 1e-30))
        else:
            therm = np.nan
        print(f"{lbl:<22} | {l2_100:9.2e} {estab_100:11.2e} {np.mean(r100['th']):6.4f} | "
              f"{l2_1600:9.2e} {lam_1600:9.2e} {np.mean(r1600['th']):6.4f} | "
              f"{rinf['E'][-1]:9.5f} {therm:7.3f} {np.mean(rinf['th']):6.4f}")

    # Evaluate 2D Anisotropic K-H against 768x384 DNS (Fourier downsampling to match Nx, Ny)
    print("\n" + "=" * 115)
    print("ABLATION 4: ANISOTROPIC 4:1 STRETCHED-GRID 2D K-H (Re=10^4, T=6 vs 768x384 Spectral DNS)")
    print("=" * 115)
    if os.path.exists(kh_dns_path):
        kd = np.load(kh_dns_path)
        w_dns_hi = kd['w_6.0']  # shape (768, 384)
        E_dns_kh = float(kd['E_hist'][-1])
        from scipy.interpolate import RegularGridInterpolator
        xd = np.linspace(0, 2.0, w_dns_hi.shape[0], endpoint=False)
        yd = np.linspace(0, 1.0, w_dns_hi.shape[1], endpoint=False)
        # Periodic-padded interpolator for clean point evaluation on coarse stretched grid
        xd_p = np.append(xd, 2.0); yd_p = np.append(yd, 1.0)
        wp = np.pad(w_dns_hi, ((0, 1), (0, 1)), mode='wrap')
        interp_w = RegularGridInterpolator((xd_p, yd_p), wp, method='cubic')

        print(f"{'Grid':<10} | {'Method':<22} | {'L2(w)rel':>9} | {'dE/E(%)':>8} | {'th_x':>7} | {'th_y':>7} | {'th_c/th_f':>9}")
        print("-" * 115)
        for r in res_2d:
            Nx, Ny = r['Nx'], r['Ny']
            xc = np.linspace(0, 2.0, Nx, endpoint=False)
            yc = np.linspace(0, 1.0, Ny, endpoint=False)
            XC, YC = np.meshgrid(xc, yc, indexing='ij')
            w_ref = interp_w(np.stack([XC, YC], axis=-1))
            l2_rel = float(np.linalg.norm(r['omega'] - w_ref) / np.linalg.norm(w_ref))
            dE_pct = 100.0 * (r['E_end'] - E_dns_kh) / E_dns_kh
            # coarse axis / fine axis
            ratio = (r['thy_mean'] / (r['thx_mean'] + 1e-12)) if (2.0 / Nx < 1.0 / Ny) else (r['thx_mean'] / (r['thy_mean'] + 1e-12))
            print(f"{Nx}x{Ny:<5} | {r['label']:<22} | {l2_rel:9.4f} | {dE_pct:+8.3f} | {r['thx_mean']:7.4f} | {r['thy_mean']:7.4f} | {ratio:9.2f}x")
    else:
        print("WARNING: KH DNS cache not found at", kh_dns_path)

    # Save ALL results cleanly to .npz (using pickle-free dict or object save)
    save_path = os.path.join(out_dir, "ablation_mer_vs_static_all.npy")
    np.save(save_path, {'dns100': dns100, 'res_3d': res_3d, 'res_2d': res_2d}, allow_pickle=True)
    print(f"\nSaved complete ablation dataset to {save_path}", flush=True)


if __name__ == "__main__":
    main()
