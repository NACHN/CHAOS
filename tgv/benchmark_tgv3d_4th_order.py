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
from benchmark_tgv3d_spd_mer import (
    L, RE, NU, T_END, init_tgv3d, make_wavenumbers_3d, project_3d,
    isotropic_spectrum_3d, compute_dissipation,
)

# ==============================================================================
# 1. Exact 4th-Order Skew-Symmetric Operators & 8th-Order SPD High-Pass H4
# ==============================================================================
def d1_4th(f, axis, inv12dx):
    """4th-order skew-symmetric central 1st derivative: D4^T = -D4."""
    return (-np.roll(f, -2, axis=axis) + 8.0 * np.roll(f, -1, axis=axis)
            - 8.0 * np.roll(f, 1, axis=axis) + np.roll(f, 2, axis=axis)) * inv12dx


def lap_4th_3d(f, inv12dx2):
    """4th-order symmetric negative semi-definite 3D Laplacian."""
    out = np.zeros_like(f)
    for ax in (0, 1, 2):
        out += (-np.roll(f, -2, axis=ax) + 16.0 * np.roll(f, -1, axis=ax)
                - 30.0 * f + 16.0 * np.roll(f, 1, axis=ax) - np.roll(f, 2, axis=ax))
    return out * inv12dx2


def conv_skew_4th_3d(u, v, w, phi, inv12dx):
    """Exact discrete L2 energy-conserving 4th-order split advection."""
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


def highpass2_axis(f, axis):
    return -0.25 * (np.roll(f, -1, axis=axis) - 2.0 * f + np.roll(f, 1, axis=axis))


def highpass4_axis(f, axis):
    """Exact 4th-order high-pass H4 = H2^2:
    H4^T = H4, 1^T H4 = 0, eig(H4) = sin^4(kh/2) in [0, 1].
    Thus H4 * Theta * H4 has O(h^8) hyper-dissipation (preserves exact 4th-order scheme!).
    """
    return (np.roll(f, -2, axis=axis) - 4.0 * np.roll(f, -1, axis=axis)
            + 6.0 * f - 4.0 * np.roll(f, 1, axis=axis) + np.roll(f, 2, axis=axis)) * 0.0625


def box_avg_3d(f):
    g = 0.25 * np.roll(f, -1, axis=0) + 0.5 * f + 0.25 * np.roll(f, 1, axis=0)
    g = 0.25 * np.roll(g, -1, axis=1) + 0.5 * g + 0.25 * np.roll(g, 1, axis=1)
    return 0.25 * np.roll(g, -1, axis=2) + 0.5 * g + 0.25 * np.roll(g, 1, axis=2)


# ==============================================================================
# 2. Modern Top-Tier LES Baselines: Vreman (2004), Sigma (2011), Dynamic Smagorinsky
# ==============================================================================
def div_nu_grad_3d(f, nu_t, invdx2):
    """Conservative variable eddy-viscosity diffusion div(nu_t grad f)."""
    out = np.zeros_like(f)
    for ax in (0, 1, 2):
        np_face = 0.5 * (nu_t + np.roll(nu_t, -1, axis=ax))
        nm_face = np.roll(np_face, 1, axis=ax)
        out += (np_face * (np.roll(f, -1, axis=ax) - f) - nm_face * (f - np.roll(f, 1, axis=ax))) * invdx2
    return out


def compute_vel_grad_4th(u, v, w, dx):
    inv12 = 1.0 / (12.0 * dx)
    # a_ij = d(u_j)/d(x_i)
    a11, a12, a13 = d1_4th(u, 0, inv12), d1_4th(v, 0, inv12), d1_4th(w, 0, inv12)
    a21, a22, a23 = d1_4th(u, 1, inv12), d1_4th(v, 1, inv12), d1_4th(w, 1, inv12)
    a31, a32, a33 = d1_4th(u, 2, inv12), d1_4th(v, 2, inv12), d1_4th(w, 2, inv12)
    return (a11, a12, a13, a21, a22, a23, a31, a32, a33)


def eddy_visc_modern(u, v, w, dx, model):
    a11, a12, a13, a21, a22, a23, a31, a32, a33 = compute_vel_grad_4th(u, v, w, dx)

    if model == 'vreman':
        # Vreman (2004, PoF), Cv = 0.07
        b11 = (a11**2 + a21**2 + a31**2) * (dx * dx)
        b22 = (a12**2 + a22**2 + a32**2) * (dx * dx)
        b33 = (a13**2 + a23**2 + a33**2) * (dx * dx)
        b12 = (a11 * a12 + a21 * a22 + a31 * a32) * (dx * dx)
        b13 = (a11 * a13 + a21 * a23 + a31 * a33) * (dx * dx)
        b23 = (a12 * a13 + a22 * a23 + a32 * a33) * (dx * dx)
        B_beta = b11 * b22 - b12**2 + b11 * b33 - b13**2 + b22 * b33 - b23**2
        alpha2 = a11**2 + a12**2 + a13**2 + a21**2 + a22**2 + a23**2 + a31**2 + a32**2 + a33**2
        return 0.07 * np.sqrt(np.maximum(0.0, B_beta) / (alpha2 + 1e-16))

    elif model == 'sigma':
        # Nicoud et al. (2011, PoF 23, 085106): C_sigma = 1.35
        # G = g^T g (3x3 symmetric PSD); singular values sigma_i = sqrt(eig(G))
        g11 = a11**2 + a21**2 + a31**2
        g22 = a12**2 + a22**2 + a32**2
        g33 = a13**2 + a23**2 + a33**2
        g12 = a11 * a12 + a21 * a22 + a31 * a32
        g13 = a11 * a13 + a21 * a23 + a31 * a33
        g23 = a12 * a13 + a22 * a23 + a32 * a33

        # Fast vectorized analytical eigenvalues of 3x3 symmetric matrix (Smith 1961 / Cardan)
        I1 = g11 + g22 + g33
        p = I1 / 3.0
        q11, q22, q33 = g11 - p, g22 - p, g33 - p
        p2 = q11**2 + q22**2 + q33**2 + 2.0 * (g12**2 + g13**2 + g23**2)
        q_rad = np.sqrt(np.maximum(p2 / 6.0, 1e-30))
        inv_q = 1.0 / q_rad
        b11, b22, b33 = q11 * inv_q, q22 * inv_q, q33 * inv_q
        b12, b13, b23 = g12 * inv_q, g13 * inv_q, g23 * inv_q
        detB = (b11 * (b22 * b33 - b23**2)
                - b12 * (b12 * b33 - b23 * b13)
                + b13 * (b12 * b23 - b22 * b13))
        r = np.clip(0.5 * detB, -1.0, 1.0)
        phi = np.arccos(r) / 3.0
        e1 = p + 2.0 * q_rad * np.cos(phi)
        e3 = p + 2.0 * q_rad * np.cos(phi + 2.0 * np.pi / 3.0)
        e2 = I1 - e1 - e3

        s1 = np.sqrt(np.maximum(e1, 0.0))
        s2 = np.sqrt(np.maximum(e2, 0.0))
        s3 = np.sqrt(np.maximum(e3, 0.0))
        D_sig = s3 * np.maximum(s1 - s2, 0.0) * np.maximum(s2 - s3, 0.0) / (s1 * s1 + 1e-16)
        return (1.35 * dx)**2 * D_sig

    elif model == 'dyn_smag':
        # Germano-Lilly (1991/1992) Dynamic Smagorinsky with volume-averaged Cs^2(t)
        # Test filter = separable 3x3x3 box filter (filter width ratio alpha_f = sqrt(2))
        s11, s22, s33 = a11, a22, a33
        s12 = 0.5 * (a12 + a21)
        s13 = 0.5 * (a13 + a31)
        s23 = 0.5 * (a23 + a32)
        Smag = np.sqrt(2.0 * (s11**2 + s22**2 + s33**2 + 2.0 * (s12**2 + s13**2 + s23**2)))

        uf, vf, wf = box_avg_3d(u), box_avg_3d(v), box_avg_3d(w)
        # Leonard tensor L_ij = <u_i u_j> - <u_i><u_j>
        L11 = box_avg_3d(u * u) - uf * uf
        L22 = box_avg_3d(v * v) - vf * vf
        L33 = box_avg_3d(w * w) - wf * wf
        L12 = box_avg_3d(u * v) - uf * vf
        L13 = box_avg_3d(u * w) - uf * wf
        L23 = box_avg_3d(v * w) - vf * wf
        # Deviatoric part L_ij^d
        trL = (L11 + L22 + L33) / 3.0
        L11 -= trL; L22 -= trL; L33 -= trL

        # Filtered strain tensor
        s11f, s22f, s33f = box_avg_3d(s11), box_avg_3d(s22), box_avg_3d(s33)
        s12f, s13f, s23f = box_avg_3d(s12), box_avg_3d(s13), box_avg_3d(s23)
        Smag_f = np.sqrt(2.0 * (s11f**2 + s22f**2 + s33f**2 + 2.0 * (s12f**2 + s13f**2 + s23f**2)))

        # M_ij = 2 * dx^2 * ( <Smag S_ij> - alpha_f^2 * Smag_f * S_ij_f ), alpha_f^2 = 2.0 for 3-pt box
        af2 = 2.0
        M11 = 2.0 * dx * dx * (box_avg_3d(Smag * s11) - af2 * Smag_f * s11f)
        M22 = 2.0 * dx * dx * (box_avg_3d(Smag * s22) - af2 * Smag_f * s22f)
        M33 = 2.0 * dx * dx * (box_avg_3d(Smag * s33) - af2 * Smag_f * s33f)
        M12 = 2.0 * dx * dx * (box_avg_3d(Smag * s12) - af2 * Smag_f * s12f)
        M13 = 2.0 * dx * dx * (box_avg_3d(Smag * s13) - af2 * Smag_f * s13f)
        M23 = 2.0 * dx * dx * (box_avg_3d(Smag * s23) - af2 * Smag_f * s23f)

        num = np.mean(L11 * M11 + L22 * M22 + L33 * M33 + 2.0 * (L12 * M12 + L13 * M13 + L23 * M23))
        den = np.mean(M11**2 + M22**2 + M33**2 + 2.0 * (M12**2 + M13**2 + M23**2)) + 1e-16
        cs2 = max(0.0, float(num / den))
        return cs2 * (dx * dx) * Smag

    else:
        raise ValueError(model)


def jvp_ns_4th_3d(u, v, w, xu, xv, xw, inv12dx, inv12dx2):
    ru = NU * lap_4th_3d(xu, inv12dx2) - conv_skew_4th_3d(xu, xv, xw, u, inv12dx) - conv_skew_4th_3d(u, v, w, xu, inv12dx)
    rv = NU * lap_4th_3d(xv, inv12dx2) - conv_skew_4th_3d(xu, xv, xw, v, inv12dx) - conv_skew_4th_3d(u, v, w, xv, inv12dx)
    rw = NU * lap_4th_3d(xw, inv12dx2) - conv_skew_4th_3d(xu, xv, xw, w, inv12dx) - conv_skew_4th_3d(u, v, w, xw, inv12dx)
    return ru, rv, rw


class DirEstimator3D_4th:
    def __init__(self, kind, N, dt, dx, c_omega=2.0, c_gamma=2.0):
        self.kind = kind
        self.dt, self.dx = dt, dx
        self.inv12dx = 1.0 / (12.0 * dx)
        self.inv12dx2 = 1.0 / (12.0 * dx * dx)
        self.c_omega, self.c_gamma = c_omega, c_gamma
        self.tau_W = 2.0 * dx / 1.0
        self.lam = 1.0 - np.exp(-dt / self.tau_W)
        self.lam_f = 1.0 - np.exp(-dt / (0.5 * self.tau_W))
        self.lam_s = 1.0 - np.exp(-dt / (1.5 * self.tau_W))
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
            ru, rv, rw = jvp_ns_4th_3d(u, v, w, xu, xv, xw, self.inv12dx, self.inv12dx2)
            den = box_avg_3d(xu * xu + xv * xv + xw * xw)
            active = den > 1e-18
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
            e_now = xu * xu + xv * xv + xw * xw
            self.Ef = (1.0 - self.lam_f) * self.Ef + self.lam_f * e_now
            self.Es = (1.0 - self.lam_s) * self.Es + self.lam_s * e_now
            omega = np.zeros_like(u)
            gpos = np.zeros_like(u)
            if self.cnt >= 3:
                inv_dt2 = 1.0 / (dt * dt)
                au = (xu - 2.0 * self.u1 + self.u2) * inv_dt2
                av = (xv - 2.0 * self.v1 + self.v2) * inv_dt2
                aw = (xw - 2.0 * self.w1 + self.w2) * inv_dt2
                l = self.lam
                self.N_ema = (1.0 - l) * self.N_ema - l * (self.u1 * au + self.v1 * av + self.w1 * aw)
                self.D_ema = (1.0 - l) * self.D_ema + l * (self.u1**2 + self.v1**2 + self.w1**2)
                act = self.D_ema > 1e-18
                K = np.zeros_like(u)
                K[act] = self.N_ema[act] / self.D_ema[act]
                omega = np.sqrt(np.maximum(0.0, K))
                mg = (self.Ef + self.Es) > 1e-18
                g = np.zeros_like(u)
                g[mg] = np.log((self.Ef[mg] + 1e-22) / (self.Es[mg] + 1e-22)) / (2.0 * self.tau_W)
                gpos = np.maximum(0.0, g)

            self.u2[:] = self.u1; self.v2[:] = self.v1; self.w2[:] = self.w1
            self.u1[:] = xu;      self.v1[:] = xv;      self.w1[:] = xw
            beta = dt * (self.c_omega * omega + self.c_gamma * gpos)
            return beta / (1.0 + beta)


def run_4th_tgv3d(args):
    (label, method, N, T, cfl, params, workers) = args
    t0 = time.time()
    dx, KX, KY, KZ, K2, K2_inv = make_wavenumbers_3d(N)
    inv12dx = 1.0 / (12.0 * dx)
    inv12dx2 = 1.0 / (12.0 * dx * dx)
    invdx2 = 1.0 / (dx * dx)

    u, v, w = init_tgv3d(N)
    dt_raw = min(cfl * dx / 1.0, 0.1 * dx * dx / NU)
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    est_dirs = None
    hp_order = params.get('hp_order', 4)
    hp_fn = highpass4_axis if hp_order == 4 else highpass2_axis
    if method in ('spd_mer_ema', 'spd_mer_jvp'):
        ek = 'ema' if method == 'spd_mer_ema' else 'jvp'
        est_dirs = [DirEstimator3D_4th(ek, N, dt, dx, params['c_omega'], params['c_gamma']) for _ in range(3)]

    const_theta = params.get('const_theta', 0.25)

    def rhs_fn(uu, vv, ww):
        cu = conv_skew_4th_3d(uu, vv, ww, uu, inv12dx)
        cv = conv_skew_4th_3d(uu, vv, ww, vv, inv12dx)
        cw = conv_skew_4th_3d(uu, vv, ww, ww, inv12dx)
        ru = NU * lap_4th_3d(uu, inv12dx2) - cu
        rv = NU * lap_4th_3d(vv, inv12dx2) - cv
        rw = NU * lap_4th_3d(ww, inv12dx2) - cw
        if method in ('vreman', 'sigma', 'dyn_smag'):
            nu_t = eddy_visc_modern(uu, vv, ww, dx, method)
            ru += div_nu_grad_3d(uu, nu_t, invdx2)
            rv += div_nu_grad_3d(vv, nu_t, invdx2)
            rw += div_nu_grad_3d(ww, nu_t, invdx2)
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

    t_hist, E_hist, Z_hist, th_hist = [], [], [], []
    spec_t9 = None; spec_t15 = None; wmag_t9 = None
    diverged = False

    def rec(cur_t, uu, vv, ww, th_m):
        ox, oy, oz = curl_4th_3d(uu, vv, ww, dx)
        t_hist.append(cur_t)
        E_hist.append(0.5 * float(np.mean(uu**2 + vv**2 + ww**2)))
        Z_hist.append(0.5 * float(np.mean(ox**2 + oy**2 + oz**2)))
        th_hist.append(th_m)
        return ox, oy, oz

    rec(0.0, u, v, w, 0.0)
    diag_every = max(1, int(round(0.1 / dt)))

    for n in range(1, n_steps + 1):
        cur_t = n * dt
        u_s, v_s, w_s = rk3_step(u, v, w)
        th_m = 0.0

        if method == 'const_hyper':
            du = np.zeros_like(u_s); dv = np.zeros_like(v_s); dw = np.zeros_like(w_s)
            for ax in (0, 1, 2):
                du += hp_fn(const_theta * hp_fn(u_s, ax), ax)
                dv += hp_fn(const_theta * hp_fn(v_s, ax), ax)
                dw += hp_fn(const_theta * hp_fn(w_s, ax), ax)
            u, v, w = project_3d(u_s - du / 3.0, v_s - dv / 3.0, w_s - dw / 3.0, KX, KY, KZ, K2_inv, workers)
            th_m = const_theta

        elif est_dirs is not None:
            du = np.zeros_like(u_s); dv = np.zeros_like(v_s); dw = np.zeros_like(w_s)
            th_sum = 0.0
            for ax in (0, 1, 2):
                xu, xv, xw = hp_fn(u_s, ax), hp_fn(v_s, ax), hp_fn(w_s, ax)
                th = est_dirs[ax].estimate(u_s, v_s, w_s, xu, xv, xw)
                du += hp_fn(th * xu, ax)
                dv += hp_fn(th * xv, ax)
                dw += hp_fn(th * xw, ax)
                th_sum += float(np.mean(th))
            u, v, w = project_3d(u_s - du / 3.0, v_s - dv / 3.0, w_s - dw / 3.0, KX, KY, KZ, K2_inv, workers)
            th_m = th_sum / 3.0
        else:
            u, v, w = u_s, v_s, w_s

        if not (np.all(np.isfinite(u)) and np.max(np.abs(u)) < 20.0):
            diverged = True; break

        need_t9 = (spec_t9 is None and cur_t >= 9.0 - 0.5 * dt)
        need_t15 = (spec_t15 is None and cur_t >= 15.0 - 0.5 * dt)
        if n % diag_every == 0 or n == n_steps or need_t9 or need_t15:
            ox, oy, oz = rec(cur_t, u, v, w, th_m)
            if need_t9:
                spec_t9 = isotropic_spectrum_3d(u, v, w, workers=workers)
                zmid = N // 2
                wmag_t9 = np.sqrt(ox[:, :, zmid]**2 + oy[:, :, zmid]**2 + oz[:, :, zmid]**2).copy()
            if need_t15:
                spec_t15 = isotropic_spectrum_3d(u, v, w, workers=workers)

    elapsed = time.time() - t0
    print(f"[{label:<24} 64^3] {'DIV' if diverged else 'OK':<3} in {elapsed:5.1f}s (E_end={E_hist[-1]:.5f}, th={np.mean(th_hist):.3f})", flush=True)
    return {
        'label': label, 'elapsed': elapsed, 'diverged': diverged,
        't_hist': np.array(t_hist), 'E_hist': np.array(E_hist),
        'Z_hist': np.array(Z_hist), 'th_hist': np.array(th_hist),
        'k_t9': spec_t9[0] if spec_t9 else None, 'E_t9': spec_t9[1] if spec_t9 else None,
        'k_t15': spec_t15[0] if spec_t15 else None, 'E_t15': spec_t15[1] if spec_t15 else None,
        'wmag_t9': wmag_t9,
    }


if __name__ == "__main__":
    out_dir = os.environ.get("OUT_DIR", ".")
    d = np.load(os.path.join(out_dir, "dns_tgv3d_128_Re1600.npz"))
    dns_res = {k: d[k] for k in d.files}
    print("Loaded cached 128^3 3D TGV DNS!", flush=True)

    specs = [
        ("4th Central (No Stab)",    "central",     {}),
        ("4th + Dyn Smagorinsky",    "dyn_smag",    {}),
        ("4th + Sigma LES",          "sigma",       {}),
        ("4th + Vreman LES",         "vreman",      {}),
        ("4th + Const Hyper8 0.3",   "const_hyper", {'const_theta': 0.30, 'hp_order': 4}),
        ("4th + SPD-MER8 EMA (c=3)", "spd_mer_ema", {'c_omega': 3.0, 'c_gamma': 3.0, 'hp_order': 4}),
        ("4th + SPD-MER8 EMA (c=6)", "spd_mer_ema", {'c_omega': 6.0, 'c_gamma': 6.0, 'hp_order': 4}),
        ("4th + SPD-MER8 JVP (c=4)", "spd_mer_jvp", {'c_omega': 4.0, 'c_gamma': 4.0, 'hp_order': 4}),
    ]
    jobs = [(lbl, m, 64, T_END, 0.30, p, 4) for lbl, m, p in specs]

    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        results = list(ex.map(run_4th_tgv3d, jobs))

    t_dns, E_dns = dns_res['t_hist'], dns_res['E_hist']
    eps_dns = compute_dissipation(t_dns, E_dns)
    t_grid = np.linspace(0.5, 19.5, 191)
    eps_dns_g = np.interp(t_grid, t_dns, eps_dns)
    lam_mask = t_grid <= 4.0

    print("\n" + "=" * 112)
    print("4TH-ORDER 3D TGV (Re=1600, 64^3): SPD-MER8 (8th-order hyper-relaxation) vs Modern Top-Tier LES")
    print("=" * 112)
    print(f"{'Method (4th-Order Base)':<26} | {'Time(s)':>7} | {'eps_peak':>8} | {'t_peak':>6} | {'E(20)':>7} | {'L2(eps)':>9} | {'LamErr<4':>9} | {'avg_th':>6}")
    print("-" * 112)
    pidx_d = int(np.argmax(eps_dns))
    print(f"{'DNS 128^3 (Spectral)':<26} | {'REF':>7} | {eps_dns[pidx_d]:8.5f} | {t_dns[pidx_d]:6.2f} | {E_dns[-1]:7.5f} | {'0.00e+00':>9} | {'0.00e+00':>9} | {'---':>6}")
    for r in results:
        eps_r = compute_dissipation(r['t_hist'], r['E_hist'])
        eps_g = np.interp(t_grid, r['t_hist'], eps_r)
        l2_eps = float(np.sqrt(np.mean((eps_g - eps_dns_g)**2)))
        lam_err = float(np.sqrt(np.mean((eps_g[lam_mask] - eps_dns_g[lam_mask])**2)))
        pidx = int(np.argmax(eps_r))
        print(f"{r['label']:<26} | {r['elapsed']:7.1f} | {eps_r[pidx]:8.5f} | {r['t_hist'][pidx]:6.2f} | {r['E_hist'][-1]:7.5f} | {l2_eps:9.2e} | {lam_err:9.2e} | {np.mean(r['th_hist']):6.4f}")

    # Plot 4th-order diagnostics
    by_lbl = {r['label']: r for r in results}
    styles = [
        ("4th Central (No Stab)",    'c:',  1.5),
        ("4th + Dyn Smagorinsky",    'g-.', 1.8),
        ("4th + Sigma LES",          'b--', 1.8),
        ("4th + Vreman LES",         'tab:brown', 1.6),
        ("4th + Const Hyper8 0.3",   'gray', 1.5),
        ("4th + SPD-MER8 EMA (c=3)", 'm-',  2.3),
        ("4th + SPD-MER8 EMA (c=6)", 'r--', 1.8),
        ("4th + SPD-MER8 JVP (c=4)", 'darkorange', 2.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), layout='constrained')
    fig.suptitle("4th-Order 3D Taylor-Green Vortex (Re=1600, 64^3): SPD-MER8 vs Dynamic Smagorinsky / Sigma / Vreman", fontsize=14)

    ax = axes[0, 0]
    ax.plot(t_dns, eps_dns, 'k-', lw=2.8, label='DNS 128^3 (Spectral)')
    for lbl, st, lw in styles:
        r = by_lbl[lbl]
        ax.plot(r['t_hist'], compute_dissipation(r['t_hist'], r['E_hist']), st, lw=lw, label=lbl)
    ax.set_title("(a) Kinetic Energy Dissipation Rate $\\varepsilon(t) = -dE/dt$")
    ax.set_xlabel("Time t"); ax.set_ylabel("$-dE/dt$")
    ax.set_xlim(0, 20); ax.set_ylim(0, 0.016)
    ax.legend(fontsize=8); ax.grid(True, ls='--', alpha=0.5)

    ax = axes[0, 1]
    ax.plot(t_dns, E_dns, 'k-', lw=2.8, label='DNS 128^3 (Spectral)')
    for lbl, st, lw in styles:
        r = by_lbl[lbl]
        ax.plot(r['t_hist'], r['E_hist'], st, lw=lw, label=lbl)
    ax.set_title("(b) Total Kinetic Energy $E(t)$")
    ax.set_xlabel("Time t"); ax.set_ylabel("$E(t)$")
    ax.set_xlim(0, 20)
    ax.legend(fontsize=8); ax.grid(True, ls='--', alpha=0.5)

    k_kol = np.array([4.0, 24.0])
    for ax, tk, Ek, title in [
        (axes[1, 0], 'k_t9', 'E_t9', "(c) 3D Energy Spectrum $E(k)$ at Peak ($t=9$)"),
        (axes[1, 1], 'k_t15', 'E_t15', "(d) 3D Energy Spectrum $E(k)$ Developed ($t=15$)"),
    ]:
        ax.loglog(dns_res[tk], dns_res[Ek], 'k-', lw=2.8, label='DNS 128^3')
        ax.loglog(k_kol, 0.15 * (k_kol / 4.0)**(-5.0 / 3.0) * dns_res[Ek][3], 'k:', alpha=0.6, label='$k^{-5/3}$')
        for lbl, st, lw in styles:
            r = by_lbl[lbl]
            ax.loglog(r[tk], r[Ek], st, lw=lw, label=lbl)
        ax.set_title(title); ax.set_xlabel("Wavenumber $k$"); ax.set_ylabel("$E(k)$")
        ax.set_xlim(1, 42); ax.set_ylim(1e-7, 1e-1)
        ax.legend(fontsize=8); ax.grid(True, which='both', ls='--', alpha=0.5)

    fig.savefig(os.path.join(out_dir, "tgv3d_4th_order_diagnostics.png"), dpi=200)
    print("Saved 4th-order 3D TGV plot!", flush=True)
