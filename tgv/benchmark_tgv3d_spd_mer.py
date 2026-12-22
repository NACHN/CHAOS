import os
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import fft as spfft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Canonical 3D Taylor-Green Vortex (Re=1600, [0, 2*pi]^3, T=20)
#    Reference: Brachet et al. (1983), van Rees et al. (2011), HiOCFD Workshop
# ==============================================================================
L = 2.0 * np.pi
RE = 1600.0
NU = 1.0 / RE
T_END = 20.0


def init_tgv3d(N):
    x = np.linspace(0.0, L, N, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    u = np.sin(X) * np.cos(Y) * np.cos(Z)
    v = -np.cos(X) * np.sin(Y) * np.cos(Z)
    w = np.zeros_like(u)
    return u, v, w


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
    """Exact orthogonal L2 Helmholtz-Hodge projection in 3D Fourier space."""
    s = u.shape
    uh = spfft.rfftn(u, workers=workers)
    vh = spfft.rfftn(v, workers=workers)
    wh = spfft.rfftn(w, workers=workers)
    kdu = KX * uh + KY * vh + KZ * wh
    f = kdu * K2_inv
    uh -= KX * f
    vh -= KY * f
    wh -= KZ * f
    return (spfft.irfftn(uh, s=s, workers=workers),
            spfft.irfftn(vh, s=s, workers=workers),
            spfft.irfftn(wh, s=s, workers=workers))


def isotropic_spectrum_3d(u, v, w, workers=4):
    """3D shell-averaged isotropic kinetic energy spectrum E(k)."""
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
    # Double interior kz modes due to rfftn conjugate symmetry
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


def curl_central_3d(u, v, w, dx):
    inv2 = 0.5 / dx
    dwdy = (np.roll(w, -1, axis=1) - np.roll(w, 1, axis=1)) * inv2
    dvdz = (np.roll(v, -1, axis=2) - np.roll(v, 1, axis=2)) * inv2
    dudz = (np.roll(u, -1, axis=2) - np.roll(u, 1, axis=2)) * inv2
    dwdx = (np.roll(w, -1, axis=0) - np.roll(w, 1, axis=0)) * inv2
    dvdx = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) * inv2
    dudy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) * inv2
    return dwdy - dvdz, dudz - dwdx, dvdx - dudy


# ==============================================================================
# 2. High-Resolution 3D Pseudo-Spectral RK4 Reference DNS (Rotational Form)
# ==============================================================================
def run_dns_tgv3d(N=192, T=20.0, dt_target=0.02, workers=24, cache_path=None):
    if cache_path and os.path.exists(cache_path):
        d = np.load(cache_path)
        print(f"[DNS {N}^3] loaded from cache {cache_path}", flush=True)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    dx, KX, KY, KZ, K2, K2_inv = make_wavenumbers_3d(N)
    u, v, w = init_tgv3d(N)
    uh = spfft.rfftn(u, workers=workers)
    vh = spfft.rfftn(v, workers=workers)
    wh = spfft.rfftn(w, workers=workers)

    # 2/3 Orszag spherical/cubic dealiasing
    kcut = (N / 3.0)
    dealias = ((np.abs(KX) < kcut) & (np.abs(KY) < kcut) & (np.abs(KZ) < kcut)).astype(np.float64)

    n_steps = int(np.ceil(T / dt_target))
    dt = T / n_steps
    E_fac = np.exp(-NU * K2 * dt)
    E2_fac = np.exp(-NU * K2 * (0.5 * dt))
    s = (N, N, N)

    def rhs_rot(u_h, v_h, w_h):
        u_p = spfft.irfftn(u_h, s=s, workers=workers)
        v_p = spfft.irfftn(v_h, s=s, workers=workers)
        w_p = spfft.irfftn(w_h, s=s, workers=workers)

        ox_p = spfft.irfftn(1j * (KY * w_h - KZ * v_h), s=s, workers=workers)
        oy_p = spfft.irfftn(1j * (KZ * u_h - KX * w_h), s=s, workers=workers)
        oz_p = spfft.irfftn(1j * (KX * v_h - KY * u_h), s=s, workers=workers)

        # Lamb vector: u x omega
        lx = v_p * oz_p - w_p * oy_p
        ly = w_p * ox_p - u_p * oz_p
        lz = u_p * oy_p - v_p * ox_p

        lxh = spfft.rfftn(lx, workers=workers) * dealias
        lyh = spfft.rfftn(ly, workers=workers) * dealias
        lzh = spfft.rfftn(lz, workers=workers) * dealias

        # Leray projection onto divergence-free space
        kdl = (KX * lxh + KY * lyh + KZ * lzh) * K2_inv
        lxh -= KX * kdl
        lyh -= KY * kdl
        lzh -= KZ * kdl
        return lxh, lyh, lzh

    t_hist, E_hist, Z_hist = [], [], []
    spec_t9 = None
    spec_t15 = None
    wmag_slice_t9 = None

    def diag(cur_t, u_h, v_h, w_h):
        u_p = spfft.irfftn(u_h, s=s, workers=workers)
        v_p = spfft.irfftn(v_h, s=s, workers=workers)
        w_p = spfft.irfftn(w_h, s=s, workers=workers)
        ox_p = spfft.irfftn(1j * (KY * w_h - KZ * v_h), s=s, workers=workers)
        oy_p = spfft.irfftn(1j * (KZ * u_h - KX * w_h), s=s, workers=workers)
        oz_p = spfft.irfftn(1j * (KX * v_h - KY * u_h), s=s, workers=workers)
        t_hist.append(cur_t)
        E_hist.append(0.5 * float(np.mean(u_p**2 + v_p**2 + w_p**2)))
        Z_hist.append(0.5 * float(np.mean(ox_p**2 + oy_p**2 + oz_p**2)))
        return u_p, v_p, w_p, ox_p, oy_p, oz_p

    diag(0.0, uh, vh, wh)
    diag_every = max(1, int(round(0.1 / dt)))

    for n in range(1, n_steps + 1):
        # Integrating-factor RK4
        k1u, k1v, k1w = rhs_rot(uh, vh, wh)
        k2u, k2v, k2w = rhs_rot(E2_fac * (uh + 0.5 * dt * k1u),
                                E2_fac * (vh + 0.5 * dt * k1v),
                                E2_fac * (wh + 0.5 * dt * k1w))
        k3u, k3v, k3w = rhs_rot(E2_fac * uh + 0.5 * dt * k2u,
                                E2_fac * vh + 0.5 * dt * k2v,
                                E2_fac * wh + 0.5 * dt * k2w)
        k4u, k4v, k4w = rhs_rot(E_fac * uh + dt * E2_fac * k3u,
                                E_fac * vh + dt * E2_fac * k3v,
                                E_fac * wh + dt * E2_fac * k3w)

        uh = E_fac * uh + (dt / 6.0) * (E_fac * k1u + 2.0 * E2_fac * (k2u + k3u) + k4u)
        vh = E_fac * vh + (dt / 6.0) * (E_fac * k1v + 2.0 * E2_fac * (k2v + k3v) + k4v)
        wh = E_fac * wh + (dt / 6.0) * (E_fac * k1w + 2.0 * E2_fac * (k2w + k3w) + k4w)

        cur_t = n * dt
        need_t9 = (spec_t9 is None and cur_t >= 9.0 - 0.5 * dt)
        need_t15 = (spec_t15 is None and cur_t >= 15.0 - 0.5 * dt)
        if n % diag_every == 0 or n == n_steps or need_t9 or need_t15:
            u_p, v_p, w_p, ox_p, oy_p, oz_p = diag(cur_t, uh, vh, wh)
            if need_t9:
                k_sp, E_sp = isotropic_spectrum_3d(u_p, v_p, w_p, workers=workers)
                spec_t9 = (k_sp, E_sp)
                zmid = N // 2
                wmag_slice_t9 = np.sqrt(ox_p[:, :, zmid]**2 + oy_p[:, :, zmid]**2 + oz_p[:, :, zmid]**2).copy()
            if need_t15:
                k_sp, E_sp = isotropic_spectrum_3d(u_p, v_p, w_p, workers=workers)
                spec_t15 = (k_sp, E_sp)
            if n % (diag_every * 20) == 0:
                print(f"[DNS {N}^3] t={cur_t:5.2f} E={E_hist[-1]:.5f} 2nuZ={2*NU*Z_hist[-1]:.5f} ({time.time()-t0:.1f}s)", flush=True)

    elapsed = time.time() - t0
    print(f"[DNS {N}^3] finished in {elapsed:.1f}s!", flush=True)
    out = {
        'N': np.array(N),
        't_hist': np.array(t_hist),
        'E_hist': np.array(E_hist),
        'Z_hist': np.array(Z_hist),
        'k_t9': spec_t9[0], 'E_t9': spec_t9[1],
        'k_t15': spec_t15[0], 'E_t15': spec_t15[1],
        'wmag_slice_t9': wmag_slice_t9,
    }
    if cache_path:
        np.savez_compressed(cache_path, **out)
    return out


# ==============================================================================
# 3. 3D Coarse-Grid Operators & Modern Baselines + Tensor SPD-MER
# ==============================================================================
def d1(f, axis, inv2dx):
    return (np.roll(f, -1, axis=axis) - np.roll(f, 1, axis=axis)) * inv2dx


def lap_3d(f, invdx2):
    return ((np.roll(f, -1, axis=0) + np.roll(f, 1, axis=0)
             + np.roll(f, -1, axis=1) + np.roll(f, 1, axis=1)
             + np.roll(f, -1, axis=2) + np.roll(f, 1, axis=2)
             - 6.0 * f) * invdx2)


def conv_skew_3d(u, v, w, phi, inv2dx):
    return 0.5 * (
        u * d1(phi, 0, inv2dx) + d1(u * phi, 0, inv2dx) +
        v * d1(phi, 1, inv2dx) + d1(v * phi, 1, inv2dx) +
        w * d1(phi, 2, inv2dx) + d1(w * phi, 2, inv2dx)
    )


def highpass_axis(f, axis):
    return -0.25 * (np.roll(f, -1, axis=axis) - 2.0 * f + np.roll(f, 1, axis=axis))


def box_avg_3d(f):
    g = 0.25 * np.roll(f, -1, axis=0) + 0.5 * f + 0.25 * np.roll(f, 1, axis=0)
    g = 0.25 * np.roll(g, -1, axis=1) + 0.5 * g + 0.25 * np.roll(g, 1, axis=1)
    return 0.25 * np.roll(g, -1, axis=2) + 0.5 * g + 0.25 * np.roll(g, 1, axis=2)


def div_nu_grad_3d(f, nu_eff, invdx2):
    out = np.zeros_like(f)
    for ax in (0, 1, 2):
        np_face = 0.5 * (nu_eff + np.roll(nu_eff, -1, axis=ax))
        nm_face = np.roll(np_face, 1, axis=ax)
        out += (np_face * (np.roll(f, -1, axis=ax) - f) - nm_face * (f - np.roll(f, 1, axis=ax))) * invdx2
    return out


def eddy_visc_3d(u, v, w, dx, model, param):
    inv2 = 0.5 / dx
    # Velocity gradient tensor alpha_{i,j} = d(u_j)/d(x_i)
    a11, a12, a13 = d1(u, 0, inv2), d1(v, 0, inv2), d1(w, 0, inv2)
    a21, a22, a23 = d1(u, 1, inv2), d1(v, 1, inv2), d1(w, 1, inv2)
    a31, a32, a33 = d1(u, 2, inv2), d1(v, 2, inv2), d1(w, 2, inv2)

    if model == 'smagorinsky':
        s11, s22, s33 = a11, a22, a33
        s12 = 0.5 * (a12 + a21)
        s13 = 0.5 * (a13 + a31)
        s23 = 0.5 * (a23 + a32)
        Smag = np.sqrt(2.0 * (s11**2 + s22**2 + s33**2 + 2.0 * (s12**2 + s13**2 + s23**2)))
        return (param * dx)**2 * Smag

    elif model == 'vreman':
        # Vreman (2004, PoF 16, 3670)
        b11 = (a11**2 + a21**2 + a31**2) * (dx * dx)
        b22 = (a12**2 + a22**2 + a32**2) * (dx * dx)
        b33 = (a13**2 + a23**2 + a33**2) * (dx * dx)
        b12 = (a11 * a12 + a21 * a22 + a31 * a32) * (dx * dx)
        b13 = (a11 * a13 + a21 * a23 + a31 * a33) * (dx * dx)
        b23 = (a12 * a13 + a22 * a23 + a32 * a33) * (dx * dx)
        B_beta = b11 * b22 - b12**2 + b11 * b33 - b13**2 + b22 * b33 - b23**2
        alpha2 = a11**2 + a12**2 + a13**2 + a21**2 + a22**2 + a23**2 + a31**2 + a32**2 + a33**2
        return param * np.sqrt(np.maximum(0.0, B_beta) / (alpha2 + 1e-16))
    else:
        raise ValueError(model)


def jvp_ns_3d(u, v, w, xu, xv, xw, inv2dx, invdx2):
    ru = NU * lap_3d(xu, invdx2) - conv_skew_3d(xu, xv, xw, u, inv2dx) - conv_skew_3d(u, v, w, xu, inv2dx)
    rv = NU * lap_3d(xv, invdx2) - conv_skew_3d(xu, xv, xw, v, inv2dx) - conv_skew_3d(u, v, w, xv, inv2dx)
    rw = NU * lap_3d(xw, invdx2) - conv_skew_3d(xu, xv, xw, w, inv2dx) - conv_skew_3d(u, v, w, xw, inv2dx)
    return ru, rv, rw


class DirEstimator3D:
    def __init__(self, kind, N, dt, dx, c_omega=2.0, c_gamma=2.0):
        self.kind = kind
        self.dt, self.dx = dt, dx
        self.inv2dx = 0.5 / dx
        self.invdx2 = 1.0 / (dx * dx)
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
            ru, rv, rw = jvp_ns_3d(u, v, w, xu, xv, xw, self.inv2dx, self.invdx2)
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


def run_coarse_tgv3d(args):
    (label, method, N, T, cfl, params, workers) = args
    t0 = time.time()
    dx, KX, KY, KZ, K2, K2_inv = make_wavenumbers_3d(N)
    inv2dx = 0.5 / dx
    invdx2 = 1.0 / (dx * dx)

    u, v, w = init_tgv3d(N)
    mom0 = (float(np.mean(u)), float(np.mean(v)), float(np.mean(w)))

    dt_raw = min(cfl * dx / 1.0, 0.12 * dx * dx / NU)
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    est_dirs = None
    if method in ('spd_mer_ema', 'spd_mer_jvp'):
        ek = 'ema' if method == 'spd_mer_ema' else 'jvp'
        cw = params.get('c_omega', 2.0)
        cg = params.get('c_gamma', 2.0)
        est_dirs = [DirEstimator3D(ek, N, dt, dx, cw, cg) for _ in range(3)]

    const_theta = params.get('const_theta', 0.2)
    les_param = params.get('les_param', 0.17)

    def rhs_fn(uu, vv, ww):
        cu = conv_skew_3d(uu, vv, ww, uu, inv2dx)
        cv = conv_skew_3d(uu, vv, ww, vv, inv2dx)
        cw = conv_skew_3d(uu, vv, ww, ww, inv2dx)
        if method in ('smagorinsky', 'vreman'):
            nu_t = eddy_visc_3d(uu, vv, ww, dx, method, les_param)
            nu_eff = NU + nu_t
            du = div_nu_grad_3d(uu, nu_eff, invdx2)
            dv = div_nu_grad_3d(vv, nu_eff, invdx2)
            dw = div_nu_grad_3d(ww, nu_eff, invdx2)
            return du - cu, dv - cv, dw - cw
        else:
            return (NU * lap_3d(uu, invdx2) - cu,
                    NU * lap_3d(vv, invdx2) - cv,
                    NU * lap_3d(ww, invdx2) - cw)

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
    spec_t9 = None
    spec_t15 = None
    wmag_slice_t9 = None
    max_mom_err = 0.0
    diverged = False
    div_time = None

    def rec(cur_t, uu, vv, ww, th_m):
        ox, oy, oz = curl_central_3d(uu, vv, ww, dx)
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
                du += highpass_axis(const_theta * highpass_axis(u_s, ax), ax)
                dv += highpass_axis(const_theta * highpass_axis(v_s, ax), ax)
                dw += highpass_axis(const_theta * highpass_axis(w_s, ax), ax)
            u, v, w = project_3d(u_s - du / 3.0, v_s - dv / 3.0, w_s - dw / 3.0, KX, KY, KZ, K2_inv, workers)
            th_m = const_theta

        elif est_dirs is not None:
            du = np.zeros_like(u_s); dv = np.zeros_like(v_s); dw = np.zeros_like(w_s)
            th_sum = 0.0
            for ax in (0, 1, 2):
                xu = highpass_axis(u_s, ax)
                xv = highpass_axis(v_s, ax)
                xw = highpass_axis(w_s, ax)
                th = est_dirs[ax].estimate(u_s, v_s, w_s, xu, xv, xw)
                du += highpass_axis(th * xu, ax)
                dv += highpass_axis(th * xv, ax)
                dw += highpass_axis(th * xw, ax)
                th_sum += float(np.mean(th))
            u, v, w = project_3d(u_s - du / 3.0, v_s - dv / 3.0, w_s - dw / 3.0, KX, KY, KZ, K2_inv, workers)
            th_m = th_sum / 3.0
        else:
            u, v, w = u_s, v_s, w_s

        if not (np.all(np.isfinite(u)) and np.max(np.abs(u)) < 20.0):
            diverged = True; div_time = cur_t; break

        need_t9 = (spec_t9 is None and cur_t >= 9.0 - 0.5 * dt)
        need_t15 = (spec_t15 is None and cur_t >= 15.0 - 0.5 * dt)
        if n % diag_every == 0 or n == n_steps or need_t9 or need_t15:
            ox, oy, oz = rec(cur_t, u, v, w, th_m)
            me = max(abs(float(np.mean(u)) - mom0[0]),
                     abs(float(np.mean(v)) - mom0[1]),
                     abs(float(np.mean(w)) - mom0[2]))
            if me > max_mom_err:
                max_mom_err = me
            if need_t9:
                spec_t9 = isotropic_spectrum_3d(u, v, w, workers=workers)
                zmid = N // 2
                wmag_slice_t9 = np.sqrt(ox[:, :, zmid]**2 + oy[:, :, zmid]**2 + oz[:, :, zmid]**2).copy()
            if need_t15:
                spec_t15 = isotropic_spectrum_3d(u, v, w, workers=workers)

    elapsed = time.time() - t0
    print(f"[{label:<20} {N}^3] {'DIV' if diverged else 'OK':<3} in {elapsed:5.1f}s (steps={n_steps}, E_end={E_hist[-1]:.5f}, th={np.mean(th_hist):.3f})", flush=True)
    return {
        'label': label, 'method': method, 'N': N, 'elapsed': elapsed,
        'diverged': diverged, 'div_time': div_time,
        't_hist': np.array(t_hist), 'E_hist': np.array(E_hist),
        'Z_hist': np.array(Z_hist), 'th_hist': np.array(th_hist),
        'k_t9': spec_t9[0] if spec_t9 else None, 'E_t9': spec_t9[1] if spec_t9 else None,
        'k_t15': spec_t15[0] if spec_t15 else None, 'E_t15': spec_t15[1] if spec_t15 else None,
        'wmag_slice_t9': wmag_slice_t9, 'max_mom_err': max_mom_err,
    }


def compute_dissipation(t, E):
    return -np.gradient(E, t)


def run_dns_wrapper(args):
    N, T, dt_t, workers, cpath = args
    return run_dns_tgv3d(N=N, T=T, dt_target=dt_t, workers=workers, cache_path=cpath)


if __name__ == "__main__":
    out_dir = os.environ.get("OUT_DIR", ".")
    os.makedirs(out_dir, exist_ok=True)
    dns_cache = os.path.join(out_dir, "dns_tgv3d_128_Re1600.npz")

    coarse_specs = [
        ("Central (No Stab)",   "central",     {}),
        ("Smagorinsky Cs=0.17", "smagorinsky", {'les_param': 0.17}),
        ("Vreman LES Cv=0.07",  "vreman",      {'les_param': 0.07}),
        ("Const Hyper th=0.20", "const_hyper", {'const_theta': 0.20}),
        ("SPD-MER EMA (c=2)",   "spd_mer_ema", {'c_omega': 2.0, 'c_gamma': 2.0}),
        ("SPD-MER EMA (c=4)",   "spd_mer_ema", {'c_omega': 4.0, 'c_gamma': 4.0}),
        ("SPD-MER JVP (c=4)",   "spd_mer_jvp", {'c_omega': 4.0, 'c_gamma': 4.0}),
        ("SPD-MER JVP (c=8)",   "spd_mer_jvp", {'c_omega': 8.0, 'c_gamma': 8.0}),
    ]
    coarse_jobs = [(lbl, m, 64, T_END, 0.35, p, 4) for lbl, m, p in coarse_specs]

    print("=== Launching 128^3 Spectral DNS + 8 Coarse 64^3 3D TGV Runs in Parallel ===", flush=True)
    with ProcessPoolExecutor(max_workers=len(coarse_jobs) + 1) as ex:
        f_dns = ex.submit(run_dns_wrapper, (128, T_END, 0.025, 16, dns_cache))
        f_coarse = [ex.submit(run_coarse_tgv3d, j) for j in coarse_jobs]
        coarse_res = [f.result() for f in f_coarse]
        dns_res = f_dns.result()

    # Quantitative comparison table
    t_dns = dns_res['t_hist']
    E_dns = dns_res['E_hist']
    eps_dns = compute_dissipation(t_dns, E_dns)
    t_grid = np.linspace(0.5, 19.5, 191)
    eps_dns_g = np.interp(t_grid, t_dns, eps_dns)
    E_dns_g = np.interp(t_grid, t_dns, E_dns)
    lam_mask = t_grid <= 4.0

    print("\n" + "=" * 116)
    print("3D TAYLOR-GREEN VORTEX (Re=1600, T=20): Coarse 64^3 Methods vs 128^3 Spectral DNS")
    print("=" * 116)
    print(f"{'Method':<22} | {'Time(s)':>7} | {'eps_peak':>8} | {'t_peak':>6} | {'E(20)':>7} | {'L2(eps)':>9} | {'LamErr<4':>9} | {'MomErr':>8} | {'avg_th':>6}")
    print("-" * 116)
    pidx_d = int(np.argmax(eps_dns))
    print(f"{'DNS 128^3 (Spectral)':<22} | {'REF':>7} | {eps_dns[pidx_d]:8.5f} | {t_dns[pidx_d]:6.2f} | {E_dns[-1]:7.5f} | {'0.00e+00':>9} | {'0.00e+00':>9} | {'0.0e+00':>8} | {'---':>6}")

    for r in coarse_res:
        eps_r = compute_dissipation(r['t_hist'], r['E_hist'])
        eps_g = np.interp(t_grid, r['t_hist'], eps_r)
        E_g = np.interp(t_grid, r['t_hist'], r['E_hist'])
        l2_eps = float(np.sqrt(np.mean((eps_g - eps_dns_g)**2)))
        lam_err = float(np.sqrt(np.mean((eps_g[lam_mask] - eps_dns_g[lam_mask])**2)))
        pidx = int(np.argmax(eps_r))
        print(f"{r['label']:<22} | {r['elapsed']:7.1f} | {eps_r[pidx]:8.5f} | {r['t_hist'][pidx]:6.2f} | {r['E_hist'][-1]:7.5f} | {l2_eps:9.2e} | {lam_err:9.2e} | {r['max_mom_err']:8.1e} | {np.mean(r['th_hist']):6.4f}")

    # ==========================================================================
    # 4. Publication-Grade 3D TGV Plots
    # ==========================================================================
    by_lbl = {r['label']: r for r in coarse_res}
    styles = [
        ("Central (No Stab)",   'c:',  1.6),
        ("Smagorinsky Cs=0.17", 'g-.', 1.8),
        ("Vreman LES Cv=0.07",  'b--', 1.8),
        ("Const Hyper th=0.20", 'gray', 1.5),
        ("SPD-MER EMA (c=2)",   'm-',  2.2),
        ("SPD-MER EMA (c=4)",   'r--', 1.8),
        ("SPD-MER JVP (c=8)",   'darkorange', 2.0),
    ]

    # Figure 1: Dissipation Rate -dE/dt, Energy E(t), Spectrum @ t=9, Spectrum @ t=15
    fig1, axes = plt.subplots(2, 2, figsize=(15, 10.5), layout='constrained')
    fig1.suptitle("3D Taylor-Green Vortex (Re=1600): Coarse 64^3 Stabilization vs 128^3 Pseudo-Spectral DNS", fontsize=14)

    ax = axes[0, 0]
    ax.plot(t_dns, eps_dns, 'k-', lw=2.8, label='DNS 128^3 (Spectral)')
    for lbl, st, lw in styles:
        r = by_lbl[lbl]
        ax.plot(r['t_hist'], compute_dissipation(r['t_hist'], r['E_hist']), st, lw=lw, label=lbl)
    ax.set_title("(a) Kinetic Energy Dissipation Rate $\\varepsilon(t) = -dE/dt$")
    ax.set_xlabel("Time t"); ax.set_ylabel("$-dE/dt$")
    ax.set_xlim(0, 20); ax.set_ylim(0, 0.016)
    ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

    ax = axes[0, 1]
    ax.plot(t_dns, E_dns, 'k-', lw=2.8, label='DNS 128^3 (Spectral)')
    for lbl, st, lw in styles:
        r = by_lbl[lbl]
        ax.plot(r['t_hist'], r['E_hist'], st, lw=lw, label=lbl)
    ax.set_title("(b) Total Kinetic Energy $E(t)$")
    ax.set_xlabel("Time t"); ax.set_ylabel("$E(t)$")
    ax.set_xlim(0, 20)
    ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

    ax = axes[1, 0]
    ax.loglog(dns_res['k_t9'], dns_res['E_t9'], 'k-', lw=2.8, label='DNS 128^3')
    k_kol = np.array([4.0, 24.0])
    ax.loglog(k_kol, 0.15 * (k_kol / 4.0)**(-5.0 / 3.0) * dns_res['E_t9'][3], 'k:', alpha=0.6, label='$k^{-5/3}$')
    for lbl, st, lw in styles:
        r = by_lbl[lbl]
        ax.loglog(r['k_t9'], r['E_t9'], st, lw=lw, label=lbl)
    ax.set_title("(c) 3D Energy Spectrum $E(k)$ at Peak Dissipation ($t=9$)")
    ax.set_xlabel("Wavenumber $k$"); ax.set_ylabel("$E(k)$")
    ax.set_xlim(1, 42); ax.set_ylim(1e-7, 1e-1)
    ax.legend(fontsize=8); ax.grid(True, which='both', ls='--', alpha=0.5)

    ax = axes[1, 1]
    ax.loglog(dns_res['k_t15'], dns_res['E_t15'], 'k-', lw=2.8, label='DNS 128^3')
    ax.loglog(k_kol, 0.15 * (k_kol / 4.0)**(-5.0 / 3.0) * dns_res['E_t15'][3], 'k:', alpha=0.6, label='$k^{-5/3}$')
    for lbl, st, lw in styles:
        r = by_lbl[lbl]
        ax.loglog(r['k_t15'], r['E_t15'], st, lw=lw, label=lbl)
    ax.set_title("(d) 3D Energy Spectrum $E(k)$ in Developed Turbulence ($t=15$)")
    ax.set_xlabel("Wavenumber $k$"); ax.set_ylabel("$E(k)$")
    ax.set_xlim(1, 42); ax.set_ylim(1e-7, 1e-1)
    ax.legend(fontsize=8); ax.grid(True, which='both', ls='--', alpha=0.5)

    fig1.savefig(os.path.join(out_dir, "tgv3d_diagnostics.png"), dpi=200)

    # Figure 2: Vorticity Magnitude Slice at z=pi, t=9.0
    fig2, axes = plt.subplots(2, 3, figsize=(15, 9.5), layout='constrained')
    fig2.suptitle("3D TGV (Re=1600) Vorticity Magnitude $|\\omega|$ Slice ($z=\\pi, t=9.0$): 128^3 DNS vs 64^3 Coarse", fontsize=14)
    vmax = float(np.percentile(dns_res['wmag_slice_t9'], 99.0))
    panels = [
        ("DNS 128^3 (Spectral Ref)", dns_res['wmag_slice_t9']),
        ("Central 64^3 (No Stab)",   by_lbl["Central (No Stab)"]['wmag_slice_t9']),
        ("Smagorinsky 64^3",         by_lbl["Smagorinsky Cs=0.17"]['wmag_slice_t9']),
        ("Vreman LES 64^3",          by_lbl["Vreman LES Cv=0.07"]['wmag_slice_t9']),
        ("SPD-MER EMA 64^3 (c=4)",   by_lbl["SPD-MER EMA (c=4)"]['wmag_slice_t9']),
        ("SPD-MER JVP 64^3 (c=8)",   by_lbl["SPD-MER JVP (c=8)"]['wmag_slice_t9']),
    ]
    for ax, (title, img) in zip(axes.flat, panels):
        ax.set_title(title, fontsize=11)
        pcm = ax.imshow(img.T, origin='lower', extent=[0, L, 0, L], cmap='inferno', vmin=0, vmax=vmax)
        ax.set_xlabel("x"); ax.set_ylabel("y")
    fig2.colorbar(pcm, ax=axes, shrink=0.8, label="$|\\omega|$")
    fig2.savefig(os.path.join(out_dir, "tgv3d_vorticity_t9.png"), dpi=200)
    print("Saved 3D TGV plots!", flush=True)
