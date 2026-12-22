import os
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import fft as spfft
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Shared K-H Problem Definition
# ==============================================================================
LX, LY = 2.0, 1.0
U0 = 1.0
RHO = 10.0
DELTA = 0.025


def init_kh(Nx, Ny):
    x = np.linspace(0.0, LX, Nx, endpoint=False)
    y = np.linspace(0.0, LY, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u = (U0 * np.tanh((Y - 0.25 * LY) / (LY / RHO))
         - U0 * np.tanh((Y - 0.75 * LY) / (LY / RHO)) - U0)
    v = DELTA * U0 * np.sin(2.0 * np.pi * X / LX)
    return X, Y, u, v


def make_wavenumbers(Nx, Ny):
    dx, dy = LX / Nx, LY / Ny
    kx = 2.0 * np.pi * spfft.fftfreq(Nx, d=dx)
    ky = 2.0 * np.pi * spfft.rfftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2_inv = np.zeros_like(K2)
    K2_inv[K2 > 1e-14] = 1.0 / K2[K2 > 1e-14]
    return dx, dy, KX, KY, K2, K2_inv


def project_spectral(u, v, KX, KY, K2_inv, workers=1):
    """Exact orthogonal L2 Helmholtz-Hodge projection in Fourier space:
    u_hat <- u_hat - k * (k . u_hat) / |k|^2.
    Preserves mean (k=0), P^2 = P, P^T = P, commutes with constant-coeff H_x, H_y.
    """
    shape = u.shape
    uh = spfft.rfft2(u, workers=workers)
    vh = spfft.rfft2(v, workers=workers)
    k_dot_u = KX * uh + KY * vh
    uh = uh - KX * (k_dot_u * K2_inv)
    vh = vh - KY * (k_dot_u * K2_inv)
    u_p = spfft.irfft2(uh, s=shape, workers=workers)
    v_p = spfft.irfft2(vh, s=shape, workers=workers)
    return u_p, v_p


def vorticity_spectral(u, v, KX, KY, workers=1):
    uh = spfft.rfft2(u, workers=workers)
    vh = spfft.rfft2(v, workers=workers)
    wh = 1j * (KX * vh - KY * uh)
    return spfft.irfft2(wh, s=u.shape, workers=workers)


def vorticity_central(u, v, dx, dy):
    dvdx = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) / (2.0 * dx)
    dudy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2.0 * dy)
    return dvdx - dudy


def downsample_spectral(field_hi, Nx_lo, Ny_lo):
    """Truncate Fourier modes of high-res periodic field onto (Nx_lo, Ny_lo) grid."""
    Nx_hi, Ny_hi = field_hi.shape
    fh = spfft.rfft2(field_hi)
    fh_lo = np.zeros((Nx_lo, Ny_lo // 2 + 1), dtype=fh.dtype)
    hx = Nx_lo // 2
    hy = Ny_lo // 2 + 1
    fh_lo[:hx, :hy] = fh[:hx, :hy]
    fh_lo[-hx:, :hy] = fh[-hx:, :hy]
    scale = (Nx_lo * Ny_lo) / (Nx_hi * Ny_hi)
    return spfft.irfft2(fh_lo * scale, s=(Nx_lo, Ny_lo))


def isotropic_energy_spectrum(u, v):
    """Compute 2D isotropic kinetic energy spectrum E(k) in physical wavenumber shells."""
    Nx, Ny = u.shape
    dx, dy = LX / Nx, LY / Ny
    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K = np.sqrt(KX**2 + KY**2)

    uh = np.fft.fft2(u) / (Nx * Ny)
    vh = np.fft.fft2(v) / (Nx * Ny)
    E2d = 0.5 * (np.abs(uh)**2 + np.abs(vh)**2)

    dk = 2.0 * np.pi / LY  # fundamental shell width in y (2*pi)
    k_max = min(np.pi / dx, np.pi / dy)
    nbins = int(k_max / dk)
    k_bins = np.arange(1, nbins + 1) * dk
    E_spec = np.zeros(nbins)
    idx = np.floor(K / dk + 0.5).astype(int) - 1
    valid = (idx >= 0) & (idx < nbins)
    np.add.at(E_spec, idx[valid], E2d[valid])
    return k_bins / (2.0 * np.pi), E_spec  # return integer mode number k/(2*pi)


# ==============================================================================
# 2. High-Resolution Pseudo-Spectral RK4 DNS (Vorticity-Streamfunction)
# ==============================================================================
def run_dns_spectral(Nx=1024, Ny=512, Re=10000.0, T=6.0, cfl=0.35,
                     snapshot_times=(2.0, 4.0, 6.0), workers=16):
    t0 = time.time()
    nu = U0 * LY / Re
    dx, dy, KX, KY, K2, K2_inv = make_wavenumbers(Nx, Ny)
    _, _, u0, v0 = init_kh(Nx, Ny)
    u_mean0 = float(np.mean(u0))
    v_mean0 = float(np.mean(v0))

    # 2/3 dealiasing mask (Orszag)
    kx_max = np.max(np.abs(KX))
    ky_max = np.max(np.abs(KY))
    dealias = ((np.abs(KX) < (2.0 / 3.0) * kx_max) &
               (np.abs(KY) < (2.0 / 3.0) * ky_max)).astype(np.float64)

    # Initial vorticity in Fourier space
    uh0 = spfft.rfft2(u0, workers=workers)
    vh0 = spfft.rfft2(v0, workers=workers)
    wh = 1j * (KX * vh0 - KY * uh0) * dealias

    dt_raw = cfl * min(dx, dy) / 1.5
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    E = np.exp(-nu * K2 * dt)
    E2 = np.exp(-nu * K2 * (0.5 * dt))

    def vel_from_wh(w_hat):
        # streamfunction psi: -lap(psi) = omega => K2 * psi_hat = w_hat
        psi_hat = w_hat * K2_inv
        u_hat = 1j * KY * psi_hat
        v_hat = -1j * KX * psi_hat
        u_f = spfft.irfft2(u_hat, s=(Nx, Ny), workers=workers) + u_mean0
        v_f = spfft.irfft2(v_hat, s=(Nx, Ny), workers=workers) + v_mean0
        return u_f, v_f

    def nonlin(w_hat):
        u_f, v_f = vel_from_wh(w_hat)
        wx = spfft.irfft2(1j * KX * w_hat, s=(Nx, Ny), workers=workers)
        wy = spfft.irfft2(1j * KY * w_hat, s=(Nx, Ny), workers=workers)
        adv = -(u_f * wx + v_f * wy)
        return spfft.rfft2(adv, workers=workers) * dealias

    targets = sorted(set(snapshot_times))
    snaps = {}
    t_hist, E_hist, Z_hist = [], [], []

    def record_diag(cur_t, w_hat):
        u_f, v_f = vel_from_wh(w_hat)
        w_f = spfft.irfft2(w_hat, s=(Nx, Ny), workers=workers)
        t_hist.append(cur_t)
        E_hist.append(0.5 * float(np.mean(u_f**2 + v_f**2)))
        Z_hist.append(0.5 * float(np.mean(w_f**2)))

    record_diag(0.0, wh)
    diag_every = max(1, n_steps // 120)
    sidx = 0

    for n in range(1, n_steps + 1):
        k1 = nonlin(wh)
        k2 = nonlin(E2 * (wh + 0.5 * dt * k1))
        k3 = nonlin(E2 * wh + 0.5 * dt * k2)
        k4 = nonlin(E * wh + dt * E2 * k3)
        wh = E * wh + (dt / 6.0) * (E * k1 + 2.0 * E2 * (k2 + k3) + k4)

        cur_t = n * dt
        if n % diag_every == 0 or n == n_steps:
            record_diag(cur_t, wh)
        while sidx < len(targets) and cur_t >= targets[sidx] - 0.5 * dt:
            u_f, v_f = vel_from_wh(wh)
            w_f = spfft.irfft2(wh, s=(Nx, Ny), workers=workers)
            snaps[targets[sidx]] = (u_f.copy(), v_f.copy(), w_f.copy())
            sidx += 1

    elapsed = time.time() - t0
    print(f"[DNS {Nx}x{Ny}, Re={Re:.0f}] done in {elapsed:.1f}s ({n_steps} steps, dt={dt:.2e})", flush=True)
    return {
        'Nx': Nx, 'Ny': Ny, 'Re': Re, 'dt': dt, 'elapsed': elapsed,
        'snaps': snaps, 't_hist': np.array(t_hist),
        'E_hist': np.array(E_hist), 'Z_hist': np.array(Z_hist),
    }


# ==============================================================================
# 3. Coarse-Grid 2D Incompressible NS Solvers
# ==============================================================================
def gradx_c(f, dx):
    return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2.0 * dx)


def grady_c(f, dy):
    return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2.0 * dy)


def lap_c(f, dx, dy):
    return ((np.roll(f, -1, axis=0) - 2.0 * f + np.roll(f, 1, axis=0)) / (dx * dx) +
            (np.roll(f, -1, axis=1) - 2.0 * f + np.roll(f, 1, axis=1)) / (dy * dy))


def conv_skew(u, v, phi, dx, dy):
    """Energy-conserving skew-symmetric advection 0.5*(u*d_x phi + d_x(u*phi) + ...)."""
    return 0.5 * (
        u * gradx_c(phi, dx) + gradx_c(u * phi, dx) +
        v * grady_c(phi, dy) + grady_c(v * phi, dy)
    )


def highpass_x(f):
    return -0.25 * (np.roll(f, -1, axis=0) - 2.0 * f + np.roll(f, 1, axis=0))


def highpass_y(f):
    return -0.25 * (np.roll(f, -1, axis=1) - 2.0 * f + np.roll(f, 1, axis=1))


def smagorinsky_visc(u, v, dx, dy, nu, Cs=0.17):
    """Conservative variable-viscosity Smagorinsky diffusion term div((nu + nu_t) grad u)."""
    dudx = gradx_c(u, dx)
    dudy = grady_c(u, dy)
    dvdx = gradx_c(v, dx)
    dvdy = grady_c(v, dy)
    S11, S22 = dudx, dvdy
    S12 = 0.5 * (dudy + dvdx)
    S_mag = np.sqrt(2.0 * (S11**2 + S22**2 + 2.0 * S12**2))
    Delta = np.sqrt(dx * dy)
    nu_eff = nu + (Cs * Delta)**2 * S_mag

    def div_nu_grad(f):
        # Face-centered conservative flux: (nu_{i+1/2}(f_{i+1}-f_i) - nu_{i-1/2}(f_i-f_{i-1}))/dx^2
        nx_p = 0.5 * (nu_eff + np.roll(nu_eff, -1, axis=0))
        nx_m = np.roll(nx_p, 1, axis=0)
        ny_p = 0.5 * (nu_eff + np.roll(nu_eff, -1, axis=1))
        ny_m = np.roll(ny_p, 1, axis=1)
        fx = (nx_p * (np.roll(f, -1, axis=0) - f) - nx_m * (f - np.roll(f, 1, axis=0))) / (dx * dx)
        fy = (ny_p * (np.roll(f, -1, axis=1) - f) - ny_m * (f - np.roll(f, 1, axis=1))) / (dy * dy)
        return fx + fy

    return div_nu_grad(u), div_nu_grad(v)


def run_coarse_solver(args):
    (label, method, Nx, Ny, Re, T, cfl, snapshot_times, params) = args
    t0 = time.time()
    nu = U0 * LY / Re
    dx, dy, KX, KY, K2, K2_inv = make_wavenumbers(Nx, Ny)
    _, _, u, v = init_kh(Nx, Ny)
    u, v = project_spectral(u, v, KX, KY, K2_inv)
    mom_u0, mom_v0 = float(np.mean(u)), float(np.mean(v))

    # Stability-appropriate dt
    dt_adv = cfl * min(dx, dy) / U0
    dt_visc = 0.2 * min(dx, dy)**2 / max(nu, 1e-12)
    dt_raw = min(dt_adv, dt_visc)
    if method == 'smagorinsky_rk3':
        dt_raw = min(dt_raw, 0.15 * min(dx, dy) / U0)
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    # Original CHAOS state (exact kh.py parameters)
    orig_alpha = params.get('orig_alpha', 2.5)
    orig_sigma = params.get('orig_sigma', 0.4)
    orig_W = params.get('orig_W', 20)
    orig_warmup = int(0.1 / dt)
    orig_thresh = 1e-7
    if method == 'orig_chaos_fe':
        xi_u_orig = np.zeros((orig_W, Nx, Ny))
        xi_v_orig = np.zeros((orig_W, Nx, Ny))

    # Tensor SPD-MER state (physical window ~ 2*dx/U0, independent of dt)
    c_omega = params.get('c_omega', 2.0)
    c_gamma = params.get('c_gamma', 2.0)
    const_theta = params.get('const_theta', 0.25)
    Cs = params.get('Cs', 0.17)

    W_spd = max(6, int(round((2.0 * min(dx, dy) / U0) / dt)))
    W_spd = min(W_spd, 40)
    if W_spd % 2 == 1:
        W_spd += 1
    if method == 'tensor_spd_mer_rk3':
        # Directional high-pass histories (xi_x = H_x u, xi_y = H_y u)
        hx_u_hist = np.zeros((W_spd, Nx, Ny))
        hx_v_hist = np.zeros((W_spd, Nx, Ny))
        hy_u_hist = np.zeros((W_spd, Nx, Ny))
        hy_v_hist = np.zeros((W_spd, Nx, Ny))
        spd_cnt = 0

    def rhs_phys_skew(uu, vv):
        ru = nu * lap_c(uu, dx, dy) - conv_skew(uu, vv, uu, dx, dy)
        rv = nu * lap_c(vv, dx, dy) - conv_skew(uu, vv, vv, dx, dy)
        return ru, rv

    def rhs_phys_smag(uu, vv):
        du, dv = smagorinsky_visc(uu, vv, dx, dy, nu, Cs=Cs)
        ru = du - conv_skew(uu, vv, uu, dx, dy)
        rv = dv - conv_skew(uu, vv, vv, dx, dy)
        return ru, rv

    def rk3_ns_step(uu, vv, rhs_fn):
        # Stage 1
        r1u, r1v = rhs_fn(uu, vv)
        u1, v1 = project_spectral(uu + dt * r1u, vv + dt * r1v, KX, KY, K2_inv)
        # Stage 2
        r2u, r2v = rhs_fn(u1, v1)
        u2, v2 = project_spectral(0.75 * uu + 0.25 * (u1 + dt * r2u),
                                  0.75 * vv + 0.25 * (v1 + dt * r2v), KX, KY, K2_inv)
        # Stage 3
        r3u, r3v = rhs_fn(u2, v2)
        u3, v3 = project_spectral((1.0 / 3.0) * uu + (2.0 / 3.0) * (u2 + dt * r3u),
                                  (1.0 / 3.0) * vv + (2.0 / 3.0) * (v2 + dt * r3v), KX, KY, K2_inv)
        return u3, v3

    def compute_dir_theta(hu_hist, hv_hist):
        # Vector-invariant 2-parameter MER along a coordinate direction
        au = (hu_hist[2:] - 2.0 * hu_hist[1:-1] + hu_hist[:-2]) / (dt * dt)
        av = (hv_hist[2:] - 2.0 * hv_hist[1:-1] + hv_hist[:-2]) / (dt * dt)
        du = hu_hist[1:-1]
        dv = hv_hist[1:-1]
        den = np.sum(du * du + dv * dv, axis=0)
        active = den > 1e-16
        K_obs = np.zeros((Nx, Ny))
        num = -np.sum(du * au + dv * av, axis=0)
        K_obs[active] = num[active] / den[active]
        omega_obs = np.sqrt(np.maximum(0.0, K_obs))

        half = W_spd // 2
        E_all = hu_hist**2 + hv_hist**2
        E1 = np.mean(E_all[:half], axis=0)
        E2 = np.mean(E_all[half:], axis=0)
        gamma_obs = np.zeros((Nx, Ny))
        mg = (E1 + E2) > 1e-16
        gamma_obs[mg] = np.log((E2[mg] + 1e-20) / (E1[mg] + 1e-20)) / (W_spd * dt)
        gamma_pos = np.maximum(0.0, gamma_obs)

        Gamma_eff = c_omega * omega_obs + c_gamma * gamma_pos
        beta = dt * Gamma_eff
        return beta / (1.0 + beta)

    targets = sorted(set(snapshot_times))
    snaps = {}
    t_hist, E_hist, Z_hist = [], [], []
    thx_hist, thy_hist = [], []
    max_div = 0.0
    max_mom_err = 0.0
    diverged = False
    div_time = None

    def record_diag(cur_t, uu, vv, thx_m, thy_m):
        w = vorticity_central(uu, vv, dx, dy)
        t_hist.append(cur_t)
        E_hist.append(0.5 * float(np.mean(uu**2 + vv**2)))
        Z_hist.append(0.5 * float(np.mean(w**2)))
        thx_hist.append(thx_m)
        thy_hist.append(thy_m)

    record_diag(0.0, u, v, 0.0, 0.0)
    diag_every = max(1, n_steps // 120)
    sidx = 0

    for n in range(1, n_steps + 1):
        cur_t = n * dt
        thx_m, thy_m = 0.0, 0.0

        if method == 'central_fe':
            # Exact kh.py baseline (non-conservative FE)
            conv_u = u * gradx_c(u, dx) + v * grady_c(u, dy)
            conv_v = u * gradx_c(v, dx) + v * grady_c(v, dy)
            u_s = u + dt * (nu * lap_c(u, dx, dy) - conv_u)
            v_s = v + dt * (nu * lap_c(v, dx, dy) - conv_v)
            u, v = project_spectral(u_s, v_s, KX, KY, K2_inv)

        elif method == 'orig_chaos_fe':
            # Exact kh.py CHAOS implementation
            u_n, v_n = u, v
            conv_u = u_n * gradx_c(u_n, dx) + v_n * grady_c(u_n, dy)
            conv_v = u_n * gradx_c(v_n, dx) + v_n * grady_c(v_n, dy)
            rhs_u = nu * lap_c(u_n, dx, dy) - conv_u
            rhs_v = nu * lap_c(v_n, dx, dy) - conv_v
            if n > orig_warmup:
                u_low = gaussian_filter(u_n, sigma=orig_sigma, mode='wrap')
                v_low = gaussian_filter(v_n, sigma=orig_sigma, mode='wrap')
                xi_u = u_n - u_low
                xi_v = v_n - v_low
                xi_u_orig = np.roll(xi_u_orig, -1, axis=0); xi_u_orig[-1] = xi_u
                xi_v_orig = np.roll(xi_v_orig, -1, axis=0); xi_v_orig[-1] = xi_v
                Ku = np.zeros_like(u_n)
                Kv = np.zeros_like(v_n)
                if np.mean(xi_u**2 + xi_v**2) > orig_thresh and n >= orig_warmup + orig_W:
                    au = (xi_u_orig[2:] - 2.0 * xi_u_orig[1:-1] + xi_u_orig[:-2]) / (dt * dt)
                    du = xi_u_orig[1:-1]
                    den_u = np.sum(du**2, axis=0) + 1e-12
                    mu = den_u > 1e-10
                    Ku[mu] = -np.sum(du[:, mu] * au[:, mu], axis=0) / den_u[mu]
                    Ku[Ku < 0] = 0.0

                    av = (xi_v_orig[2:] - 2.0 * xi_v_orig[1:-1] + xi_v_orig[:-2]) / (dt * dt)
                    dv = xi_v_orig[1:-1]
                    den_v = np.sum(dv**2, axis=0) + 1e-12
                    mv = den_v > 1e-10
                    Kv[mv] = -np.sum(dv[:, mv] * av[:, mv], axis=0) / den_v[mv]
                    Kv[Kv < 0] = 0.0

                u_s = (u_n + dt * (rhs_u + orig_alpha * Ku * u_low)) / (1.0 + dt * orig_alpha * Ku)
                v_s = (v_n + dt * (rhs_v + orig_alpha * Kv * v_low)) / (1.0 + dt * orig_alpha * Kv)
                thx_m = float(np.mean((dt * orig_alpha * Ku) / (1.0 + dt * orig_alpha * Ku)))
                thy_m = float(np.mean((dt * orig_alpha * Kv) / (1.0 + dt * orig_alpha * Kv)))
            else:
                u_s = u_n + dt * rhs_u
                v_s = v_n + dt * rhs_v
            u, v = project_spectral(u_s, v_s, KX, KY, K2_inv)

        elif method == 'central_rk3':
            u, v = rk3_ns_step(u, v, rhs_phys_skew)

        elif method == 'smagorinsky_rk3':
            u, v = rk3_ns_step(u, v, rhs_phys_smag)

        elif method == 'const_hyper_rk3':
            u_s, v_s = rk3_ns_step(u, v, rhs_phys_skew)
            du = 0.5 * (highpass_x(const_theta * highpass_x(u_s)) +
                        highpass_y(const_theta * highpass_y(u_s)))
            dv = 0.5 * (highpass_x(const_theta * highpass_x(v_s)) +
                        highpass_y(const_theta * highpass_y(v_s)))
            u, v = project_spectral(u_s - du, v_s - dv, KX, KY, K2_inv)
            thx_m = thy_m = const_theta

        elif method == 'tensor_spd_mer_rk3':
            # Step 1: Pure conservative RK3 physical update (zero time-dilation)
            u_s, v_s = rk3_ns_step(u, v, rhs_phys_skew)

            # Step 2: Directional high-pass deviations (commute with P => already div-free!)
            hxu, hxv = highpass_x(u_s), highpass_x(v_s)
            hyu, hyv = highpass_y(u_s), highpass_y(v_s)

            hx_u_hist = np.roll(hx_u_hist, -1, axis=0); hx_u_hist[-1] = hxu
            hx_v_hist = np.roll(hx_v_hist, -1, axis=0); hx_v_hist[-1] = hxv
            hy_u_hist = np.roll(hy_u_hist, -1, axis=0); hy_u_hist[-1] = hyu
            hy_v_hist = np.roll(hy_v_hist, -1, axis=0); hy_v_hist[-1] = hyv
            spd_cnt += 1

            if spd_cnt >= W_spd:
                th_x = compute_dir_theta(hx_u_hist, hx_v_hist)
                th_y = compute_dir_theta(hy_u_hist, hy_v_hist)
                du = 0.5 * (highpass_x(th_x * hxu) + highpass_y(th_y * hyu))
                dv = 0.5 * (highpass_x(th_x * hxv) + highpass_y(th_y * hyv))
                u, v = project_spectral(u_s - du, v_s - dv, KX, KY, K2_inv)
                thx_m = float(np.mean(th_x))
                thy_m = float(np.mean(th_y))
            else:
                u, v = u_s, v_s

        else:
            raise ValueError(f"Unknown method: {method}")

        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))) or max(np.max(np.abs(u)), np.max(np.abs(v))) > 10.0:
            diverged = True
            div_time = cur_t
            break

        if n % diag_every == 0 or n == n_steps:
            record_diag(cur_t, u, v, thx_m, thy_m)
            # Track conservation and spectral divergence
            mom_err = max(abs(float(np.mean(u)) - mom_u0), abs(float(np.mean(v)) - mom_v0))
            if mom_err > max_mom_err:
                max_mom_err = mom_err
            uh = spfft.rfft2(u); vh = spfft.rfft2(v)
            div_val = float(np.max(np.abs(spfft.irfft2(1j * (KX * uh + KY * vh), s=(Nx, Ny)))))
            if div_val > max_div:
                max_div = div_val

        while sidx < len(targets) and cur_t >= targets[sidx] - 0.5 * dt:
            w = vorticity_central(u, v, dx, dy)
            snaps[targets[sidx]] = (u.copy(), v.copy(), w.copy())
            sidx += 1

    elapsed = time.time() - t0
    status = f"DIV@{div_time:.2f}s" if diverged else "OK"
    print(f"[{label} {Nx}x{Ny} Re={Re:.0f}] {status} in {elapsed:.1f}s (steps={n_steps}, dt={dt:.2e})", flush=True)
    return {
        'label': label, 'method': method, 'Nx': Nx, 'Ny': Ny, 'Re': Re,
        'dt': dt, 'elapsed': elapsed, 'diverged': diverged, 'div_time': div_time,
        'snaps': snaps, 't_hist': np.array(t_hist),
        'E_hist': np.array(E_hist), 'Z_hist': np.array(Z_hist),
        'thx_hist': np.array(thx_hist), 'thy_hist': np.array(thy_hist),
        'max_mom_err': max_mom_err, 'max_div': max_div,
    }


# ==============================================================================
# 4. Run Complete Multi-Core Benchmark Suite
# ==============================================================================
def eval_against_dns(res, dns_res, snapshot_times):
    Nx, Ny = res['Nx'], res['Ny']
    metrics = {}
    for ts in snapshot_times:
        if ts in res['snaps']:
            u_n, v_n, w_n = res['snaps'][ts]
            u_d, v_d, w_d = dns_res['snaps'][ts]
            u_ref = downsample_spectral(u_d, Nx, Ny)
            v_ref = downsample_spectral(v_d, Nx, Ny)
            vel_l2 = float(np.sqrt(np.mean((u_n - u_ref)**2 + (v_n - v_ref)**2)))
            E_n = 0.5 * float(np.mean(u_n**2 + v_n**2))
            E_d = 0.5 * float(np.mean(u_d**2 + v_d**2))
            Z_n = 0.5 * float(np.mean(w_n**2))
            Z_d = 0.5 * float(np.mean(w_d**2))
            metrics[ts] = (vel_l2, (E_n - E_d) / E_d, Z_n / Z_d)
        else:
            metrics[ts] = None
    return metrics


def print_table(title, results, dns_res, snapshot_times):
    print("\n" + "=" * 105)
    print(title)
    print("=" * 105)
    ts_str = " | ".join([f"L2({t:.0f}s)" for t in snapshot_times])
    print(f"{'Method':<22} | {'Status':<10} | {ts_str} | {'dE/E(T)':>8} | {'Z/Z_d(T)':>8} | {'MomErr':>8} | {'th_x':>6} | {'th_y':>6}")
    print("-" * 105)
    t_end = snapshot_times[-1]
    for r in results:
        m = eval_against_dns(r, dns_res, snapshot_times)
        st = f"DIV@{r['div_time']:.2f}s" if r['diverged'] else "OK"
        l2s = " | ".join([f"{m[t][0]:7.4f}" if m[t] is not None else "    ---" for t in snapshot_times])
        if m[t_end] is not None:
            de = f"{m[t_end][1]:+8.2%}"
            zr = f"{m[t_end][2]:8.3f}"
        else:
            de = f"{'---':>8}"
            zr = f"{'---':>8}"
        me = f"{r['max_mom_err']:8.1e}"
        thx = f"{np.mean(r['thx_hist']):6.4f}"
        thy = f"{np.mean(r['thy_hist']):6.4f}"
        print(f"{r['label']:<22} | {st:<10} | {l2s} | {de} | {zr} | {me} | {thx} | {thy}")


if __name__ == "__main__":
    out_dir = os.environ.get("OUT_DIR", ".")
    os.makedirs(out_dir, exist_ok=True)
    snaps_main = (2.0, 4.0, 6.0)

    # 1. Run high-res DNS (512x256 for fast exact Re=10000 & Re=200, cached to disk)
    # Note: 512x256 spectral RK4 with 2/3 dealiasing has 4x-8x higher effective resolution than 256x128 & 128x64 FD!
    print("=== Step 1: Running High-Resolution Pseudo-Spectral DNS (with cache) ===", flush=True)
    cache_hi = os.path.join(out_dir, "dns_768x384_Re10000.npz")
    cache_lo = os.path.join(out_dir, "dns_512x256_Re200.npz")

    if os.path.exists(cache_hi):
        d = np.load(cache_hi)
        dns_hi = {
            'Nx': int(d['Nx']), 'Ny': int(d['Ny']), 'Re': 10000.0,
            't_hist': d['t_hist'], 'E_hist': d['E_hist'], 'Z_hist': d['Z_hist'],
            'snaps': {ts: (d[f'u_{ts}'], d[f'v_{ts}'], d[f'w_{ts}']) for ts in snaps_main},
        }
        print(f"[DNS {dns_hi['Nx']}x{dns_hi['Ny']} Re=10000] loaded from cache", flush=True)
    else:
        dns_hi = run_dns_spectral(Nx=768, Ny=384, Re=10000.0, T=6.0, cfl=0.6,
                                  snapshot_times=snaps_main, workers=8)
        save_d = {'Nx': dns_hi['Nx'], 'Ny': dns_hi['Ny'],
                  't_hist': dns_hi['t_hist'], 'E_hist': dns_hi['E_hist'], 'Z_hist': dns_hi['Z_hist']}
        for ts in snaps_main:
            save_d[f'u_{ts}'], save_d[f'v_{ts}'], save_d[f'w_{ts}'] = dns_hi['snaps'][ts]
        np.savez_compressed(cache_hi, **save_d)

    if os.path.exists(cache_lo):
        d = np.load(cache_lo)
        dns_lo = {
            'Nx': int(d['Nx']), 'Ny': int(d['Ny']), 'Re': 200.0,
            't_hist': d['t_hist'], 'E_hist': d['E_hist'], 'Z_hist': d['Z_hist'],
            'snaps': {ts: (d[f'u_{ts}'], d[f'v_{ts}'], d[f'w_{ts}']) for ts in (2.0, 4.0)},
        }
        print(f"[DNS {dns_lo['Nx']}x{dns_lo['Ny']} Re=200] loaded from cache", flush=True)
    else:
        dns_lo = run_dns_spectral(Nx=512, Ny=256, Re=200.0, T=4.0, cfl=0.6,
                                  snapshot_times=(2.0, 4.0), workers=8)
        save_d = {'Nx': dns_lo['Nx'], 'Ny': dns_lo['Ny'],
                  't_hist': dns_lo['t_hist'], 'E_hist': dns_lo['E_hist'], 'Z_hist': dns_lo['Z_hist']}
        for ts in (2.0, 4.0):
            save_d[f'u_{ts}'], save_d[f'v_{ts}'], save_d[f'w_{ts}'] = dns_lo['snaps'][ts]
        np.savez_compressed(cache_lo, **save_d)

    # 2. Launch ALL coarse-grid experiments in parallel across CPU cores!
    print("\n=== Step 2: Running All Coarse-Grid Benchmarks in Parallel ===", flush=True)
    common_methods = [
        ("Central (FE)",         "central_fe",         {}),
        ("Central (RK3)",        "central_rk3",        {}),
        ("Orig CHAOS (FE)",      "orig_chaos_fe",      {}),
        ("Smagorinsky (RK3)",    "smagorinsky_rk3",    {'Cs': 0.17}),
        ("Const Hyper 0.25",     "const_hyper_rk3",    {'const_theta': 0.25}),
        ("Tensor SPD-MER c=2",   "tensor_spd_mer_rk3", {'c_omega': 2.0, 'c_gamma': 2.0}),
        ("Tensor SPD-MER c=4",   "tensor_spd_mer_rk3", {'c_omega': 4.0, 'c_gamma': 4.0}),
    ]

    jobs_256 = [(lbl, m, 256, 128, 10000.0, 6.0, 0.1, snaps_main, p) for lbl, m, p in common_methods]
    jobs_128 = [(lbl, m, 128,  64, 10000.0, 6.0, 0.1, snaps_main, p) for lbl, m, p in common_methods]
    jobs_re200 = [(lbl, m, 128, 64,  200.0, 4.0, 0.1, (2.0, 4.0), p) for lbl, m, p in common_methods[1:]]

    all_jobs = jobs_256 + jobs_128 + jobs_re200
    with ProcessPoolExecutor(max_workers=min(len(all_jobs), 24)) as ex:
        all_res = list(ex.map(run_coarse_solver, all_jobs))

    res_256 = all_res[:len(jobs_256)]
    res_128 = all_res[len(jobs_256):len(jobs_256)+len(jobs_128)]
    res_re200 = all_res[len(jobs_256)+len(jobs_128):]

    print_table("CASE A: 2D Kelvin-Helmholtz Re=10000, Coarse Grid 256x128 (vs 768x384 DNS)", res_256, dns_hi, snaps_main)
    print_table("CASE B: 2D Kelvin-Helmholtz Re=10000, Severe Coarse 128x64 (vs 768x384 DNS)", res_128, dns_hi, snaps_main)
    print_table("CASE C: High-Viscosity Adaptivity Re=200, Grid 128x64 (vs 512x256 DNS)", res_re200, dns_lo, (2.0, 4.0))

    # ==========================================================================
    # 5. Publication-Grade Diagnostic Plots
    # ==========================================================================
    by_name_256 = {r['label']: r for r in res_256}
    by_name_128 = {r['label']: r for r in res_128}

    # --- Figure 1: Vorticity Field Comparison at T=6.0s (Re=10000, 256x128 vs 768x384 DNS) ---
    fig1, axes = plt.subplots(2, 3, figsize=(16, 7.5), layout='constrained')
    fig1.suptitle("2D Kelvin-Helmholtz (Re=10000) Vorticity Field at T=6.0s: 768x384 DNS vs 256x128 Coarse", fontsize=14)
    panel_list = [
        ("DNS 768x384 (Exact Ref)", dns_hi['snaps'][6.0][2]),
        ("Central (RK3, No Stab)",   by_name_256["Central (RK3)"]['snaps'].get(6.0, (None, None, None))[2]),
        ("Orig CHAOS (FE)",          by_name_256["Orig CHAOS (FE)"]['snaps'].get(6.0, (None, None, None))[2]),
        ("Smagorinsky LES (RK3)",    by_name_256["Smagorinsky (RK3)"]['snaps'].get(6.0, (None, None, None))[2]),
        ("Const Hyper 0.25 (RK3)",   by_name_256["Const Hyper 0.25"]['snaps'].get(6.0, (None, None, None))[2]),
        ("Tensor SPD-MER c=2 (RK3)", by_name_256["Tensor SPD-MER c=2"]['snaps'].get(6.0, (None, None, None))[2]),
    ]
    w_dns = dns_hi['snaps'][6.0][2]
    vmax = float(np.percentile(np.abs(w_dns), 99.5))
    for ax, (title, w) in zip(axes.flat, panel_list):
        ax.set_title(title, fontsize=11)
        if w is not None:
            pcm = ax.imshow(w.T, origin='lower', extent=[0, LX, 0, LY], cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='equal')
        else:
            ax.text(0.5, 0.5, "DIVERGED", ha='center', va='center', transform=ax.transAxes, color='red', fontsize=15, weight='bold')
            ax.set_facecolor('#dddddd')
        ax.set_xlabel("x"); ax.set_ylabel("y")
    fig1.colorbar(pcm, ax=axes, shrink=0.8, label="Vorticity $\\omega_z$")
    fig1.savefig(os.path.join(out_dir, "kh_vorticity_256_T6.png"), dpi=200)

    # --- Figure 2: Quantitative Diagnostics (Energy, Enstrophy, Spectrum, Anisotropic theta) ---
    fig2, axes = plt.subplots(2, 2, figsize=(14, 10), layout='constrained')
    fig2.suptitle("2D Kelvin-Helmholtz (Re=10000) Quantitative Verification: 256x128 & 128x64 vs 768x384 DNS", fontsize=14)

    styles = [
        ("Central (RK3)",      'c:',  1.6),
        ("Orig CHAOS (FE)",    'r--', 1.8),
        ("Smagorinsky (RK3)",  'g-.', 1.8),
        ("Const Hyper 0.25",   'b:',  1.8),
        ("Tensor SPD-MER c=2", 'm-',  2.2),
        ("Tensor SPD-MER c=4", 'k--', 1.6),
    ]

    # (a) Kinetic Energy E(t) on 256x128
    ax = axes[0, 0]
    ax.plot(dns_hi['t_hist'], dns_hi['E_hist'], 'k-', lw=2.6, label='DNS 768x384')
    for lbl, st, lw in styles:
        r = by_name_256[lbl]
        ax.plot(r['t_hist'], r['E_hist'], st, lw=lw, label=lbl)
    ax.set_title("(a) Total Kinetic Energy E(t) [256x128]")
    ax.set_xlabel("Time t"); ax.set_ylabel("E(t)")
    ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

    # (b) Enstrophy Z(t) on 256x128
    ax = axes[0, 1]
    ax.plot(dns_hi['t_hist'], dns_hi['Z_hist'], 'k-', lw=2.6, label='DNS 768x384')
    for lbl, st, lw in styles:
        r = by_name_256[lbl]
        ax.plot(r['t_hist'], r['Z_hist'], st, lw=lw, label=lbl)
    ax.set_title("(b) Total Enstrophy Z(t) [256x128]")
    ax.set_xlabel("Time t"); ax.set_ylabel("Z(t)")
    ax.set_ylim(0, max(dns_hi['Z_hist']) * 2.2)
    ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

    # (c) Isotropic Energy Spectrum E(k) at T=6.0s on 256x128
    ax = axes[1, 0]
    kd, Ed = isotropic_energy_spectrum(dns_hi['snaps'][6.0][0], dns_hi['snaps'][6.0][1])
    ax.loglog(kd, Ed, 'k-', lw=2.6, label='DNS 768x384')
    # Reference k^-3 slope
    k_ref = np.array([6.0, 40.0])
    ax.loglog(k_ref, 0.3 * (k_ref / 6.0)**(-3.0) * Ed[5], 'k:', alpha=0.5, label='$k^{-3}$ slope')
    for lbl, st, lw in styles:
        r = by_name_256[lbl]
        if 6.0 in r['snaps']:
            kc, Ec = isotropic_energy_spectrum(r['snaps'][6.0][0], r['snaps'][6.0][1])
            ax.loglog(kc, Ec, st, lw=lw, label=lbl)
    ax.set_title("(c) Isotropic Kinetic Energy Spectrum E(k) at T=6.0s [256x128]")
    ax.set_xlabel("Wavenumber mode k"); ax.set_ylabel("E(k)")
    ax.set_ylim(1e-11, 1e0); ax.set_xlim(1, 200)
    ax.legend(fontsize=8.5); ax.grid(True, which='both', ls='--', alpha=0.5)

    # (d) Severe Coarse Grid 128x64: Enstrophy Z(t) + Anisotropic theta_x vs theta_y
    ax = axes[1, 1]
    ax.plot(dns_hi['t_hist'], dns_hi['Z_hist'], 'k-', lw=2.6, label='DNS 768x384')
    for lbl, st, lw in styles[:5]:
        r = by_name_128[lbl]
        ax.plot(r['t_hist'], r['Z_hist'], st, lw=lw, label=lbl)
    ax.set_title("(d) Severe Coarse Grid 128x64 (64x fewer cells): Enstrophy Z(t)")
    ax.set_xlabel("Time t"); ax.set_ylabel("Z(t)")
    ax.set_ylim(0, max(dns_hi['Z_hist']) * 2.5)
    ax.legend(fontsize=8.5); ax.grid(True, ls='--', alpha=0.5)

    fig2.savefig(os.path.join(out_dir, "kh_diagnostics_spd_mer.png"), dpi=200)
    print(f"\nSaved plots to {out_dir}", flush=True)
