import os
import time
import numpy as np
import torch

# ==============================================================================
# Converged 256^3 3D Taylor-Green Vortex Pseudo-Spectral DNS (Re = 1600)
# - Multi-threaded PyTorch float64 (torch.fft.rfftn/irfftn)
# - Exact spherical 2/3 Orszag dealiasing (k_max = 85, k_max * eta ~ 1.00)
# - Rotational form + exact Leray projection + Integrating-Factor RK4
# - Cross-checked live against Dairay et al. (JCP 2017) 512^3 DNS
# ==============================================================================

L = 2.0 * np.pi
RE = 1600.0
NU = 1.0 / RE
T_END = 20.0


def isotropic_spectrum_3d_torch(uh, vh, wh, K_idx, w_sym, k_max, N):
    """Exact 3D shell-averaged isotropic kinetic energy spectrum E(k) from Fourier modes."""
    norm2 = (uh.real**2 + uh.imag**2 + vh.real**2 + vh.imag**2 + wh.real**2 + wh.imag**2)
    E3d = (0.5 / (float(N)**6)) * norm2 * w_sym
    E_spec = torch.zeros(k_max, dtype=torch.float64)
    valid = (K_idx >= 0) & (K_idx < k_max)
    E_spec.index_add_(0, K_idx[valid], E3d[valid])
    k_bins = np.arange(1, k_max + 1, dtype=np.float64)
    return k_bins, E_spec.numpy()


def run_dns_256(N=256, T=20.0, dt_target=0.020, num_threads=24, out_path="dns_tgv3d_256_Re1600.npz", ref512_path=None):
    torch.set_num_threads(num_threads)
    t0 = time.time()
    print(f"[DNS {N}^3] Starting PyTorch float64 spectral DNS (threads={num_threads}, dt_target={dt_target})...", flush=True)

    dx = L / N
    x = torch.linspace(0.0, L - dx, N, dtype=torch.float64)
    X, Y, Z = torch.meshgrid(x, x, x, indexing='ij')
    u = torch.sin(X) * torch.cos(Y) * torch.cos(Z)
    v = -torch.cos(X) * torch.sin(Y) * torch.cos(Z)
    w = torch.zeros_like(u)
    del X, Y, Z, x

    uh = torch.fft.rfftn(u)
    vh = torch.fft.rfftn(v)
    wh = torch.fft.rfftn(w)
    del u, v, w

    k1 = 2.0 * np.pi * torch.fft.fftfreq(N, d=dx, dtype=torch.float64)
    kz = 2.0 * np.pi * torch.fft.rfftfreq(N, d=dx, dtype=torch.float64)
    KX, KY, KZ = torch.meshgrid(k1, k1, kz, indexing='ij')
    K2 = KX**2 + KY**2 + KZ**2
    K2_inv = torch.zeros_like(K2)
    mask_nz = K2 > 1e-14
    K2_inv[mask_nz] = 1.0 / K2[mask_nz]

    # Exact spherical 2/3 Orszag dealiasing: |k| < N/3 (k_max = 85 for N=256)
    kcut = N / 3.0
    dealias = (K2 < (kcut * kcut)).to(torch.float64)

    # Symmetry weights for Parseval energy / enstrophy / spectrum directly in Fourier space!
    w_sym_1d = torch.full((kz.shape[0],), 2.0, dtype=torch.float64)
    w_sym_1d[0] = 1.0
    if N % 2 == 0:
        w_sym_1d[-1] = 1.0
    w_sym = w_sym_1d.view(1, 1, -1)

    K_mag = torch.sqrt(K2)
    k_max_spec = N // 2
    K_idx = (torch.floor(K_mag + 0.5).to(torch.int64) - 1)
    del K_mag

    n_steps = int(np.ceil(T / dt_target))
    dt = T / n_steps
    E_fac = torch.exp(-NU * K2 * dt)
    E2_fac = torch.exp(-NU * K2 * (0.5 * dt))
    s = (N, N, N)
    inv_N6 = 1.0 / (float(N)**6)

    # Load 512^3 reference if available for live verification
    ref_t = ref_eps = None
    if ref512_path and os.path.exists(ref512_path):
        d512 = np.loadtxt(ref512_path, comments="#")
        ref_t, ref_eps = d512[:, 0], d512[:, 2]

    def rhs_rot(u_h, v_h, w_h):
        u_p = torch.fft.irfftn(u_h, s=s)
        v_p = torch.fft.irfftn(v_h, s=s)
        w_p = torch.fft.irfftn(w_h, s=s)

        ox_p = torch.fft.irfftn(1j * (KY * w_h - KZ * v_h), s=s)
        oy_p = torch.fft.irfftn(1j * (KZ * u_h - KX * w_h), s=s)
        oz_p = torch.fft.irfftn(1j * (KX * v_h - KY * u_h), s=s)

        lx = v_p * oz_p - w_p * oy_p
        ly = w_p * ox_p - u_p * oz_p
        lz = u_p * oy_p - v_p * ox_p
        del u_p, v_p, w_p, ox_p, oy_p, oz_p

        lxh = torch.fft.rfftn(lx) * dealias
        lyh = torch.fft.rfftn(ly) * dealias
        lzh = torch.fft.rfftn(lz) * dealias
        del lx, ly, lz

        kdl = (KX * lxh + KY * lyh + KZ * lzh) * K2_inv
        lxh.sub_(KX * kdl)
        lyh.sub_(KY * kdl)
        lzh.sub_(KZ * kdl)
        return lxh, lyh, lzh

    def parseval_EZ(u_h, v_h, w_h):
        """Exact kinetic energy E and enstrophy Z directly from Parseval (0 FFTs!)."""
        u2 = (u_h.real**2 + u_h.imag**2 + v_h.real**2 + v_h.imag**2 + w_h.real**2 + w_h.imag**2) * w_sym
        E = 0.5 * inv_N6 * float(torch.sum(u2).item())
        Z = 0.5 * inv_N6 * float(torch.sum(K2 * u2).item())
        return E, Z

    t_hist, E_hist, Z_hist = [], [], []
    spec_t9 = None
    spec_t15 = None
    wmag_slice_t9 = None

    E0, Z0 = parseval_EZ(uh, vh, wh)
    t_hist.append(0.0); E_hist.append(E0); Z_hist.append(Z0)
    print(f"[DNS {N}^3] t= 0.00 E={E0:.6f} 2nuZ={2*NU*Z0:.6f} (steps={n_steps}, dt={dt:.5f})", flush=True)

    diag_every = max(1, int(round(0.05 / dt)))
    print_every = max(1, int(round(1.0 / dt)))

    for n in range(1, n_steps + 1):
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
        del k1u, k1v, k1w, k2u, k2v, k2w, k3u, k3v, k3w, k4u, k4v, k4w

        cur_t = n * dt
        need_t9 = (spec_t9 is None and cur_t >= 9.0 - 0.5 * dt)
        need_t15 = (spec_t15 is None and cur_t >= 15.0 - 0.5 * dt)
        if n % diag_every == 0 or n == n_steps or need_t9 or need_t15:
            Ec, Zc = parseval_EZ(uh, vh, wh)
            t_hist.append(cur_t); E_hist.append(Ec); Z_hist.append(Zc)
            if not np.isfinite(Ec) or Ec > 1.0:
                raise RuntimeError(f"DNS diverged at t={cur_t:.3f}, E={Ec}")
            if need_t9:
                spec_t9 = isotropic_spectrum_3d_torch(uh, vh, wh, K_idx, w_sym, k_max_spec, N)
                ox_p = torch.fft.irfftn(1j * (KY * wh - KZ * vh), s=s)
                oy_p = torch.fft.irfftn(1j * (KZ * uh - KX * wh), s=s)
                oz_p = torch.fft.irfftn(1j * (KX * vh - KY * uh), s=s)
                zmid = N // 2
                wmag_slice_t9 = torch.sqrt(ox_p[:, :, zmid]**2 + oy_p[:, :, zmid]**2 + oz_p[:, :, zmid]**2).numpy().copy()
                del ox_p, oy_p, oz_p
                print(f"[DNS {N}^3] Captured t=9 spectrum & vorticity slice! 2nuZ={2*NU*Zc:.6f}", flush=True)
            if need_t15:
                spec_t15 = isotropic_spectrum_3d_torch(uh, vh, wh, K_idx, w_sym, k_max_spec, N)
                print(f"[DNS {N}^3] Captured t=15 spectrum! 2nuZ={2*NU*Zc:.6f}", flush=True)

        if n == 5 or n % print_every == 0 or n == n_steps:
            el = time.time() - t0
            eta = el * (n_steps - n) / n
            Ec, Zc = parseval_EZ(uh, vh, wh)
            ref_str = ""
            if ref_t is not None:
                re_val = float(np.interp(cur_t, ref_t, ref_eps))
                ref_str = f" | ref512={re_val:.6f} (diff={2*NU*Zc - re_val:+.2e})"
            print(f"[DNS {N}^3] step {n:4d}/{n_steps} t={cur_t:5.2f} E={Ec:.6f} 2nuZ={2*NU*Zc:.6f}{ref_str} | el={el:.0f}s ETA={eta/60:.1f}m", flush=True)

    t_arr = np.array(t_hist)
    E_arr = np.array(E_hist)
    Z_arr = np.array(Z_hist)
    eps_t = -np.gradient(E_arr, t_arr)
    eps_v = 2.0 * NU * Z_arr
    pidx = int(np.argmax(eps_t))
    print(f"\n[DNS {N}^3] DONE in {(time.time()-t0)/60:.1f} min!", flush=True)
    print(f"  Peak eps_t = {eps_t[pidx]:.6f} at t = {t_arr[pidx]:.2f} | Peak 2nuZ = {np.max(eps_v):.6f} | E(20) = {E_arr[-1]:.6f}", flush=True)

    np.savez_compressed(
        out_path,
        N=np.array(N),
        t_hist=t_arr,
        E_hist=E_arr,
        Z_hist=Z_arr,
        eps_t=eps_t,
        eps_v=eps_v,
        k_t9=spec_t9[0], E_t9=spec_t9[1],
        k_t15=spec_t15[0], E_t15=spec_t15[1],
        wmag_slice_t9=wmag_slice_t9,
    )
    print(f"[DNS {N}^3] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    out_dir = os.environ.get("OUT_DIR", "/tmp/chaos_tgv_bench")
    run_dns_256(
        N=256,
        T=20.0,
        dt_target=0.020,
        num_threads=int(os.environ.get("DNS_THREADS", "24")),
        out_path=os.path.join(out_dir, "dns_tgv3d_256_Re1600.npz"),
        ref512_path=os.path.join(out_dir, "TGV_Re1600_ref512.dat"),
    )
