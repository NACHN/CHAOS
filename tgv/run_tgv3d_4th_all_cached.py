import os
import sys
import time
import multiprocessing as mp
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor
from scipy import fft as spfft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_tgv3d_spd_mer import (
    L, RE, NU, T_END, init_tgv3d, make_wavenumbers_3d, project_3d,
    isotropic_spectrum_3d, compute_dissipation,
)
from benchmark_tgv3d_4th_order import (
    d1_4th, lap_4th_3d, conv_skew_4th_3d, curl_4th_3d, highpass4_axis,
    eddy_visc_modern, div_nu_grad_3d, DirEstimator3D_4th,
)


def run_64_method(args):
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
    if method in ('chaos_ema', 'chaos_jvp'):
        ek = 'ema' if method == 'chaos_ema' else 'jvp'
        est_dirs = [DirEstimator3D_4th(ek, N, dt, dx, params['c_omega'], params['c_gamma']) for _ in range(3)]
    const_theta = params.get('const_theta', 0.30)
    fixed_chi = params.get('fixed_chi', 15.0)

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

    t_hist, E_hist, Z_hist, th_hist, eps_stab_hist = [], [], [], [], []
    spec_t9 = None; spec_t15 = None; wmag_t9 = None

    def rec(cur_t, uu, vv, ww, th_m, es_m):
        ox, oy, oz = curl_4th_3d(uu, vv, ww, dx)
        t_hist.append(cur_t)
        E_hist.append(0.5 * float(np.mean(uu**2 + vv**2 + ww**2)))
        Z_hist.append(0.5 * float(np.mean(ox**2 + oy**2 + oz**2)))
        th_hist.append(th_m)
        eps_stab_hist.append(es_m)
        return ox, oy, oz

    rec(0.0, u, v, w, 0.0, 0.0)
    diag_every = max(1, int(round(0.1 / dt)))
    es_acc = 0.0; es_cnt = 0

    for n in range(1, n_steps + 1):
        cur_t = n * dt
        u_s, v_s, w_s = rk3_step(u, v, w)
        E_pre = 0.5 * float(np.mean(u_s**2 + v_s**2 + w_s**2))
        th_m = 0.0

        if method == 'static_theta':
            du = np.zeros_like(u_s); dv = np.zeros_like(v_s); dw = np.zeros_like(w_s)
            for ax in (0, 1, 2):
                du += highpass4_axis(const_theta * highpass4_axis(u_s, ax), ax)
                dv += highpass4_axis(const_theta * highpass4_axis(v_s, ax), ax)
                dw += highpass4_axis(const_theta * highpass4_axis(w_s, ax), ax)
            u, v, w = project_3d(u_s - du / 3.0, v_s - dv / 3.0, w_s - dw / 3.0, KX, KY, KZ, K2_inv, workers)
            th_m = const_theta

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

        E_post = 0.5 * float(np.mean(u**2 + v**2 + w**2))
        es_acc += max(0.0, (E_pre - E_post) / dt)
        es_cnt += 1

        need_t9 = (spec_t9 is None and cur_t >= 9.0 - 0.5 * dt)
        need_t15 = (spec_t15 is None and cur_t >= 15.0 - 0.5 * dt)
        if n % diag_every == 0 or n == n_steps or need_t9 or need_t15:
            ox, oy, oz = rec(cur_t, u, v, w, th_m, es_acc / max(1, es_cnt))
            es_acc = 0.0; es_cnt = 0
            if need_t9:
                spec_t9 = isotropic_spectrum_3d(u, v, w, workers=workers)
                zmid = N // 2
                wmag_t9 = np.sqrt(ox[:, :, zmid]**2 + oy[:, :, zmid]**2 + oz[:, :, zmid]**2).copy()
            if need_t15:
                spec_t15 = isotropic_spectrum_3d(u, v, w, workers=workers)

    elapsed = time.time() - t0
    print(f"[{label:<30} {N}^3] OK in {elapsed:5.1f}s (E20={E_hist[-1]:.5f}, th={np.mean(th_hist):.4f})", flush=True)
    return {
        'label': label, 'N': N, 'elapsed': elapsed,
        't': np.array(t_hist), 'E': np.array(E_hist), 'Z': np.array(Z_hist),
        'th': np.array(th_hist), 'eps_stab': np.array(eps_stab_hist),
        'k_t9': spec_t9[0], 'E_t9': spec_t9[1],
        'k_t15': spec_t15[0], 'E_t15': spec_t15[1],
        'wmag_t9': wmag_t9,
    }


def run_128_chaos8_torch(N=128, T=20.0, cfl=0.30, c_val=3.0, num_threads=24):
    """Fast multi-threaded PyTorch float64 4th-order + CHAOS-8 EMA (c=3) on 128^3."""
    torch.set_num_threads(num_threads)
    t0 = time.time()
    dx = L / N
    inv12dx = 1.0 / (12.0 * dx)
    inv12dx2 = 1.0 / (12.0 * dx * dx)

    x = torch.linspace(0.0, L - dx, N, dtype=torch.float64)
    X, Y, Z = torch.meshgrid(x, x, x, indexing='ij')
    u = torch.sin(X) * torch.cos(Y) * torch.cos(Z)
    v = -torch.cos(X) * torch.sin(Y) * torch.cos(Z)
    w = torch.zeros_like(u)
    del X, Y, Z, x

    k1 = 2.0 * np.pi * torch.fft.fftfreq(N, d=dx, dtype=torch.float64)
    kz = 2.0 * np.pi * torch.fft.rfftfreq(N, d=dx, dtype=torch.float64)
    KX, KY, KZ = torch.meshgrid(k1, k1, kz, indexing='ij')
    K2 = KX**2 + KY**2 + KZ**2
    K2_inv = torch.zeros_like(K2)
    K2_inv[K2 > 1e-14] = 1.0 / K2[K2 > 1e-14]
    s = (N, N, N)

    def proj(uu, vv, ww):
        uh = torch.fft.rfftn(uu); vh = torch.fft.rfftn(vv); wh = torch.fft.rfftn(ww)
        f = (KX * uh + KY * vh + KZ * wh) * K2_inv
        uh.sub_(KX * f); vh.sub_(KY * f); wh.sub_(KZ * f)
        return torch.fft.irfftn(uh, s=s), torch.fft.irfftn(vh, s=s), torch.fft.irfftn(wh, s=s)

    def d1(f, ax):
        return (-torch.roll(f, -2, dims=ax) + 8.0 * torch.roll(f, -1, dims=ax)
                - 8.0 * torch.roll(f, 1, dims=ax) + torch.roll(f, 2, dims=ax)) * inv12dx

    def lap4(f):
        out = torch.zeros_like(f)
        for ax in (0, 1, 2):
            out.add_(-torch.roll(f, -2, dims=ax) + 16.0 * torch.roll(f, -1, dims=ax)
                     - 30.0 * f + 16.0 * torch.roll(f, 1, dims=ax) - torch.roll(f, 2, dims=ax))
        return out * inv12dx2

    def conv4(uu, vv, ww, phi):
        return 0.5 * (
            uu * d1(phi, 0) + d1(uu * phi, 0) +
            vv * d1(phi, 1) + d1(vv * phi, 1) +
            ww * d1(phi, 2) + d1(ww * phi, 2)
        )

    def hp4(f, ax):
        return (torch.roll(f, -2, dims=ax) - 4.0 * torch.roll(f, -1, dims=ax)
                + 6.0 * f - 4.0 * torch.roll(f, 1, dims=ax) + torch.roll(f, 2, dims=ax)) * 0.0625

    def rhs_fn(uu, vv, ww):
        return (NU * lap4(uu) - conv4(uu, vv, ww, uu),
                NU * lap4(vv) - conv4(uu, vv, ww, vv),
                NU * lap4(ww) - conv4(uu, vv, ww, ww))

    dt_raw = min(cfl * dx / 1.0, 0.1 * dx * dx / NU)
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps
    tau_W = 2.0 * dx / 1.0
    lam = 1.0 - np.exp(-dt / tau_W)
    lam_f = 1.0 - np.exp(-dt / (0.5 * tau_W))
    lam_s = 1.0 - np.exp(-dt / (1.5 * tau_W))
    inv_dt2 = 1.0 / (dt * dt)

    ema = []
    for _ in range(3):
        ema.append({
            'u1': torch.zeros(s, dtype=torch.float64), 'v1': torch.zeros(s, dtype=torch.float64), 'w1': torch.zeros(s, dtype=torch.float64),
            'u2': torch.zeros(s, dtype=torch.float64), 'v2': torch.zeros(s, dtype=torch.float64), 'w2': torch.zeros(s, dtype=torch.float64),
            'N': torch.zeros(s, dtype=torch.float64), 'D': torch.zeros(s, dtype=torch.float64),
            'Ef': torch.zeros(s, dtype=torch.float64), 'Es': torch.zeros(s, dtype=torch.float64),
        })

    t_hist, E_hist, Z_hist, th_hist, eps_stab_hist = [], [], [], [], []
    spec_t9 = None; spec_t15 = None; wmag_t9 = None

    def rec(cur_t, uu, vv, ww, th_m, es_m):
        ox = d1(ww, 1) - d1(vv, 2)
        oy = d1(uu, 2) - d1(ww, 0)
        oz = d1(vv, 0) - d1(uu, 1)
        t_hist.append(cur_t)
        E_hist.append(0.5 * float(torch.mean(uu**2 + vv**2 + ww**2).item()))
        Z_hist.append(0.5 * float(torch.mean(ox**2 + oy**2 + oz**2).item()))
        th_hist.append(th_m)
        eps_stab_hist.append(es_m)
        return ox, oy, oz

    rec(0.0, u, v, w, 0.0, 0.0)
    diag_every = max(1, int(round(0.1 / dt)))
    es_acc = 0.0; es_cnt = 0

    print(f"[4th + CHAOS-8 EMA (c=3) 128^3] Starting PyTorch run ({n_steps} steps, dt={dt:.5f}, threads={num_threads})...", flush=True)
    for n in range(1, n_steps + 1):
        cur_t = n * dt
        r1u, r1v, r1w = rhs_fn(u, v, w)
        u1, v1, w1 = proj(u + dt * r1u, v + dt * r1v, w + dt * r1w)
        r2u, r2v, r2w = rhs_fn(u1, v1, w1)
        u2, v2, w2 = proj(0.75 * u + 0.25 * (u1 + dt * r2u),
                          0.75 * v + 0.25 * (v1 + dt * r2v),
                          0.75 * w + 0.25 * (w1 + dt * r2w))
        r3u, r3v, r3w = rhs_fn(u2, v2, w2)
        u_s, v_s, w_s = proj((1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * r3u),
                             (1.0 / 3.0) * v + (2.0 / 3.0) * (v2 + dt * r3v),
                             (1.0 / 3.0) * w + (2.0 / 3.0) * (w2 + dt * r3w))
        E_pre = 0.5 * float(torch.mean(u_s**2 + v_s**2 + w_s**2).item())

        du = torch.zeros_like(u_s); dv = torch.zeros_like(v_s); dw = torch.zeros_like(w_s)
        th_sum = 0.0
        for ax in (0, 1, 2):
            xu, xv, xw = hp4(u_s, ax), hp4(v_s, ax), hp4(w_s, ax)
            st = ema[ax]
            e_now = xu * xu + xv * xv + xw * xw
            st['Ef'].mul_(1.0 - lam_f).add_(e_now, alpha=lam_f)
            st['Es'].mul_(1.0 - lam_s).add_(e_now, alpha=lam_s)
            if n >= 3:
                au = (xu - 2.0 * st['u1'] + st['u2']) * inv_dt2
                av = (xv - 2.0 * st['v1'] + st['v2']) * inv_dt2
                aw = (xw - 2.0 * st['w1'] + st['w2']) * inv_dt2
                st['N'].mul_(1.0 - lam).add_(st['u1'] * au + st['v1'] * av + st['w1'] * aw, alpha=-lam)
                st['D'].mul_(1.0 - lam).add_(st['u1']**2 + st['v1']**2 + st['w1']**2, alpha=lam)
                K = torch.where(st['D'] > 1e-18, st['N'] / torch.clamp(st['D'], min=1e-18), torch.zeros_like(u_s))
                omega = torch.sqrt(torch.clamp(K, min=0.0))
                g = torch.where((st['Ef'] + st['Es']) > 1e-18,
                                torch.log((st['Ef'] + 1e-22) / (st['Es'] + 1e-22)) / (2.0 * tau_W),
                                torch.zeros_like(u_s))
                gpos = torch.clamp(g, min=0.0)
                beta = dt * c_val * (omega + gpos)
                th = beta / (1.0 + beta)
            else:
                th = torch.zeros_like(u_s)
            st['u2'].copy_(st['u1']); st['v2'].copy_(st['v1']); st['w2'].copy_(st['w1'])
            st['u1'].copy_(xu);       st['v1'].copy_(xv);       st['w1'].copy_(xw)

            du.add_(hp4(th * xu, ax))
            dv.add_(hp4(th * xv, ax))
            dw.add_(hp4(th * xw, ax))
            th_sum += float(torch.mean(th).item())

        u, v, w = proj(u_s - du / 3.0, v_s - dv / 3.0, w_s - dw / 3.0)
        E_post = 0.5 * float(torch.mean(u**2 + v**2 + w**2).item())
        es_acc += max(0.0, (E_pre - E_post) / dt)
        es_cnt += 1

        need_t9 = (spec_t9 is None and cur_t >= 9.0 - 0.5 * dt)
        need_t15 = (spec_t15 is None and cur_t >= 15.0 - 0.5 * dt)
        if n % diag_every == 0 or n == n_steps or need_t9 or need_t15:
            ox, oy, oz = rec(cur_t, u, v, w, th_sum / 3.0, es_acc / max(1, es_cnt))
            es_acc = 0.0; es_cnt = 0
            if need_t9:
                spec_t9 = isotropic_spectrum_3d(u.numpy(), v.numpy(), w.numpy(), workers=8)
                zmid = N // 2
                wmag_t9 = torch.sqrt(ox[:, :, zmid]**2 + oy[:, :, zmid]**2 + oz[:, :, zmid]**2).numpy().copy()
            if need_t15:
                spec_t15 = isotropic_spectrum_3d(u.numpy(), v.numpy(), w.numpy(), workers=8)
        if n % 200 == 0 or n == n_steps:
            el = time.time() - t0
            print(f"[CHAOS-8 128^3] step {n:4d}/{n_steps} t={cur_t:5.2f} E={E_hist[-1]:.5f} 2nuZ={2*NU*Z_hist[-1]:.5f} ({el:.0f}s)", flush=True)

    elapsed = time.time() - t0
    print(f"[4th + CHAOS-8 EMA (c=3) 128^3] DONE in {elapsed:.1f}s (E20={E_hist[-1]:.5f}, th={np.mean(th_hist):.4f})", flush=True)
    return {
        'label': "4th + CHAOS-8 EMA (c=3) [128^3]", 'N': N, 'elapsed': elapsed,
        't': np.array(t_hist), 'E': np.array(E_hist), 'Z': np.array(Z_hist),
        'th': np.array(th_hist), 'eps_stab': np.array(eps_stab_hist),
        'k_t9': spec_t9[0], 'E_t9': spec_t9[1],
        'k_t15': spec_t15[0], 'E_t15': spec_t15[1],
        'wmag_t9': wmag_t9,
    }


def main():
    out_dir = os.environ.get("OUT_DIR", "/tmp/chaos_tgv_bench")
    ref512_path = os.path.join(out_dir, "TGV_Re1600_ref512.dat")
    d512 = np.loadtxt(ref512_path, comments="#")
    t512, E512, eps512 = d512[:, 0], d512[:, 1], d512[:, 2]
    t_grid = np.linspace(0.5, 19.5, 191)
    eps512_g = np.interp(t_grid, t512, eps512)
    lam_mask = t_grid <= 4.0

    specs = [
        ("4th Central (No Stab)",         "central",      {}),
        ("4th + Dyn Smagorinsky",         "dyn_smag",     {}),
        ("4th + Sigma LES",               "sigma",        {}),
        ("4th + Vreman LES",              "vreman",       {}),
        ("4th + Static-Th Hyper8 (0.30)", "static_theta", {'const_theta': 0.30}),
        ("4th + Fixed-Rate Hyper8 (15)",  "fixed_rate",   {'fixed_chi': 15.0}),
        ("4th + CHAOS-8 EMA (c=3)",       "chaos_ema",    {'c_omega': 3.0, 'c_gamma': 3.0}),
        ("4th + CHAOS-8 EMA (c=6)",       "chaos_ema",    {'c_omega': 6.0, 'c_gamma': 6.0}),
        ("4th + CHAOS-8 JVP (c=4)",       "chaos_jvp",    {'c_omega': 4.0, 'c_gamma': 4.0}),
    ]
    jobs = [(lbl, m, 64, T_END, 0.30, p, 1) for lbl, m, p in specs]
    print("=== Running all 9 4th-order 64^3 3D TGV methods in parallel (spawn, workers=1) ===", flush=True)
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=ctx) as ex:
        res_64 = list(ex.map(run_64_method, jobs))

    print("\n=== Running 4th + CHAOS-8 EMA (c=3) on 128^3 ===", flush=True)
    res_128 = run_128_chaos8_torch(N=128, T=T_END, cfl=0.30, c_val=3.0, num_threads=24)

    all_res = res_64 + [res_128]
    print("\n" + "=" * 124)
    print("TABLE 5 (RE-SCORED VS OFFICIAL 512^3 DAIRAY ET AL. 2017 DNS): 4TH-ORDER 3D TGV (Re=1600)")
    print("=" * 124)
    print(f"{'Method':<32} | {'Time(s)':>7} | {'eps_pk':>8} | {'t_pk':>5} | {'E(20)':>7} | {'L2(eps)':>9} | {'Lam<4':>9} | {'Estab':>8} | {'avg_th':>6}")
    print("-" * 124)
    p512 = int(np.argmax(eps512))
    print(f"{'DNS 512^3 (Dairay et al. 2017)':<32} | {'REF':>7} | {eps512[p512]:8.5f} | {t512[p512]:5.2f} | {E512[-1]:7.5f} | {'0.00e+00':>9} | {'0.00e+00':>9} | {'0.00e+00':>8} | {'---':>6}")
    for r in all_res:
        er = -np.gradient(r['E'], r['t'])
        eg = np.interp(t_grid, r['t'], er)
        l2 = float(np.sqrt(np.mean((eg - eps512_g)**2)))
        lam = float(np.sqrt(np.mean((eg[lam_mask] - eps512_g[lam_mask])**2)))
        pidx = int(np.argmax(er))
        print(f"{r['label']:<32} | {r['elapsed']:7.1f} | {er[pidx]:8.5f} | {r['t'][pidx]:5.2f} | {r['E'][-1]:7.5f} | {l2:9.2e} | {lam:9.2e} | {np.mean(r['eps_stab']):8.2e} | {np.mean(r['th']):6.4f}")

    save_path = os.path.join(out_dir, "tgv3d_4th_all_cached.npy")
    np.save(save_path, {'results': all_res}, allow_pickle=True)
    print(f"\nSaved all cached 4th-order 3D TGV results to {save_path}", flush=True)


if __name__ == "__main__":
    main()
