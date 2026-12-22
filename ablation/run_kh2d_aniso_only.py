import os
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_mer_vs_static_hyper import run_kh2d_aniso_case


def main():
    out_dir = os.environ.get("OUT_DIR", "/tmp/chaos_ablation")
    kh_dns_path = os.environ.get("KH_DNS_PATH", "/tmp/chaos_kh_bench/dns_768x384_Re10000.npz")
    jobs_2d = []
    for Nx, Ny, tag in [(512, 64, "T4_512x64"), (128, 256, "T4_128x256")]:
        jobs_2d.append((tag, "4th Central (No Stab)", "central",      Nx, Ny, 10000.0, 6.0, 0.30, {}))
        jobs_2d.append((tag, "Iso Static-Th (0.10)",  "static_theta", Nx, Ny, 10000.0, 6.0, 0.30, {'const_theta': 0.10}))
        jobs_2d.append((tag, "Iso Static-Th (0.30)",  "static_theta", Nx, Ny, 10000.0, 6.0, 0.30, {'const_theta': 0.30}))
        jobs_2d.append((tag, "Iso Fixed-Rate (20)",   "fixed_rate",   Nx, Ny, 10000.0, 6.0, 0.30, {'fixed_chi': 20.0}))
        jobs_2d.append((tag, "CHAOS-8 EMA (c=3)",     "chaos_ema",    Nx, Ny, 10000.0, 6.0, 0.30, {'c_omega': 3.0, 'c_gamma': 3.0}))
        jobs_2d.append((tag, "CHAOS-8 JVP (c=4)",     "chaos_jvp",    Nx, Ny, 10000.0, 6.0, 0.30, {'c_omega': 4.0, 'c_gamma': 4.0}))

    with ProcessPoolExecutor(max_workers=12) as ex:
        res_2d = list(ex.map(run_kh2d_aniso_case, jobs_2d))

    kd = np.load(kh_dns_path)
    w_dns_hi = kd['w_6.0']
    E_dns_kh = float(kd['E_hist'][-1])
    xd = np.linspace(0, 2.0, w_dns_hi.shape[0], endpoint=False)
    yd = np.linspace(0, 1.0, w_dns_hi.shape[1], endpoint=False)
    xd_p = np.append(xd, 2.0); yd_p = np.append(yd, 1.0)
    wp = np.pad(w_dns_hi, ((0, 1), (0, 1)), mode='wrap')
    interp_w = RegularGridInterpolator((xd_p, yd_p), wp, method='cubic')

    print("\n" + "=" * 115)
    print("ABLATION 4 (EXACT IC): ANISOTROPIC 4:1 STRETCHED-GRID 2D K-H (Re=10^4, T=6 vs 768x384 Spectral DNS)")
    print("=" * 115)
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
        ratio = (r['thy_mean'] / (r['thx_mean'] + 1e-12)) if (2.0 / Nx < 1.0 / Ny) else (r['thx_mean'] / (r['thy_mean'] + 1e-12))
        print(f"{Nx}x{Ny:<5} | {r['label']:<22} | {l2_rel:9.4f} | {dE_pct:+8.3f} | {r['thx_mean']:7.4f} | {r['thy_mean']:7.4f} | {ratio:9.2f}x")

    np.save(os.path.join(out_dir, "ablation_kh2d_aniso.npy"), {'res_2d': res_2d}, allow_pickle=True)
    print("Saved ablation_kh2d_aniso.npy!", flush=True)


if __name__ == "__main__":
    main()
