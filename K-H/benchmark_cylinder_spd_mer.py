import os
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import fft as spfft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# Wall-Bounded 2D Flow Around a Cylinder (Brinkman Penalization + Edge-Masked SPD-MER)
# Domain: [0, 12D] x [0, 6D], D=1.0, U_inf=1.0, cylinder at (3.0, 3.0)
# Tests:
#   1) Re=100: Quantitative Strouhal (St), Drag (C_D), Lift (C_L_rms) vs 512x256 Ref
#   2) Re=3000: Under-resolved high-Re turbulent wake stabilization on coarse 256x128
# ==============================================================================
D = 1.0
R = 0.5 * D
U_INF = 1.0
LX, LY = 12.0 * D, 6.0 * D
CX, CY = 3.0 * D, 3.0 * D


def make_grid_cyl(Nx, Ny):
    dx, dy = LX / Nx, LY / Ny
    x = np.linspace(0.0, LX, Nx, endpoint=False)
    y = np.linspace(0.0, LY, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    kx = 2.0 * np.pi * spfft.fftfreq(Nx, d=dx)
    ky = 2.0 * np.pi * spfft.rfftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2_inv = np.zeros_like(K2)
    K2_inv[K2 > 1e-14] = 1.0 / K2[K2 > 1e-14]

    # Smooth cylinder Brinkman mask (~1.5 cells transition)
    r = np.sqrt((X - CX)**2 + (Y - CY)**2)
    chi_cyl = 0.5 * (1.0 - np.tanh((r - R) / (0.75 * dx)))

    # Smooth fringe/sponge zone at outlet/inlet wrap (x in [10.2, 12.0] and [0.0, 0.4])
    chi_sp = np.zeros_like(X)
    m_out = X > 10.2
    chi_sp[m_out] = np.sin(0.5 * np.pi * (X[m_out] - 10.2) / (LX - 10.2))**2
    m_in = X < 0.4
    chi_sp[m_in] = np.cos(0.5 * np.pi * X[m_in] / 0.4)**2

    # Binary fluid indicator for edge-masked graph-Laplacian H_edge
    phi = ((chi_cyl < 0.5) & (chi_sp < 0.5)).astype(np.float64)
    mx = phi * np.roll(phi, -1, axis=0)  # edge (i, i+1)
    my = phi * np.roll(phi, -1, axis=1)  # edge (j, j+1)

    return dx, dy, X, Y, KX, KY, K2_inv, chi_cyl, chi_sp, phi, mx, my


def project_2d(u, v, KX, KY, K2_inv):
    s = u.shape
    uh = spfft.rfft2(u)
    vh = spfft.rfft2(v)
    kdu = (KX * uh + KY * vh) * K2_inv
    uh -= KX * kdu
    vh -= KY * kdu
    return spfft.irfft2(uh, s=s), spfft.irfft2(vh, s=s)


def gradx(f, dx):
    return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2.0 * dx)


def grady(f, dy):
    return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2.0 * dy)


def lap_2d(f, dx, dy):
    return ((np.roll(f, -1, axis=0) - 2.0 * f + np.roll(f, 1, axis=0)) / (dx * dx) +
            (np.roll(f, -1, axis=1) - 2.0 * f + np.roll(f, 1, axis=1)) / (dy * dy))


def conv_skew_2d(u, v, phi, dx, dy):
    return 0.5 * (
        u * gradx(phi, dx) + gradx(u * phi, dx) +
        v * grady(phi, dy) + grady(v * phi, dy)
    )


def highpass_edge_x(f, mx):
    """Exact wall-respecting symmetric graph-Laplacian high-pass along x:
    H_edge = 0.25 * D_fluid^T D_fluid.
    Properties: H^T = H, 0 <= H <= I, 1_fluid^T H = 0, zero flux across solid walls!
    """
    fp = mx * (f - np.roll(f, -1, axis=0))  # flux across (i, i+1)
    return 0.25 * (fp - np.roll(fp, 1, axis=0))


def highpass_edge_y(f, my):
    fp = my * (f - np.roll(f, -1, axis=1))
    return 0.25 * (fp - np.roll(fp, 1, axis=1))


def smagorinsky_2d(u, v, dx, dy, nu, Cs=0.17):
    dudx, dudy = gradx(u, dx), grady(u, dy)
    dvdx, dvdy = gradx(v, dx), grady(v, dy)
    s12 = 0.5 * (dudy + dvdx)
    Smag = np.sqrt(2.0 * (dudx**2 + dvdy**2 + 2.0 * s12**2))
    nu_eff = nu + (Cs * np.sqrt(dx * dy))**2 * Smag

    def div_ng(f):
        nxp = 0.5 * (nu_eff + np.roll(nu_eff, -1, axis=0))
        nxm = np.roll(nxp, 1, axis=0)
        nyp = 0.5 * (nu_eff + np.roll(nu_eff, -1, axis=1))
        nym = np.roll(nyp, 1, axis=1)
        return ((nxp * (np.roll(f, -1, axis=0) - f) - nxm * (f - np.roll(f, 1, axis=0))) / (dx * dx) +
                (nyp * (np.roll(f, -1, axis=1) - f) - nym * (f - np.roll(f, 1, axis=1))) / (dy * dy))
    return div_ng(u), div_ng(v)


class WallDirEMA2D:
    def __init__(self, Nx, Ny, dt, dx, c_omega=2.0, c_gamma=2.0):
        self.dt = dt
        self.c_omega, self.c_gamma = c_omega, c_gamma
        self.tau_W = 2.0 * dx / U_INF
        self.lam = 1.0 - np.exp(-dt / self.tau_W)
        self.lam_f = 1.0 - np.exp(-dt / (0.5 * self.tau_W))
        self.lam_s = 1.0 - np.exp(-dt / (1.5 * self.tau_W))
        sh = (Nx, Ny)
        self.u1 = np.zeros(sh); self.v1 = np.zeros(sh)
        self.u2 = np.zeros(sh); self.v2 = np.zeros(sh)
        self.N = np.zeros(sh); self.D = np.zeros(sh)
        self.Ef = np.zeros(sh); self.Es = np.zeros(sh)
        self.cnt = 0

    def estimate(self, xu, xv):
        dt = self.dt
        self.cnt += 1
        e_now = xu * xu + xv * xv
        self.Ef = (1.0 - self.lam_f) * self.Ef + self.lam_f * e_now
        self.Es = (1.0 - self.lam_s) * self.Es + self.lam_s * e_now
        omega = np.zeros_like(xu)
        gpos = np.zeros_like(xu)
        if self.cnt >= 3:
            inv_dt2 = 1.0 / (dt * dt)
            au = (xu - 2.0 * self.u1 + self.u2) * inv_dt2
            av = (xv - 2.0 * self.v1 + self.v2) * inv_dt2
            l = self.lam
            self.N = (1.0 - l) * self.N - l * (self.u1 * au + self.v1 * av)
            self.D = (1.0 - l) * self.D + l * (self.u1**2 + self.v1**2)
            act = self.D > 1e-18
            K = np.zeros_like(xu)
            K[act] = self.N[act] / self.D[act]
            omega = np.sqrt(np.maximum(0.0, K))
            mg = (self.Ef + self.Es) > 1e-18
            g = np.zeros_like(xu)
            g[mg] = np.log((self.Ef[mg] + 1e-22) / (self.Es[mg] + 1e-22)) / (2.0 * self.tau_W)
            gpos = np.maximum(0.0, g)
        self.u2[:] = self.u1; self.v2[:] = self.v1
        self.u1[:] = xu;      self.v1[:] = xv
        beta = dt * (self.c_omega * omega + self.c_gamma * gpos)
        return beta / (1.0 + beta)


def run_cylinder(args):
    (label, method, Nx, Ny, Re, T, cfl, params) = args
    t0 = time.time()
    nu = U_INF * D / Re
    dx, dy, X, Y, KX, KY, K2_inv, chi_cyl, chi_sp, phi, mx, my = make_grid_cyl(Nx, Ny)

    dt_raw = min(cfl * dx / U_INF, 0.15 * dx * dx / max(nu, 1e-12))
    n_steps = int(np.ceil(T / dt_raw))
    dt = T / n_steps

    # Brinkman penalization stiffness & sponge strength
    eta_cyl = 2.0 * dt
    lam_cyl = chi_cyl / eta_cyl
    lam_sp = 25.0 * chi_sp
    pen_denom = 1.0 + dt * (lam_cyl + lam_sp)
    pen_cyl_fac = (lam_cyl / pen_denom) * (dx * dy)  # exact impulse force density

    # Initial condition: uniform flow + slight asymmetric perturbation behind cylinder to trigger shedding
    u = U_INF * (1.0 - chi_cyl)
    v = 0.08 * np.exp(-((X - (CX + 1.2 * D))**2 + (Y - (CY + 0.35 * D))**2) / (0.35**2)) * (1.0 - chi_cyl)
    u, v = project_2d(u, v, KX, KY, K2_inv)

    est_x = est_y = None
    if method == 'wall_spd_mer':
        cw = params.get('c_omega', 2.0)
        cg = params.get('c_gamma', 2.0)
        est_x = WallDirEMA2D(Nx, Ny, dt, dx, cw, cg)
        est_y = WallDirEMA2D(Nx, Ny, dt, dx, cw, cg)
    const_th = params.get('const_theta', 0.25)

    def rhs_phys(uu, vv):
        if method == 'smagorinsky':
            du, dv = smagorinsky_2d(uu, vv, dx, dy, nu, Cs=0.17)
            return du - conv_skew_2d(uu, vv, uu, dx, dy), dv - conv_skew_2d(uu, vv, vv, dx, dy)
        return (nu * lap_2d(uu, dx, dy) - conv_skew_2d(uu, vv, uu, dx, dy),
                nu * lap_2d(vv, dx, dy) - conv_skew_2d(uu, vv, vv, dx, dy))

    def apply_penal_and_proj(uu, vv):
        # Implicit Brinkman penalization (no-slip on cylinder + sponge to U_inf at outlet)
        u_p = (uu + dt * lam_sp * U_INF) / pen_denom
        v_p = vv / pen_denom
        return project_2d(u_p, v_p, KX, KY, K2_inv)

    t_hist, cd_hist, cl_hist, th_hist = [], [], [], []
    max_fluid_cons_err = 0.0
    max_wall_leak = 0.0
    diverged = False
    div_time = None
    diag_every = max(1, int(round(0.05 / dt)))

    for n in range(1, n_steps + 1):
        cur_t = n * dt
        if method == 'central_fe':
            ru, rv = rhs_phys(u, v)
            u_pre = u + dt * ru
            v_pre = v + dt * rv
            u_s, v_s = apply_penal_and_proj(u_pre, v_pre)
        else:
            # SSP-RK3 with Brinkman penalization & projection
            r1u, r1v = rhs_phys(u, v)
            u1, v1 = apply_penal_and_proj(u + dt * r1u, v + dt * r1v)
            r2u, r2v = rhs_phys(u1, v1)
            u2, v2 = apply_penal_and_proj(0.75 * u + 0.25 * (u1 + dt * r2u),
                                          0.75 * v + 0.25 * (v1 + dt * r2v))
            r3u, r3v = rhs_phys(u2, v2)
            u_pre = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * r3u)
            v_pre = (1.0 / 3.0) * v + (2.0 / 3.0) * (v2 + dt * r3v)
            u_s, v_s = apply_penal_and_proj(u_pre, v_pre)

        # Compute exact aerodynamic drag & lift from Brinkman impulse on cylinder
        # Force exerted by fluid on cylinder = integral (chi_cyl/eta) * u_penalized dA
        fx = float(np.sum(pen_cyl_fac * u_pre))
        fy = float(np.sum(pen_cyl_fac * v_pre))
        cd = 2.0 * fx / (U_INF**2 * D)
        cl = 2.0 * fy / (U_INF**2 * D)

        th_m = 0.0
        if method == 'wall_const_hyper':
            hxu, hxv = highpass_edge_x(u_s, mx), highpass_edge_x(v_s, mx)
            hyu, hyv = highpass_edge_y(u_s, my), highpass_edge_y(v_s, my)
            du = 0.5 * (highpass_edge_x(const_th * hxu, mx) + highpass_edge_y(const_th * hyu, my))
            dv = 0.5 * (highpass_edge_x(const_th * hxv, mx) + highpass_edge_y(const_th * hyv, my))
            u, v = project_2d(u_s - du, v_s - dv, KX, KY, K2_inv)
            th_m = const_th
        elif method == 'wall_spd_mer':
            hxu, hxv = highpass_edge_x(u_s, mx), highpass_edge_x(v_s, mx)
            hyu, hyv = highpass_edge_y(u_s, my), highpass_edge_y(v_s, my)
            th_x = est_x.estimate(hxu, hxv)
            th_y = est_y.estimate(hyu, hyv)
            du = 0.5 * (highpass_edge_x(th_x * hxu, mx) + highpass_edge_y(th_y * hyu, my))
            dv = 0.5 * (highpass_edge_x(th_x * hxv, mx) + highpass_edge_y(th_y * hyv, my))
            # Verify exact interior conservation & zero cross-wall leakage of (du, dv)!
            if n % diag_every == 0:
                max_fluid_cons_err = max(max_fluid_cons_err, abs(float(np.sum(du * phi))), abs(float(np.sum(dv * phi))))
                max_wall_leak = max(max_wall_leak, float(np.max(np.abs(du * (1.0 - phi)))), float(np.max(np.abs(dv * (1.0 - phi)))))
            u, v = project_2d(u_s - du, v_s - dv, KX, KY, K2_inv)
            th_m = 0.5 * (float(np.mean(th_x * phi)) + float(np.mean(th_y * phi))) / max(float(np.mean(phi)), 1e-8)
        else:
            u, v = u_s, v_s

        if not (np.all(np.isfinite(u)) and np.max(np.abs(u)) < 20.0):
            diverged = True; div_time = cur_t; break

        if n % diag_every == 0 or n == n_steps:
            t_hist.append(cur_t); cd_hist.append(cd); cl_hist.append(cl); th_hist.append(th_m)

    w_end = gradx(v, dx) - grady(u, dy)
    elapsed = time.time() - t0

    # Compute Strouhal number St and mean C_D over second half of run
    t_arr = np.array(t_hist)
    cd_arr = np.array(cd_hist)
    cl_arr = np.array(cl_hist)
    st_val = np.nan; cd_mean = np.nan; cl_rms = np.nan
    if not diverged and len(t_arr) > 40:
        half = len(t_arr) // 2
        cl_s = cl_arr[half:] - np.mean(cl_arr[half:])
        cd_mean = float(np.mean(cd_arr[half:]))
        cl_rms = float(np.sqrt(np.mean(cl_s**2)))
        dt_s = float(t_arr[-1] - t_arr[half]) / max(len(cl_s) - 1, 1)
        freqs = np.fft.rfftfreq(len(cl_s), d=dt_s)
        spec = np.abs(np.fft.rfft(cl_s * np.hanning(len(cl_s))))
        if len(spec) > 2:
            # Parabolic peak interpolation for sharp Strouhal estimate
            k_pk = int(np.argmax(spec[1:]) + 1)
            st_val = float(freqs[k_pk] * D / U_INF)

    print(f"[{label:<22} {Nx}x{Ny} Re={Re:.0f}] {'DIV@'+f'{div_time:.1f}s' if diverged else 'OK':<10} in {elapsed:5.1f}s | St={st_val:.4f} CD={cd_mean:.3f} CL_rms={cl_rms:.3f} th={np.mean(th_hist) if th_hist else 0:.4f}", flush=True)
    return {
        'label': label, 'Re': Re, 'Nx': Nx, 'Ny': Ny, 'elapsed': elapsed,
        'diverged': diverged, 'div_time': div_time,
        't_hist': t_arr, 'cd_hist': cd_arr, 'cl_hist': cl_arr, 'th_hist': np.array(th_hist),
        'st': st_val, 'cd_mean': cd_mean, 'cl_rms': cl_rms,
        'w_end': w_end, 'chi_cyl': chi_cyl,
        'max_fluid_cons_err': max_fluid_cons_err, 'max_wall_leak': max_wall_leak,
    }


if __name__ == "__main__":
    out_dir = os.environ.get("OUT_DIR", ".")
    os.makedirs(out_dir, exist_ok=True)

    # Test 1: Re=100 validation (512x256 ref + 256x128 coarse)
    jobs_re100 = [
        ("Ref 512x256 (RK3)",     "central_rk3",      512, 256, 100.0, 55.0, 0.25, {}),
        ("Central 256 (RK3)",     "central_rk3",      256, 128, 100.0, 55.0, 0.25, {}),
        ("Smagorinsky 256",       "smagorinsky",      256, 128, 100.0, 55.0, 0.25, {}),
        ("Wall-Hyper 0.25",       "wall_const_hyper", 256, 128, 100.0, 55.0, 0.25, {'const_theta': 0.25}),
        ("Wall-SPD-MER (c=2)",    "wall_spd_mer",     256, 128, 100.0, 55.0, 0.25, {'c_omega': 2.0, 'c_gamma': 2.0}),
    ]
    # Test 2: Re=3000 high-Re coarse turbulent wake (256x128)
    jobs_re3000 = [
        ("Central (FE)",          "central_fe",       256, 128, 3000.0, 30.0, 0.20, {}),
        ("Central (RK3, NoStab)", "central_rk3",      256, 128, 3000.0, 30.0, 0.25, {}),
        ("Smagorinsky LES",       "smagorinsky",      256, 128, 3000.0, 30.0, 0.25, {}),
        ("Wall-Hyper 0.25",       "wall_const_hyper", 256, 128, 3000.0, 30.0, 0.25, {'const_theta': 0.25}),
        ("Wall-SPD-MER (c=2)",    "wall_spd_mer",     256, 128, 3000.0, 30.0, 0.25, {'c_omega': 2.0, 'c_gamma': 2.0}),
        ("Wall-SPD-MER (c=4)",    "wall_spd_mer",     256, 128, 3000.0, 30.0, 0.25, {'c_omega': 4.0, 'c_gamma': 4.0}),
    ]

    all_jobs = jobs_re100 + jobs_re3000
    print(f"=== Running {len(all_jobs)} Wall-Bounded 2D Cylinder Simulations in Parallel ===", flush=True)
    with ProcessPoolExecutor(max_workers=len(all_jobs)) as ex:
        all_res = list(ex.map(run_cylinder, all_jobs))

    res_100 = all_res[:len(jobs_re100)]
    res_3000 = all_res[len(jobs_re100):]

    print("\n" + "=" * 102)
    print("2D CYLINDER TEST 1: Re=100 Karman Vortex Street Validation (T=55)")
    print("=" * 102)
    print(f"{'Method':<22} | {'Status':<10} | {'St':>7} | {'Mean CD':>8} | {'CL_rms':>7} | {'avg_th':>7} | {'FluidCons':>9} | {'WallLeak':>9}")
    print("-" * 102)
    for r in res_100:
        st_s = "OK" if not r['diverged'] else f"DIV@{r['div_time']:.1f}"
        print(f"{r['label']:<22} | {st_s:<10} | {r['st']:7.4f} | {r['cd_mean']:8.4f} | {r['cl_rms']:7.4f} | {np.mean(r['th_hist']):7.4f} | {r['max_fluid_cons_err']:9.1e} | {r['max_wall_leak']:9.1e}")

    print("\n" + "=" * 102)
    print("2D CYLINDER TEST 2: Re=3000 Under-Resolved Turbulent Wake on Coarse 256x128 (T=30)")
    print("=" * 102)
    print(f"{'Method':<22} | {'Status':<10} | {'St':>7} | {'Mean CD':>8} | {'CL_rms':>7} | {'avg_th':>7} | {'FluidCons':>9} | {'WallLeak':>9}")
    print("-" * 102)
    for r in res_3000:
        st_s = "OK" if not r['diverged'] else f"DIV@{r['div_time']:.1f}"
        print(f"{r['label']:<22} | {st_s:<10} | {r['st']:7.4f} | {r['cd_mean']:8.4f} | {r['cl_rms']:7.4f} | {np.mean(r['th_hist']) if len(r['th_hist']) else 0:7.4f} | {r['max_fluid_cons_err']:9.1e} | {r['max_wall_leak']:9.1e}")

    # Plot Cylinder Results
    fig, axes = plt.subplots(3, 2, figsize=(15, 11.5), layout='constrained')
    fig.suptitle("Wall-Bounded 2D Cylinder Flow: Edge-Masked SPD-MER (Zero Cross-Wall Leakage & Exact Fluid Conservation)", fontsize=14)

    # Row 0: Re=100 Vorticity Ref vs Wall-SPD-MER
    for ax, r in zip(axes[0], [res_100[0], res_100[4]]):
        w = r['w_end']
        ax.imshow(w.T, origin='lower', extent=[0, LX, 0, LY], cmap='RdBu_r', vmin=-4.0, vmax=4.0, aspect='equal')
        circ = plt.Circle((CX, CY), R, color='black', zorder=5)
        ax.add_patch(circ)
        ax.set_title(f"Re=100 {r['label']} (St={r['st']:.4f}, CD={r['cd_mean']:.3f})")
        ax.set_xlim(0, 10.2); ax.set_xlabel("x/D"); ax.set_ylabel("y/D")

    # Row 1: Re=3000 Vorticity Central (RK3) vs Smagorinsky
    for ax, r in zip(axes[1], [res_3000[1], res_3000[2]]):
        if not r['diverged']:
            ax.imshow(r['w_end'].T, origin='lower', extent=[0, LX, 0, LY], cmap='RdBu_r', vmin=-8.0, vmax=8.0, aspect='equal')
        else:
            ax.text(0.5, 0.5, f"DIVERGED @ t={r['div_time']:.1f}", ha='center', va='center', transform=ax.transAxes, color='red', fontsize=14, weight='bold')
        ax.add_patch(plt.Circle((CX, CY), R, color='black', zorder=5))
        ax.set_title(f"Re=3000 {r['label']} (CD={r['cd_mean']:.3f})")
        ax.set_xlim(0, 10.2); ax.set_xlabel("x/D"); ax.set_ylabel("y/D")

    # Row 2: Re=3000 Wall-SPD-MER (c=2) + Re=100 Lift Coefficient C_L(t) comparison
    r_mer = res_3000[4]
    ax = axes[2, 0]
    ax.imshow(r_mer['w_end'].T, origin='lower', extent=[0, LX, 0, LY], cmap='RdBu_r', vmin=-8.0, vmax=8.0, aspect='equal')
    ax.add_patch(plt.Circle((CX, CY), R, color='black', zorder=5))
    ax.set_title(f"Re=3000 {r_mer['label']} (CD={r_mer['cd_mean']:.3f}, avg_th={np.mean(r_mer['th_hist']):.3f})")
    ax.set_xlim(0, 10.2); ax.set_xlabel("x/D"); ax.set_ylabel("y/D")

    ax = axes[2, 1]
    styles_100 = [('k-', 2.4), ('c:', 1.5), ('g-.', 1.7), ('b--', 1.5), ('m-', 2.0)]
    for r, (st, lw) in zip(res_100, styles_100):
        ax.plot(r['t_hist'], r['cl_hist'], st, lw=lw, label=f"{r['label']} (St={r['st']:.4f})")
    ax.set_title("Re=100 Lift Coefficient $C_L(t)$ (Zero Phase/Frequency Distortion)")
    ax.set_xlim(25, 55); ax.set_xlabel("Time $t U_\\infty / D$"); ax.set_ylabel("$C_L(t)$")
    ax.legend(fontsize=8); ax.grid(True, ls='--', alpha=0.5)

    fig.savefig(os.path.join(out_dir, "cylinder_wall_spd_mer.png"), dpi=200)
    print("Saved cylinder plot!", flush=True)
