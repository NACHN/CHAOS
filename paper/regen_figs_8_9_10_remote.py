import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.environ.get("CHAOS_FIG_DIR", "/tmp/chaos_paper_figs")
TGV_DIR = os.environ.get("CHAOS_TGV_DIR", "/tmp/chaos_tgv_bench")
ABLATION_DIR = os.environ.get("CHAOS_ABLATION_DIR", "/tmp/chaos_ablation")
os.makedirs(OUT, exist_ok=True)

# Load official 512^3 DNS (Dairay et al. JCP 2017)
d512 = np.loadtxt(os.path.join(TGV_DIR, "TGV_Re1600_ref512.dat"), comments="#")
t512, E512, eps512 = d512[:, 0], d512[:, 1], d512[:, 2]

# Load converged 256^3 pseudo-spectral DNS (k_max = 85, k_max * eta ~ 1.00)
d256 = np.load(os.path.join(TGV_DIR, "dns_tgv3d_256_Re1600.npz"))
t256, E256, eps256 = d256["t_hist"], d256["E_hist"], d256["eps_t"]
k256_9, E256_9 = d256["k_t9"], d256["E_t9"]
k256_15, E256_15 = d256["k_t15"], d256["E_t15"]

# Load cached 4th-order 64^3 + 128^3 3D TGV results
cached_4th = np.load(os.path.join(TGV_DIR, "tgv3d_4th_all_cached.npy"), allow_pickle=True).item()["results"]
by_lbl = {r["label"]: r for r in cached_4th}

NU = 1.0 / 1600.0


def eps_curve(r):
    return -np.gradient(r["E"], r["t"])


# ==============================================================================
# FIGURE 8: 4th-Order 3D TGV (Re=1600, 64^3) vs Official 512^3 & 256^3 DNS
# ==============================================================================
styles = [
    ("4th Central (No Stab)",         "4th Central (No Stab)",        "c:",         1.6),
    ("4th + Dyn Smagorinsky",         "4th + Dyn Smagorinsky",        "g-.",        1.8),
    ("4th + Sigma LES",               "4th + Sigma LES",              "b--",        1.8),
    ("4th + Vreman LES",              "4th + Vreman LES",             "tab:brown",  1.6),
    ("4th + Fixed-Rate Hyper8 (15)",  r"4th + Fixed-Rate $H_4^2$ ($\chi_0=15$)", "gray", 1.6),
    ("4th + CHAOS-8 EMA (c=3)",       "4th + CHAOS-8 EMA ($c=3$)",    "m-",         2.3),
    ("4th + CHAOS-8 JVP (c=4)",       "4th + CHAOS-8 JVP ($c=4$)",    "darkorange", 2.1),
]

fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), layout="constrained")
fig.suptitle(r"4th-Order 3D Taylor-Green Vortex ($Re=1600$, $64^3$): CHAOS-8 vs. Modern LES & Converged $512^3$/$256^3$ DNS",
             fontsize=14, fontweight="bold")

ax = axes[0, 0]
ax.plot(t512, eps512, "k-", lw=2.8, label=r"DNS $512^3$ (Dairay et al. 2017)")
ax.plot(t256, eps256, color="#444444", ls="--", lw=1.6, alpha=0.85, label=r"Spectral DNS $256^3$ ($k_{\max}=85$)")
for key, disp, st, lw in styles:
    r = by_lbl[key]
    ax.plot(r["t"], eps_curve(r), st, lw=lw, label=disp)
ax.set_title(r"(a) Kinetic Energy Dissipation Rate $\varepsilon(t) = -\mathrm{d}E/\mathrm{d}t$", fontsize=11.5)
ax.set_xlabel("Time $t$"); ax.set_ylabel(r"$-\mathrm{d}E/\mathrm{d}t$")
ax.set_xlim(0, 20); ax.set_ylim(0, 0.0165)
ax.legend(fontsize=8.2, loc="upper right"); ax.grid(True, ls="--", alpha=0.45)

ax = axes[0, 1]
ax.plot(t512, E512, "k-", lw=2.8, label=r"DNS $512^3$ (Dairay et al. 2017)")
ax.plot(t256, E256, color="#444444", ls="--", lw=1.6, alpha=0.85, label=r"Spectral DNS $256^3$")
for key, disp, st, lw in styles:
    r = by_lbl[key]
    ax.plot(r["t"], r["E"], st, lw=lw, label=disp)
ax.set_title(r"(b) Total Kinetic Energy $E(t)$", fontsize=11.5)
ax.set_xlabel("Time $t$"); ax.set_ylabel(r"$E(t)$")
ax.set_xlim(0, 20); ax.set_ylim(0.01, 0.13)
ax.legend(fontsize=8.2, loc="upper right"); ax.grid(True, ls="--", alpha=0.45)

k_kol = np.array([4.0, 26.0])
m256 = k256_9 <= 80
for ax, tk, Ek, dk, dE, title in [
    (axes[1, 0], "k_t9",  "E_t9",  k256_9[m256],  E256_9[m256],  r"(c) 3D Energy Spectrum $E(k)$ at Peak ($t=9$)"),
    (axes[1, 1], "k_t15", "E_t15", k256_15[m256], E256_15[m256], r"(d) 3D Energy Spectrum $E(k)$ Developed ($t=15$)"),
]:
    ax.loglog(dk, dE, "k-", lw=2.8, label=r"Spectral DNS $256^3$ ($k_{\max}=85$)")
    ax.loglog(k_kol, 0.22 * (k_kol / 4.0)**(-5.0 / 3.0) * dE[3], "k:", lw=1.4, alpha=0.7, label=r"$k^{-5/3}$")
    for key, disp, st, lw in styles:
        r = by_lbl[key]
        ax.loglog(r[tk], r[Ek], st, lw=lw, label=disp)
    ax.set_title(title, fontsize=11.5)
    ax.set_xlabel(r"Wavenumber $k$"); ax.set_ylabel(r"$E(k)$")
    ax.set_xlim(1, 64); ax.set_ylim(1e-7, 1e-1)
    ax.legend(fontsize=8.0, loc="lower left"); ax.grid(True, which="both", ls="--", alpha=0.45)

fig.savefig(os.path.join(OUT, "fig8_tgv3d_4th_order.png"), dpi=220)
plt.close(fig)
print("Saved fig8_tgv3d_4th_order.png", flush=True)


# ==============================================================================
# FIGURE 9: 3D TGV Dissipation Budget & Grid Convergence (64^3 -> 128^3 -> 512^3 DNS)
# ==============================================================================
r64_c = by_lbl["4th + CHAOS-8 EMA (c=3)"]
r128_c = by_lbl["4th + CHAOS-8 EMA (c=3) [128^3]"]
r64_sig = by_lbl["4th + Sigma LES"]

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), layout="constrained")
fig.suptitle(r"3D Taylor-Green Vortex ($Re=1600$): Dissipation Budget & Grid Convergence ($64^3 \to 128^3 \to 512^3$ DNS)",
             fontsize=13.5, fontweight="bold")

# (a) Total dissipation convergence
ax = axes[0]
ax.plot(t512, eps512, "k-", lw=2.8, label=r"DNS $512^3$ (Dairay et al. 2017)")
ax.plot(t256, eps256, color="#555555", ls=":", lw=1.8, label=r"Spectral DNS $256^3$")
ax.plot(r64_sig["t"], eps_curve(r64_sig), "b--", lw=1.7, label=r"$64^3$ Sigma LES")
ax.plot(r64_c["t"], eps_curve(r64_c), "m-.", lw=2.0, label=r"$64^3$ CHAOS-8 EMA ($L^2=8.67\times 10^{-4}$)")
ax.plot(r128_c["t"], eps_curve(r128_c), "r-", lw=2.4, label=r"$128^3$ CHAOS-8 EMA ($L^2=3.02\times 10^{-4}$)")
ax.set_title(r"(a) Total Dissipation $\varepsilon_{\mathrm{tot}}(t) = -\mathrm{d}E/\mathrm{d}t$", fontsize=11)
ax.set_xlabel("Time $t$"); ax.set_ylabel(r"$\varepsilon(t)$")
ax.set_xlim(0, 20); ax.set_ylim(0, 0.0175)
ax.legend(fontsize=7.8, loc="upper right"); ax.grid(True, ls="--", alpha=0.45)

# (b) Resolved viscous vs CHAOS/SGS sink
ax = axes[1]
eps_sgs_sig = np.maximum(0.0, eps_curve(r64_sig) - 2.0 * NU * r64_sig["Z"])
ax.plot(r64_sig["t"], eps_sgs_sig, "b--", lw=1.7, label=r"$64^3$ Sigma $\varepsilon_{\mathrm{SGS}}$ (early onset $t\approx 2$)")
ax.plot(r64_c["t"], r64_c["eps_stab"], "m-", lw=2.2,
        label=rf"$64^3$ $\varepsilon_{{\mathrm{{CHAOS}}}}$ (mean={np.mean(r64_c['eps_stab']):.5f})")
ax.plot(r128_c["t"], r128_c["eps_stab"], "r-", lw=2.3,
        label=rf"$128^3$ $\varepsilon_{{\mathrm{{CHAOS}}}}$ (mean={np.mean(r128_c['eps_stab']):.5f}, $3.2\times\downarrow$)")
ax.plot(r128_c["t"], 2.0 * NU * r128_c["Z"], "k:", lw=1.8, label=r"$128^3$ Resolved $2\nu\zeta(t)$")
ax.axvspan(0, 3.8, color="gold", alpha=0.14, label=r"Laminar window ($\varepsilon_{\mathrm{CHAOS}}\approx 0$)")
ax.set_title(r"(b) Dissipation Budget: Resolved $2\nu\zeta$ vs. Subgrid Sink", fontsize=11)
ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Dissipation rate")
ax.set_xlim(0, 20); ax.set_ylim(0, 0.011)
ax.legend(fontsize=8.0, loc="upper right"); ax.grid(True, ls="--", alpha=0.45)

# (c) 3D spectrum convergence at t=9
ax = axes[2]
ax.loglog(k256_9[m256], E256_9[m256], "k-", lw=2.8, label=r"Spectral DNS $256^3$ ($k_{\max}=85$)")
ax.loglog(k_kol, 0.22 * (k_kol / 4.0)**(-5.0 / 3.0) * E256_9[3], "k:", lw=1.4, alpha=0.7, label=r"$k^{-5/3}$")
ax.loglog(r64_sig["k_t9"], r64_sig["E_t9"], "b--", lw=1.7, label=r"$64^3$ Sigma LES")
ax.loglog(r64_c["k_t9"], r64_c["E_t9"], "m-.", lw=2.0, label=r"$64^3$ CHAOS-8 EMA")
ax.loglog(r128_c["k_t9"], r128_c["E_t9"], "r-", lw=2.4, label=r"$128^3$ CHAOS-8 EMA")
ax.set_title(r"(c) 3D Energy Spectrum $E(k)$ at Peak ($t=9$)", fontsize=11)
ax.set_xlabel(r"Wavenumber $k$"); ax.set_ylabel(r"$E(k)$")
ax.set_xlim(1, 80); ax.set_ylim(1e-7, 1e-1)
ax.legend(fontsize=8.2, loc="lower left"); ax.grid(True, which="both", ls="--", alpha=0.45)

fig.savefig(os.path.join(OUT, "fig9_tgv3d_budget_conv.png"), dpi=220)
plt.close(fig)
print("Saved fig9_tgv3d_budget_conv.png", flush=True)


# ==============================================================================
# FIGURE 10: Same-Operator Ablation — Isolating Pillar 2 (MER Adaptivity) from Pillar 1 (H_4^2)
# ==============================================================================
abl = np.load(os.path.join(ABLATION_DIR, "ablation_mer_vs_static_all.npy"), allow_pickle=True).item()
res_3d = abl["res_3d"]
res_2d = abl["res_2d"]

t_grid_1600 = np.linspace(0.5, 19.5, 191)
eps512_g = np.interp(t_grid_1600, t512, eps512)
lam_mask = t_grid_1600 <= 4.0


def find_3d(tag, lbl):
    return [x for x in res_3d if x["tag"] == tag and x["label"] == lbl][0]


fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), layout="constrained")
fig.suptitle(r"Same-Operator Ablation ($H_4\Theta H_4$ Fixed): Isolating MER Curvature Adaptivity $\Theta_\ell(\mathbf{x},t)$ from Static Hyper-Dissipation",
             fontsize=13.5, fontweight="bold")

# Panel (a): dt-Invariance Stress Test (CFL = 0.30 -> 0.15 -> 0.05)
ax = axes[0, 0]
cfls = [0.30, 0.15, 0.05]
cfl_labels = ["0.30\n($\\Delta t=0.029$)", "0.15\n($\\Delta t=0.015$)", "0.05\n($\\Delta t=0.005$)"]
x_pos = np.arange(len(cfls))
for lbl, disp, col, mk, ls in [
    ("Static-Theta (0.30)", r"Static-$\theta$ ($\theta_0=0.30$)", "tab:red",    "s", "--"),
    ("Fixed-Rate (chi=15)", r"Fixed-Rate ($\chi_0=15\ \mathrm{s}^{-1}$)", "tab:blue",   "^", "-."),
    ("CHAOS-8 EMA (c=3)",   r"CHAOS-8 EMA ($c=3$)",               "m",          "o", "-"),
    ("CHAOS-8 JVP (c=4)",   r"CHAOS-8 JVP ($c=4$)",               "darkorange", "D", "-"),
]:
    lams = []
    for cfl in cfls:
        r = find_3d(f"T1_CFL{cfl:.2f}", lbl)
        eg = np.interp(t_grid_1600, r["t"], eps_curve(r))
        lams.append(float(np.sqrt(np.mean((eg[lam_mask] - eps512_g[lam_mask])**2))) * 1e5)
    ax.plot(x_pos, lams, color=col, marker=mk, ls=ls, lw=2.3, ms=7.5, label=disp)
ax.annotate(r"Static-$\theta$: $+121\%$ drift" "\n" r"($E(20): 0.0178 \to 0.0207$)",
            xy=(2, 19.8), xytext=(0.95, 17.5),
            arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.4),
            fontsize=9, color="tab:red", fontweight="bold")
ax.set_xticks(x_pos); ax.set_xticklabels(cfl_labels)
ax.set_xlabel(r"CFL number ($6\times$ reduction in $\Delta t$)")
ax.set_ylabel(r"Laminar Transition Error ($t \leq 4$) [$\times 10^{-5}$]")
ax.set_title(r"(a) $\Delta t$-Invariance Stress Test ($64^3, Re=1600$): Static-$\theta$ Fails", fontsize=11.5)
ax.set_ylim(4, 22)
ax.legend(fontsize=8.5, loc="upper left"); ax.grid(True, ls="--", alpha=0.45)

# Panel (b): Velocity-Scale Dynamic Similarity (U0 = 0.2, 1.0, 5.0, Re=1600 fixed!)
ax = axes[0, 1]
u0s = [0.2, 1.0, 5.0]
u0_tags = ["T2_U0.2", "T1_CFL0.30", "T2_U5.0"]
u0_labels = ["$U_0 = 0.2$\n($5\\times$ slower)", "$U_0 = 1.0$\n(nominal)", "$U_0 = 5.0$\n($5\\times$ faster)"]
x_pos = np.arange(len(u0s))
for lbl, disp, col, mk, ls in [
    ("Static-Theta (0.30)", r"Static-$\theta$ ($\theta_0=0.30$)", "tab:red",    "s", "--"),
    ("Fixed-Rate (chi=15)", r"Fixed-Rate ($\chi_0=15\ \mathrm{s}^{-1}$)", "tab:blue",   "^", "-."),
    ("CHAOS-8 EMA (c=3)",   r"CHAOS-8 EMA ($c=3$)",               "m",          "o", "-"),
    ("CHAOS-8 JVP (c=4)",   r"CHAOS-8 JVP ($c=4$)",               "darkorange", "D", "-"),
]:
    l2s = []
    for tag in u0_tags:
        r = find_3d(tag, lbl)
        eg = np.interp(t_grid_1600, r["t"], eps_curve(r))
        l2s.append(float(np.sqrt(np.mean((eg - eps512_g)**2))) * 1e4)
    ax.plot(x_pos, l2s, color=col, marker=mk, ls=ls, lw=2.3, ms=7.5, label=disp)
ax.annotate(r"Fixed-Rate $\chi_0$: $+27\%$ error," "\n" r"$\bar{\theta}: 0.69 \to 0.08$ ($E^*=0.0154$)",
            xy=(2, 10.5), xytext=(0.65, 10.1),
            arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.4),
            fontsize=9, color="tab:blue", fontweight="bold")
ax.annotate(r"CHAOS-8 EMA/JVP: $0.000\%$ drift" "\n" r"(exact dynamic similarity)",
            xy=(1, 8.23), xytext=(0.55, 7.35),
            arrowprops=dict(arrowstyle="->", color="darkorange", lw=1.4),
            fontsize=9, color="#b35900", fontweight="bold")
ax.set_xticks(x_pos); ax.set_xticklabels(u0_labels)
ax.set_xlabel(r"Velocity scale $U_0$ (fixed $Re=1600$, zero retuning)")
ax.set_ylabel(r"Dimensionless $L^2(\varepsilon^*)$ Error [$\times 10^{-4}$]")
ax.set_title(r"(b) Velocity-Scale Dynamic Similarity ($25\times$ span): Fixed-Rate Fails", fontsize=11.5)
ax.set_ylim(7.0, 11.2)
ax.legend(fontsize=8.5, loc="upper left"); ax.grid(True, ls="--", alpha=0.45)

# Panel (c): Cross-Reynolds Zero-Tuning — Inviscid 3D Euler (Re = inf, t=15 spectrum) + Mean Theta inset
ax = axes[1, 0]
for lbl, disp, col, ls, lw in [
    ("4th Central (No Stab)", "4th Central (Thermalizes, ThermR=20.9)", "c",          ":",  1.8),
    ("Fixed-Rate (chi=2)",    r"Fixed-Rate ($\chi_0=2$, ThermR=0.259)",  "tab:green",  "-.", 1.7),
    ("Fixed-Rate (chi=15)",   r"Fixed-Rate ($\chi_0=15$, ThermR=0.024)", "tab:blue",   "--", 1.7),
    ("CHAOS-8 EMA (c=3)",     r"CHAOS-8 EMA ($c=3$, ThermR=0.062)",      "m",          "-",  2.3),
    ("CHAOS-8 JVP (c=4)",     r"CHAOS-8 JVP ($c=4$, ThermR=0.030)",      "darkorange", "-",  2.2),
]:
    r = find_3d("T3_ReInf", lbl)
    ax.loglog(r["k_t15"], r["E_t15"], color=col, ls=ls, lw=lw, label=disp)
k_ref = np.array([3.0, 22.0])
ax.loglog(k_ref, 0.015 * (k_ref / 3.0)**(-5.0 / 3.0), "k:", lw=1.5, alpha=0.7, label=r"$k^{-5/3}$")
ax.set_title(r"(c) Inviscid 3D Euler Breakdown ($Re=\infty$, $64^3$, $t=15$, Zero Retuning)", fontsize=11.5)
ax.set_xlabel(r"Wavenumber $k$"); ax.set_ylabel(r"$E(k)$")
ax.set_xlim(1, 32); ax.set_ylim(1e-6, 1e-1)
ax.legend(fontsize=8.2, loc="lower left"); ax.grid(True, which="both", ls="--", alpha=0.45)

# Panel (d): Cross-Re Auto-Adaptation of Mean Theta (Re=100 -> Re=1600 -> Re=inf) & Re=100 Spurious Dissipation
ax = axes[1, 1]
regimes = ["$Re=100$\n(Laminar)", "$Re=1600$\n(Transitional)", "$Re=\\infty$\n(Inviscid Euler)"]
rtags = ["T3_Re100", "T1_CFL0.30", "T3_ReInf"]
xr = np.arange(3)
for lbl, disp, col, mk, ls in [
    ("Static-Theta (0.30)", r"Static-$\theta$ (0.30): flat $\bar{\theta}=0.30$", "tab:red",    "s", "--"),
    ("Fixed-Rate (chi=15)", r"Fixed-Rate (15): flat $\bar{\theta}=0.30$",        "tab:blue",   "^", "-."),
    ("CHAOS-8 EMA (c=3)",   r"CHAOS-8 EMA ($c=3$): $0.135 \to 0.213 \to 0.247$", "m",          "o", "-"),
    ("CHAOS-8 JVP (c=4)",   r"CHAOS-8 JVP ($c=4$): $0.132 \to 0.253 \to 0.294$", "darkorange", "D", "-"),
]:
    ths = [float(np.mean(find_3d(tg, lbl)["th"])) for tg in rtags]
    ax.plot(xr, ths, color=col, marker=mk, ls=ls, lw=2.4, ms=8.0, label=disp)
ax.annotate(r"Auto-retreats at $Re=100$:" "\n" r"$4.2\times$ lower $\bar{\varepsilon}_{\mathrm{stab}}$ (EMA)" "\n" r"$2.1\times$ lower $\bar{\varepsilon}_{\mathrm{stab}}$ (JVP)",
            xy=(0, 0.135), xytext=(0.25, 0.05),
            arrowprops=dict(arrowstyle="->", color="m", lw=1.4),
            fontsize=8.8, color="#800080", fontweight="bold")
ax.set_xticks(xr); ax.set_xticklabels(regimes)
ax.set_xlabel(r"Flow Regime (Single Fixed Parameter Across All $Re$)")
ax.set_ylabel(r"Mean Stabilizer Gain $\bar{\theta}$")
ax.set_title(r"(d) Cross-Reynolds Self-Adaptation of $\bar{\theta}$ (Zero Retuning)", fontsize=11.5)
ax.set_ylim(0.0, 0.44)
ax.legend(fontsize=8.1, loc="upper left"); ax.grid(True, ls="--", alpha=0.45)

fig.savefig(os.path.join(OUT, "fig10_ablation_mer_vs_static.png"), dpi=220)
plt.close(fig)
print("Saved fig10_ablation_mer_vs_static.png", flush=True)
