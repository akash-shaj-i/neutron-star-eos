import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from src.eos import PolytropeEOS, M_SUN_KM
from src.tov import solve_star, tov_rhs

def main():
    eos = PolytropeEOS(K=100.0, gamma=2.0)
    eps_bench = 1.28e-3  # Benchmark central density [km^-2]

    # --- 1. Analytic Newtonian Lane-Emden (n = 1) Check ---
    R_analytic = np.sqrt(np.pi * eos.K / 2.0)
    newt_bench = solve_star(eps_bench, eos, relativistic=False, dr=1e-3)
    err_le = abs(newt_bench["R_km"] - R_analytic) / R_analytic

    # --- 2. SciPy solve_ivp Validation Check ---
    tov_bench = solve_star(eps_bench, eos, relativistic=True, dr=1e-3)
    r0 = 1e-5
    y0 = np.array([(4.0 / 3.0) * np.pi * (r0 ** 3) * eps_bench, eos.pressure(eps_bench)])

    def surface_event(r, y):
        return y[1]
    surface_event.terminal = True
    surface_event.direction = -1

    sol = solve_ivp(
        lambda r, y: tov_rhs(r, y, eos),
        (r0, 50.0),
        y0,
        events=surface_event,
        rtol=1e-10,
        atol=1e-12,
    )
    R_scipy = sol.t_events[0][0]
    M_scipy = sol.y_events[0][0][0] / M_SUN_KM
    err_scipy = abs(tov_bench["M_solar"] - M_scipy) / M_scipy

    print("=== LEVEL 1 VALIDATION ===")
    print(f"Lane-Emden Analytic R: {R_analytic:.6f} km | RK4 R: {newt_bench['R_km']:.6f} km (Rel Err: {err_le:.2e})")
    print(f"SciPy solve_ivp TOV M: {M_scipy:.6f} M_sun | RK4 M: {tov_bench['M_solar']:.6f} M_sun (Rel Err: {err_scipy:.2e})")

    # --- 3. Interior Profiles Plot (Newtonian vs Relativistic TOV) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    ax1.plot(newt_bench["r"], newt_bench["P"] * 1e4, "k--", lw=1.6, label="Newtonian")
    ax1.plot(tov_bench["r"], tov_bench["P"] * 1e4, "k-", lw=1.8, label="Relativistic (TOV)")
    ax1.set_xlabel("Radius $r$ [km]")
    ax1.set_ylabel(r"Pressure $P$ [$10^{-4}\ \mathrm{km}^{-2}$]")
    ax1.set_title("Interior Pressure Profile")
    ax1.legend(frameon=False)

    ax2.plot(newt_bench["r"], newt_bench["m_solar"], "k--", lw=1.6, label="Newtonian")
    ax2.plot(tov_bench["r"], tov_bench["m_solar"], "k-", lw=1.8, label="Relativistic (TOV)")
    ax2.set_xlabel("Radius $r$ [km]")
    ax2.set_ylabel(r"Enclosed Mass $m(r)$ [$M_\odot$]")
    ax2.set_title("Interior Mass Profile")
    ax2.legend(frameon=False)

    plt.tight_layout()
    plt.savefig("figures/level1_interior_profiles.png", dpi=300)
    plt.close()

    # --- 4. 100-Star Central Density Sweep & Exact M_max ---
    eps_grid = np.logspace(-4.0, -1.7, 100)
    R_newt, M_newt, R_tov, M_tov = [], [], [], []

    for ec in eps_grid:
        sn = solve_star(ec, eos, relativistic=False, dr=2e-3)
        st = solve_star(ec, eos, relativistic=True, dr=2e-3)
        R_newt.append(sn["R_km"])
        M_newt.append(sn["M_solar"])
        R_tov.append(st["R_km"])
        M_tov.append(st["M_solar"])

    res = minimize_scalar(
        lambda log_ec: -solve_star(10 ** log_ec, eos, relativistic=True, dr=1e-3)["M_solar"],
        bounds=(-3.5, -2.0),
        method="bounded",
        options={"xatol": 1e-9},
    )
    ec_max = 10 ** res.x
    star_max = solve_star(ec_max, eos, relativistic=True, dr=1e-3)
    print(f"Maximum TOV Mass: M_max = {star_max['M_solar']:.4f} M_sun at R = {star_max['R_km']:.4f} km (eps_c = {ec_max:.4e} km^-2)")

    # --- 5. M-R and M(eps_c) Plots ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    ax1.plot(R_newt, M_newt, "k--", lw=1.6, label="Newtonian")
    ax1.plot(R_tov, M_tov, "k-", lw=1.8, label="Relativistic (TOV)")
    ax1.scatter([star_max["R_km"]], [star_max["M_solar"]], color="black", zorder=5, label=rf"$M_{{\max}} = {star_max['M_solar']:.2f}\,M_\odot$")
    ax1.set_xlabel("Radius $R$ [km]")
    ax1.set_ylabel(r"Gravitational Mass $M$ [$M_\odot$]")
    ax1.set_ylim(0, 2.5)
    ax1.set_title("Mass–Radius Relation ($K=100, \Gamma=2$)")
    ax1.legend(frameon=False)

    ax2.plot(np.log10(eps_grid), M_newt, "k--", lw=1.6, label="Newtonian")
    ax2.plot(np.log10(eps_grid), M_tov, "k-", lw=1.8, label="Relativistic (TOV)")
    ax2.scatter([res.x], [star_max["M_solar"]], color="black", zorder=5)
    ax2.set_xlabel(r"$\log_{10}(\epsilon_c\ [\mathrm{km}^{-2}])$")
    ax2.set_ylabel(r"Gravitational Mass $M$ [$M_\odot$]")
    ax2.set_ylim(0, 2.5)
    ax2.set_title(r"Mass vs. Central Energy Density")
    ax2.legend(frameon=False)

    plt.tight_layout()
    plt.savefig("figures/level1_mr_sweep.png", dpi=300)
    plt.close()
    print("Saved plots to figures/level1_interior_profiles.png and figures/level1_mr_sweep.png")

if __name__ == "__main__":
    main()