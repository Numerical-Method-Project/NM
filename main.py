"""Member H: runs the whole chain A -> G on the team dataset.

    python main.py

Scenario: server power draw during a load ramp-up (see data/DATA_CARD.md).
Decision question: when does the server reach the 350 W service limit,
how much energy has it used, and what will it draw later?
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nm import (bisection, central_diff, compare_with_exact, error_report, fit_line, h_study,
                interpolate, load_series, newton, rate_of_change, simpson, solve_euler,
                solve_rk4, trapz)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")

P_MAX = 400.0            # W, rated maximum from the (simulated) data sheet
LIMIT = 350.0            # W, service limit we want to detect
REF_T, REF_P = 30, 366.166   # certified reference meter reading at t = 30 min
TOL_PCT = 5.0
FIT_T_MAX = 25           # use t <= 25 min for the exponential model (gap P_MAX-P still large)


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name), dpi=150)
    plt.close()


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    out = {}

    # ---------------- A: trust ----------------
    t, p_raw = load_series(os.path.join(HERE, "data", "data.csv"))
    valid = [(ti, pi) for ti, pi in zip(t, p_raw) if not math.isnan(pi)]
    out["A"] = {
        "n_points": len(t),
        "n_missing": len(t) - len(valid),
        "check": error_report(p_raw[REF_T], REF_P, TOL_PCT),
    }

    # ---------------- B: fill the gap ----------------
    vx = [v[0] for v in valid]
    vy = [v[1] for v in valid]
    p = list(p_raw)
    gap_idx = [i for i, v in enumerate(p_raw) if math.isnan(v)]
    out["B"] = {"filled": []}
    for i in gap_idx:
        r = interpolate(vx, vy, t[i])
        p[i] = r["value"]
        out["B"]["filled"].append({"t": t[i], "value": r["value"], "kind": r["kind"],
                                   "error_estimate": r["error_estimate"]})
    out["B"]["extrapolation_demo"] = interpolate(vx, vy, 50.0)
    out["B"]["extrapolation_demo"]["points_used"] = [list(q) for q in out["B"]["extrapolation_demo"]["points_used"]]

    # ---------------- C: trend + exponential model ----------------
    out["C"] = {"linear": fit_line(t, p, "min", "W")}
    tt = [ti for ti in t if ti <= FIT_T_MAX]
    ln_gap = [math.log(P_MAX - p[int(ti)]) for ti in tt]
    lin = fit_line(tt, ln_gap)
    tau = -1.0 / lin["b"]
    p0_fit = P_MAX - math.exp(lin["a"])
    out["C"]["model"] = {"tau_min": tau, "P0_W": p0_fit, "sse_log": lin["sse"], "r2_log": lin["r2"]}

    def model(x):
        return P_MAX - (P_MAX - p0_fit) * math.exp(-x / tau)

    def dmodel(x):
        return (P_MAX - p0_fit) / tau * math.exp(-x / tau)

    # ---------------- D: decision time ----------------
    def g(x):
        return model(x) - LIMIT

    bis = bisection(g, 0.0, 48.0, tol=1e-6)
    newt = newton(g, dmodel, 10.0, tol=1e-10)
    out["D"] = {"limit_W": LIMIT, "bisection": {k: v for k, v in bis.items() if k != "history"},
                "newton": {k: v for k, v in newt.items() if k != "history"}}
    t_star = newt["root"]
    exact_tstar = -tau * math.log((P_MAX - LIMIT) / (P_MAX - p0_fit))
    out["D"]["analytic_root_of_fitted_model"] = exact_tstar
    true_tstar = -15.0 * math.log((400.0 - 350.0) / (400.0 - 150.0))
    out["D"]["true_value_from_generator"] = true_tstar

    # ---------------- E: rate of change ----------------
    d_data = rate_of_change(p, 1.0)
    i_star = int(round(t_star))
    out["E"] = {
        "t_star": t_star,
        "rate_model_W_per_min": dmodel(t_star),
        "rate_data_central_W_per_min": d_data[i_star],
        "data_central_h5_W_per_min": (p[i_star + 5] - p[i_star - 5]) / 10.0,
        "central_diff_model_h1e-3": central_diff(model, t_star, 1e-3),
        "h_study": h_study(model, dmodel, t_star, [1e-1, 1e-5, 1e-13]),
    }

    # ---------------- F: energy ----------------
    tr = trapz(t, p)
    si = simpson(t, p)
    exact_int = P_MAX * 48.0 - (P_MAX - p0_fit) * tau * (1.0 - math.exp(-48.0 / tau))
    out["F"] = {
        "trapz_W_min": tr["value"], "simpson_W_min": si["value"],
        "trapz_err_est": tr["error_estimate"], "simpson_err_est": si["error_estimate"],
        "trapz_Wh": tr["value"] / 60.0, "simpson_Wh": si["value"] / 60.0,
        "model_integral_Wh": exact_int / 60.0,
        "diff_trapz_simpson_Wh": abs(tr["value"] - si["value"]) / 60.0,
    }

    # ---------------- G: ODE forecast ----------------
    def f_ode(_t, y):
        return (P_MAX - y) / tau

    def exact(x):
        return model(x)

    out["G"] = {"runs": []}
    sols = {}
    for h in (0.5, 0.1):
        for name, solver in (("Euler", solve_euler), ("RK4", solve_rk4)):
            s = solver(f_ode, 0.0, p0_fit, 48.0, h)
            c = compare_with_exact(s, exact)
            sols[(name, h)] = s
            out["G"]["runs"].append({"method": name, "h": h, "steps": s["steps"],
                                     "max_error_W": c["max_error"], "final_error_W": c["final_error"]})
    fc = solve_rk4(f_ode, 0.0, p0_fit, 60.0, 0.1)
    out["G"]["forecast_t60_W"] = fc["y"][-1]
    out["G"]["forecast_t60_exact_W"] = exact(60.0)

    # ---------------- figures ----------------
    plt.figure(figsize=(7, 4))
    plt.plot(t, p, "o-", ms=3, lw=1, label="readings (gap filled)")
    plt.plot(t[gap_idx[0]], p[gap_idx[0]], "rs", label="B: interpolated value")
    plt.plot(REF_T, REF_P, "g^", label="A: reference meter")
    plt.xlabel("time (min)"); plt.ylabel("power (W)"); plt.title("Server power draw"); plt.legend()
    savefig("fig1_data.png")

    plt.figure(figsize=(7, 4))
    plt.plot(t, p, "o", ms=3, label="data")
    plt.plot(t, out["C"]["linear"]["y_hat"], "r-", label=f"line: slope {out['C']['linear']['b']:.2f} W/min")
    plt.xlabel("time (min)"); plt.ylabel("power (W)"); plt.title("C: least-squares line"); plt.legend()
    savefig("fig2_linefit.png")

    xs = [i * 0.1 for i in range(0, 481)]
    plt.figure(figsize=(7, 4))
    plt.plot(xs, [model(x) for x in xs], label="fitted model")
    plt.axhline(LIMIT, color="r", ls="--", label="limit 350 W")
    plt.axvline(t_star, color="k", ls=":", label=f"t* = {t_star:.2f} min")
    plt.plot(t, p, "o", ms=3, alpha=0.5)
    plt.xlabel("time (min)"); plt.ylabel("power (W)"); plt.title("D: when is the limit reached?"); plt.legend()
    savefig("fig3_root.png")

    plt.figure(figsize=(6, 4))
    hs = [10 ** (-k / 2) for k in range(0, 27)]
    for key, lab in (("forward", "forward"), ("central", "central")):
        errs = [h_study(model, dmodel, t_star, [h, h, h])["rows"][0][key] for h in hs]
        plt.loglog(hs, [max(e, 1e-18) for e in errs], label=lab)
    plt.xlabel("h"); plt.ylabel("absolute error"); plt.title("E: truncation vs rounding"); plt.legend()
    savefig("fig4_hstudy.png")

    plt.figure(figsize=(7, 4))
    plt.fill_between(t, p, alpha=0.3)
    plt.plot(t, p, "k-", lw=1)
    plt.xlabel("time (min)"); plt.ylabel("power (W)")
    plt.title(f"F: energy = area = {out['F']['simpson_Wh']:.1f} Wh")
    savefig("fig5_energy.png")

    plt.figure(figsize=(7, 4))
    xs2 = [i * 0.1 for i in range(0, 481)]
    plt.plot(xs2, [exact(x) for x in xs2], "k-", label="exact")
    plt.plot(sols[("Euler", 0.5)]["t"], sols[("Euler", 0.5)]["y"], "--", label="Euler h=0.5")
    plt.plot(sols[("RK4", 0.5)]["t"], sols[("RK4", 0.5)]["y"], ":", label="RK4 h=0.5")
    plt.xlabel("time (min)"); plt.ylabel("power (W)"); plt.title("G: ODE solutions"); plt.legend()
    savefig("fig6_ode.png")

    # error plot for G
    plt.figure(figsize=(6, 4))
    for name in ("Euler", "RK4"):
        for h in (0.5, 0.1):
            s = sols[(name, h)]
            plt.semilogy(s["t"], [max(abs(y - exact(tk)), 1e-16) for tk, y in zip(s["t"], s["y"])],
                         label=f"{name} h={h}")
    plt.xlabel("time (min)"); plt.ylabel("absolute error (W)"); plt.title("G: error vs exact"); plt.legend()
    savefig("fig7_ode_error.png")

    with open(os.path.join(RES, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)

    # ---------------- console summary ----------------
    print("=" * 62)
    print("CSC4104 team tool: server power draw, ramp-up")
    print("=" * 62)
    print(f"A  {out['A']['check']['message']}  (reading {p_raw[REF_T]:.1f} W vs reference {REF_P} W)")
    f0 = out["B"]["filled"][0]
    print(f"B  missing t={f0['t']:.0f} min -> {f0['value']:.2f} W ({f0['kind']}, error est. {f0['error_estimate']:.2f} W)")
    ex = out["B"]["extrapolation_demo"]
    print(f"   t=50 min is {ex['kind']}: {ex['value']:.2f} W, error est. {ex['error_estimate']:.2f} W")
    lin = out["C"]["linear"]
    print(f"C  {lin['interpretation']}  SSE={lin['sse']:.1f}")
    print(f"   exponential model: tau={tau:.2f} min, P0={p0_fit:.1f} W")
    print(f"D  limit {LIMIT} W reached at t*={t_star:.3f} min "
          f"(bisection {bis['iterations']} it, Newton {newt['iterations']} it; true {true_tstar:.3f})")
    print(f"E  rate at t*: model {dmodel(t_star):.3f} W/min, data central diff (h=1) {d_data[i_star]:.3f} W/min, (h=5) {out['E']['data_central_h5_W_per_min']:.3f} W/min")
    for r in out["E"]["h_study"]["rows"]:
        print(f"   h={r['h']:.0e}  fwd err={r['forward']:.2e}  bwd err={r['backward']:.2e}  cen err={r['central']:.2e}")
    print(f"F  energy over 48 min: trapz {out['F']['trapz_Wh']:.2f} Wh, Simpson {out['F']['simpson_Wh']:.2f} Wh, "
          f"model {out['F']['model_integral_Wh']:.2f} Wh")
    for r in out["G"]["runs"]:
        print(f"G  {r['method']:5s} h={r['h']}: max error {r['max_error_W']:.3e} W")
    print(f"   forecast P(60) = {out['G']['forecast_t60_W']:.2f} W (exact of model {out['G']['forecast_t60_exact_W']:.2f})")
    return out


if __name__ == "__main__":
    main()
