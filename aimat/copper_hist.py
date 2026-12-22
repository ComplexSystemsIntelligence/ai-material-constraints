"""Historical reconstruction of the refined-copper cycle (annual data, quarterly steps)
and staged calibration with a held-out period."""
import numpy as np
from .cohorts import Cohort, weibull_survival
from .supply import CopperCycle


def quarterly(x):
    """Annual flow -> quarterly flow (kt per quarter), piecewise constant."""
    return np.repeat(np.asarray(x, float) / 4.0, 4)


def interp_q(years, vals, T, y0):
    """Annual level -> quarterly level by linear interpolation at quarter mid-points."""
    tq = y0 + (np.arange(T) + 0.5) / 4.0
    return np.interp(tq, np.asarray(years, float) + 0.5, np.asarray(vals, float))


def build_cohorts(use_hist_annual, groups, T, shape=3.0):
    """In-use cohorts per end-use group from annual additions to use (kt/yr)."""
    out = {}
    hq = quarterly(use_hist_annual)
    for g, (share, life) in groups.items():
        out[g] = Cohort(share * hq, T, weibull_survival(len(hq) + T + 2, life * 4.0, shape))
    return out


def run_history(par, D, y0, y1, groups, closed=True):
    """Simulate y0..y1 (inclusive). D: dict of annual pandas Series indexed by year.
    closed=True: price, stocks, usage, capacity and scrap are all simulated; only the
    activity driver, the utilisation trend and the initial states are data."""
    T = (y1 - y0 + 1) * 4
    yrs = np.arange(y0, y1 + 1)
    Pn = par["P_ref"]
    drv = interp_q(D["iva"].index.values, D["iva"].values, T, y0)
    tt = (np.arange(T) + 0.5) / 4.0
    D0 = np.exp(par["a_d"] + par["gamma"] * np.log(drv) + par["lam"] * tt) / 4.0          # kt per quarter at P = 1
    u_ref = par["u0"] * np.exp(par["g_u"] * tt)
    M0 = D["mine_cap"].loc[y0] / 4.0
    use_pre = D["use_long"].loc[: y0 - 1].values
    coh = build_cohorts(use_pre, groups, T, par.get("shape", 3.0))
    pre_P = D["price"].loc[: y0 - 1].values / Pn
    p = dict(M_exo=M0 * np.exp(par["g_M"] * tt), u_ref=u_ref, rho_sec=par["rho_sec"], lnP_hist=np.log(np.repeat(pre_P, 4)),
             P0=D["price"].loc[y0 - 1] / Pn, Pd0=par.get("Pd0", np.mean(pre_P[-8:])), eps_K=par["eps_K"], eps_u=par["eps_u"],
             tau_d_q=par["tau_d_q"], tau_brown_q=par["tau_brown_q"], tau_green_q=par["tau_green_q"], share_brown=par["share_brown"],
             prim_yield=par["prim_yield"], eps_chi=par.get("eps_chi", 0.0), u_max=par.get("u_max", 0.97), closure=par.get("closure", "level"),
             price_A=par["price_A"], price_b=par["price_b"], tau_P_q=par.get("tau_P_q", 2.0), beta=par.get("beta", 0.0), cov_star=par.get("cov_star", 0.3))
    cu = CopperCycle(T, p)
    I = D["stocks"].loc[y0 - 1]
    obsP = np.repeat(D["price"].loc[y0:y1].values / Pn, 4)
    out = {k: np.zeros(T) for k in ("usage", "mine", "sec", "refined", "P", "I", "cap", "eol")}
    for t in range(T):
        if not closed:
            cu.P = obsP[t]; cu.price = cu.P
        req = D0[t] * cu.P ** (-par["eps_s"]) * cu.Pd ** (-(par["eps_l"] - par["eps_s"]))
        eol = sum(c.outflow(t) for c in coh.values())
        S = cu.inflow(t, req, I, eol_outflow=eol)
        use = min(req, I + S)
        I = I + S - use
        for g, (share, life) in groups.items():
            coh[g].add(t, share * use)
        cu.update(t, requested=req, inventory=I)
        if not closed:
            cu.P = obsP[t]; cu.lnP[cu.h + t] = np.log(obsP[t])
        for k, v in zip(out, (use, cu._f[0], cu._f[1], S, cu.rec["P"][t] if closed else obsP[t], I, cu.rec["M"][t], eol)):
            out[k][t] = v
    A = lambda x: x.reshape(-1, 4).sum(axis=1)
    res = dict(year=yrs, usage=A(out["usage"]), mine=A(out["mine"]), sec=A(out["sec"]), refined=A(out["refined"]),
               price=out["P"].reshape(-1, 4).mean(axis=1) * Pn, stocks=out["I"][3::4], cap=out["cap"].reshape(-1, 4).mean(axis=1) * 4.0,
               eol=A(out["eol"]), inuse=np.array([sum(c.stock(t) for c in coh.values()) for t in range(3, T, 4)]))
    res["_cu"] = cu
    return res


def fit_metrics(sim, D, y0, y1, keys=("usage", "mine", "sec", "price", "stocks", "cap")):
    """Mean absolute percentage error and Theil's U1 per variable over [y0, y1]."""
    obs_map = dict(usage="usage", mine="mine", sec="sec", price="price", stocks="stocks", cap="mine_cap")
    m = (sim["year"] >= y0) & (sim["year"] <= y1)
    out = {}
    for k in keys:
        o = D[obs_map[k]].loc[y0:y1].values; s = sim[k][m]
        mape = float(np.mean(np.abs(s / o - 1)))
        u1 = float(np.sqrt(np.mean((s - o) ** 2)) / (np.sqrt(np.mean(s ** 2)) + np.sqrt(np.mean(o ** 2))))
        out[k] = (round(mape, 4), round(u1, 4))
    return out
