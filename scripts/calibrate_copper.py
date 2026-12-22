"""Calibration and validation of the refined-copper cycle.

Calibration window 1997-2015, held-out window 2016-2025. Writes the forward parameter
sets, validation metrics, profiles, the synthetic-recovery table, the rolling-origin
back-test and the comparison of the two price closures to data/model/.

Everything that depends on the data or on the end of the calibration window is built by
`problem(Dh, YC)`, so that the same estimation runs on the observed series, on shorter
windows (rolling origin) and on fully synthetic series (recovery test)."""
import sys, pathlib, types
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from aimat.copper_hist import run_history, fit_metrics
from aimat.cohorts import delay_kernel

DM = "data/model"
H = pd.read_csv(f"{DM}/cu_history.csv", index_col=0)
MP = pd.read_csv(f"{DM}/model_parameters.csv", index_col=0)
mp = lambda k: float(MP.loc[k, "value"])
P_REF = float(H.loc[2025, "price_real2024"])
Y0, YC, Y1 = 1997, 2015, 2025
yrs = np.arange(Y0, Y1 + 1)
GROUPS = {g: (mp(f"share_{g}"), mp(f"life_{g}")) for g in ("building", "consumer", "transport", "infrastructure", "industrial", "other")}

# additions to use before 1960 are scaled from mine output with the 1960-1970 ratio of refined use to mine output
ratio = float((H.usage / H.mine).loc[1960:1970].mean())
use_long = H.usage.copy(); use_long.loc[1900:1959] = H.mine.loc[1900:1959] * ratio
DH = dict(iva=H.iva_real.dropna(), mine_cap=H.mine_cap.dropna(), price=H.price_real2024.dropna(), stocks=H.stocks_eoy.dropna(),
          usage=H.usage.dropna(), mine=H.mine, sec=H.ref_secondary.dropna(), use_long=use_long)
tau_d = 1.0 / mp("adj_demand")                       # years; Stuermer (2017) adjustment speed
TB, TG, SB = (mp("lead_decision") + mp("lead_construction")) * 4.0, 40.0, 0.5   # 3.8 yr after studies; 10 yr greenfield; equal shares

NAMES = ["eps_K", "eps_u", "eps_s", "eps_l", "eps_chi", "price_b", "lnA", "tau_P_q", "d_a"]
LO = np.array([0.16, 0.0, 0.02, 0.09, 0.0, 0.3, -3.0, 1.0, -0.05]); HI = np.array([0.85, 0.35, 0.40, 0.57, 0.6, 2.5, 1.0, 12.0, 0.05])
NAMES_R = ["eps_K", "eps_u", "eps_s", "eps_l", "eps_chi", "beta", "cov_star", "d_a"]         # rate closure: two price parameters in place of three
LO_R = np.array([0.16, 0.0, 0.02, 0.09, 0.0, 0.005, 0.15, -0.05]); HI_R = np.array([0.85, 0.35, 0.40, 0.57, 0.6, 1.0, 0.8, 0.05])
W = dict(usage=4.0, mine=4.0, sec=2.0, price=1.0, stocks=0.5)


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ b
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * r.var(ddof=X.shape[1]))
    return b, se, 1 - r.var() / y.var()


def kernel_q(tb, tg, sb):
    kb, kg = delay_kernel(tb, "erlang", 3), delay_kernel(tg, "erlang", 3)
    k = np.zeros(max(len(kb), len(kg))); k[: len(kb)] += sb * kb; k[: len(kg)] += (1 - sb) * kg
    return k


def problem(Dh, yc=YC):
    """Estimation problem for the series in `Dh` and a calibration window that ends in `yc`."""
    cal = yrs <= yc
    Pn = Dh["price"] / P_REF
    Pd = Pn.copy()
    for y in Pn.index[1:]:
        Pd.loc[y] = Pd.loc[y - 1] + (Pn.loc[y] - Pd.loc[y - 1]) / tau_d
    lnP = np.log(Pn)
    cov = (Dh["stocks"] / (Dh["usage"] / 4.0)).dropna()  # coverage in quarters of use
    cap = Dh["mine_cap"]; u_obs = (Dh["mine"] / Dh["mine_cap"]).dropna()
    eps_s0 = abs(mp("eps_s_demand")); tt = yrs - Y0 + 0.5
    yv = np.log(Dh["usage"].loc[yrs].values) - np.log(Dh["iva"].loc[yrs].values) + eps_s0 * (lnP.loc[yrs].values - np.log(Pd.loc[yrs].values))
    XA = np.column_stack([np.ones(len(yrs)), tt, -np.log(Pd.loc[yrs].values)])
    bA, seA, r2A = ols(XA[cal], yv[cal])
    yy = np.arange(1996, yc + 1)

    def lag_series(ker):
        lq = np.log(np.repeat(Pn.loc[1960:Y1].values, 4)); lq = np.concatenate([np.full(len(ker), lq[0]), lq]); off = len(ker)
        return pd.Series({y: float(ker @ lq[off + (y - 1960) * 4 + 1:: -1][: len(ker)]) for y in range(1996, Y1 + 1)})
    Lq = lag_series(kernel_q(TB, TG, SB))

    def make_par(eps_K, eps_u, eps_s, eps_l, eps_chi, price_b, price_A, tau_P_q, d_a=0.0, closure="level", beta=0.0, cov_star=0.3):
        """Parameters of one historical run. Reference trends of capacity and utilisation are
        re-estimated conditional on the elasticities (concentrated out)."""
        bB, _, _ = ols(np.column_stack([np.ones(len(yy)), yy - 1996]), np.log(cap.loc[yy].values) - eps_K * (Lq.loc[yy].values - Lq.loc[1996]))
        bU, _, _ = ols(np.column_stack([np.ones(len(yy)), yy - 1996]), np.log(u_obs.loc[yy].values) - eps_u * lnP.loc[yy].values)
        p = dict(P_ref=P_REF, a_d=bA[0] + d_a + (eps_l - bA[2]) * np.mean(np.log(Pd.loc[yrs[cal]].values)), gamma=1.0, lam=bA[1], eps_s=eps_s, eps_l=eps_l,
                 tau_d_q=tau_d * 4, g_M=bB[1], eps_K=eps_K, tau_brown_q=TB, tau_green_q=TG, share_brown=SB, u0=float(np.exp(bU[0] + bU[1] * (Y0 - 1996))), g_u=bU[1],
                 eps_u=eps_u, prim_yield=mp("prim_yield"), rho_sec=1.0, eps_chi=0.0, closure="level", price_A=price_A, price_b=price_b, tau_P_q=tau_P_q)
        r = run_history(p, Dh, Y0, Y1, GROUPS, closed=False)          # end-of-life outflow given the observed history of use
        ratio_ = Dh["sec"].loc[Y0:Y1].values / r["eol"]
        bq, _, _ = ols(np.ones((cal.sum(), 1)), np.log(ratio_[cal]) - eps_chi * np.log(Pd.loc[yrs[cal]].values))
        p.update(eps_chi=eps_chi, rho_sec=float(np.exp(bq[0])), _ratio=ratio_, _inuse=r["inuse"], closure=closure, beta=beta, cov_star=cov_star)
        return p

    th2par = lambda x: make_par(x[0], x[1], x[2], x[3], x[4], x[5], float(np.exp(x[6])), x[7], x[8])
    th2par_rate = lambda z: make_par(z[0], z[1], z[2], z[3], z[4], 1.0, 1.0, 2.0, z[7], closure="rate", beta=z[5], cov_star=z[6])
    OBS = {k: Dh[k].loc[Y0:Y1].values for k in W}

    def resid(x, target=None, rate=False):
        r = run_history((th2par_rate if rate else th2par)(x), Dh, Y0, Y1, GROUPS, closed=True); tgt = OBS if target is None else target
        return np.concatenate([np.sqrt(W[k]) * np.log(np.maximum(r[k][cal], 1e-6) / tgt[k][cal]) for k in W])

    def fit(x0, lo=LO, hi=HI, **kw):
        return least_squares(resid, np.clip(x0, lo, hi), bounds=(lo, hi), x_scale=(hi - lo if np.all(hi - lo > 1e-5) else HI - LO), diff_step=1e-3, max_nfev=300, **kw)

    def fit_rate(z0):
        return least_squares(resid, np.clip(z0, LO_R, HI_R), bounds=(LO_R, HI_R), x_scale=(HI_R - LO_R), diff_step=1e-3, max_nfev=300, kwargs=dict(rate=True))

    return types.SimpleNamespace(cal=cal, Pn=Pn, Pd=Pd, lnP=lnP, cov=cov, cap=cap, u_obs=u_obs, bA=bA, seA=seA, r2A=r2A, yy=yy, make_par=make_par, th2par=th2par, th2par_rate=th2par_rate,
                                 OBS=OBS, resid=resid, fit=fit, fit_rate=fit_rate, Dh=Dh, yc=yc)


def multistart(pr, rng, x0, n=12):
    fits = [pr.fit(x0)] + [pr.fit(LO + rng.random(len(LO)) * (HI - LO)) for _ in range(n - 1)]
    costs = np.array([f.cost for f in fits]); return fits[int(costs.argmin())], costs


def benchmarks(Dh, yc, y_a, y_b):
    """Errors of a log-linear trend fitted on 1997..yc and of the level of yc held constant, over y_a..y_b."""
    out = {}
    for k, kk in (("usage", "usage"), ("mine", "mine"), ("sec", "sec"), ("price", "price"), ("stocks", "stocks"), ("cap", "mine_cap")):
        tr = Dh[kk].loc[Y0:yc]; ob = Dh[kk].loc[y_a:y_b].values; b = np.polyfit(tr.index - Y0, np.log(tr.values), 1)
        out[k] = (float(np.mean(np.abs(np.exp(np.polyval(b, np.arange(y_a, y_b + 1) - Y0)) / ob - 1))), float(np.mean(np.abs(tr.iloc[-1] / ob - 1))))
    return out


if __name__ == "__main__":
    PR = problem(DH, YC); cal = PR.cal; Pn, Pd, lnP, cov, cap, u_obs, bA = PR.Pn, PR.Pd, PR.lnP, PR.cov, PR.cap, PR.u_obs, PR.bA
    report = []
    # ---- open-loop diagnostics ----------------------------------------------------------------
    report.append(("demand, open loop: long-run price elasticity", bA[2], PR.seA[2], PR.r2A))
    yy = PR.yy; yh = np.arange(YC + 1, Y1 + 1); y97 = np.arange(1997, YC + 1)
    bE, seE, r2E = ols(np.column_stack([np.ones(len(y97)), cov.loc[y97 - 1].values]), lnP.diff().loc[y97].values)
    report.append(("price change on lagged coverage (rate rule): slope", bE[1], seE[1], r2E))
    bL, seL, r2L = ols(np.column_stack([np.ones(len(yy)), np.log(cov.loc[yy].values)]), lnP.loc[yy].values)
    predh = bL[0] + bL[1] * np.log(cov.loc[yh].values)
    report.append(("log price on log coverage (level rule): slope", bL[1], seL[1], r2L))
    report.append(("level rule, hold-out 2016-2025: mean abs. error of price", float(np.mean(np.abs(np.exp(predh) / Pn.loc[yh].values - 1))), np.nan, np.nan))
    g = np.log(cap).diff().dropna()
    for lag0, lag1 in ((1, 3), (3, 6), (5, 10)):
        xp = np.array([lnP.loc[y - lag1:y - lag0].mean() for y in g.index])
        b, se, r2 = ols(np.column_stack([np.ones(len(g)), xp]), g.values)
        report.append((f"capacity growth on log price lagged {lag0}-{lag1} yr: slope", b[1], se[1], r2))
    bC, seC, r2C = ols(np.column_stack([np.ones(len(yy)), yy - 1996, lnP.loc[yy].values]), np.log(u_obs.loc[yy].values))
    report.append(("utilisation on log price (with trend): slope", bC[2], seC[2], r2C))

    rng = np.random.default_rng(20261119)
    x0 = np.array([0.5, 0.05, 0.10, 0.25, 0.36, 1.0, bL[0], 4.0, 0.0])
    best, costs = multistart(PR, rng, x0)
    print("multi-start costs:", np.sort(costs).round(3))
    print("calibrated:", dict(zip(NAMES, best.x.round(3))))
    pc = PR.th2par(best.x); rc = run_history(pc, DH, Y0, Y1, GROUPS, closed=True)
    xs = best.x.copy(); xs[0], xs[3] = mp("eps_l_supply"), abs(mp("eps_l_demand"))       # literature long-run elasticities, rest as calibrated
    ps = PR.th2par(xs); rs = run_history(ps, DH, Y0, Y1, GROUPS, closed=True)
    V, SO = [], []
    for nm, r in (("calibrated", rc), ("strong", rs)):
        mc, mh = fit_metrics(r, DH, Y0, YC), fit_metrics(r, DH, YC + 1, Y1)
        V += [dict(set=nm, variable=k, mape_cal=mc[k][0], theil_cal=mc[k][1], mape_hold=mh[k][0], theil_hold=mh[k][1]) for k in mc]
        for i, y in enumerate(r["year"]):
            SO.append(dict(set=nm, year=int(y), **{f"{k}_sim": float(r[k][i]) for k in ("usage", "mine", "sec", "price", "stocks", "cap")},
                           **{f"{k}_obs": float(DH[kk].loc[y]) for k, kk in (("usage", "usage"), ("mine", "mine"), ("sec", "sec"), ("price", "price"), ("stocks", "stocks"), ("cap", "mine_cap"))}))
    pd.DataFrame(V).to_csv(f"{DM}/cu_validation_metrics.csv", index=False); pd.DataFrame(SO).to_csv(f"{DM}/cu_history_sim_vs_obs.csv", index=False)
    FW = ["eps_K", "eps_u", "eps_s", "eps_l", "eps_chi", "price_A", "price_b", "tau_P_q", "rho_sec", "tau_d_q", "tau_brown_q", "tau_green_q", "share_brown", "prim_yield"]
    pd.DataFrame([dict(set=nm, param=k, value=float(p[k])) for nm, p in (("calibrated", pc), ("strong", ps)) for k in FW]).to_csv(f"{DM}/cu_forward_sets.csv", index=False)
    report.append(("calibrated reference trend of mine capacity, 1/yr", pc["g_M"], np.nan, np.nan))
    report.append(("secondary refined output / end-of-life outflow, 2016-2025 mean", float(pc["_ratio"][~cal].mean()), np.nan, np.nan))
    report.append(("in-use stock 2010, Mt (literature 350)", pc["_inuse"][2010 - Y0] / 1e3, np.nan, np.nan))
    report.append(("in-use stock 2020, Mt (literature 470)", pc["_inuse"][2020 - Y0] / 1e3, np.nan, np.nan))
    # profiles: fix one parameter, refit the others, report calibration cost and hold-out errors
    PRF = []
    for n, grid in (("eps_K", [0.16, 0.3, 0.5, 0.75, 0.85]), ("eps_l", [0.09, 0.2, 0.4, 0.57]), ("eps_s", [0.02, 0.05, 0.13, 0.25, 0.4]), ("price_b", [0.5, 1.0, 1.5, 2.0, 2.5]), ("eps_chi", [0.0, 0.2, 0.4, 0.6])):
        j = NAMES.index(n)
        for v in grid:
            lo, hi = LO.copy(), HI.copy(); lo[j], hi[j] = v - 1e-6, v + 1e-6; s = best.x.copy(); s[j] = v
            f = PR.fit(s, lo, hi); r = run_history(PR.th2par(f.x), DH, Y0, Y1, GROUPS, closed=True); mh = fit_metrics(r, DH, YC + 1, Y1)
            PRF.append(dict(param=n, value=v, cal_cost=f.cost, hold_mape_price=mh["price"][0], hold_mape_mine=mh["mine"][0], hold_mape_usage=mh["usage"][0]))
    pd.DataFrame(PRF).to_csv(f"{DM}/cu_profiles.csv", index=False)

    # ---- alternative price closure (rate of change follows the coverage gap) --------------------
    # (a) two price parameters fitted with the other parameters at their level-rule values; (b) all parameters re-estimated
    # with the same number of starting points as the level rule, so that both closures receive the same estimation effort
    def resid_rate2(z):
        r = run_history(dict(pc, closure="rate", beta=z[0], cov_star=z[1]), DH, Y0, Y1, GROUPS, closed=True)
        return np.concatenate([np.sqrt(W[k]) * np.log(np.maximum(r[k][cal], 1e-6) / PR.OBS[k][cal]) for k in W])
    fr = min((least_squares(resid_rate2, z0, bounds=([0.005, 0.15], [1.0, 0.8])) for z0 in ([0.1, 0.3], [0.3, 0.4], [0.03, 0.25])), key=lambda f: f.cost)
    rr = run_history(dict(pc, closure="rate", beta=fr.x[0], cov_star=fr.x[1]), DH, Y0, Y1, GROUPS, closed=True); mh = fit_metrics(rr, DH, YC + 1, Y1)
    rng_r = np.random.default_rng(20261120)
    zstart = [np.r_[best.x[:5], fr.x, best.x[8]]] + [LO_R + rng_r.random(len(LO_R)) * (HI_R - LO_R) for _ in range(11)]
    ffull = min((PR.fit_rate(z) for z in zstart), key=lambda f: f.cost)
    rfull = run_history(PR.th2par_rate(ffull.x), DH, Y0, Y1, GROUPS, closed=True); mhf = fit_metrics(rfull, DH, YC + 1, Y1)
    pd.DataFrame([dict(param="beta", value=fr.x[0]), dict(param="cov_star", value=fr.x[1]), dict(param="cal_cost", value=fr.cost), dict(param="level_rule_cal_cost", value=best.cost),
                  dict(param="hold_mape_price", value=mh["price"][0]), dict(param="hold_mape_stocks", value=mh["stocks"][0]),
                  dict(param="full_cal_cost", value=ffull.cost), dict(param="full_hold_mape_price", value=mhf["price"][0]), dict(param="full_hold_mape_usage", value=mhf["usage"][0]),
                  dict(param="full_hold_mape_mine", value=mhf["mine"][0]), dict(param="full_beta", value=ffull.x[5]), dict(param="full_cov_star", value=ffull.x[6]),
                  dict(param="level_rule_free_parameters", value=len(NAMES)), dict(param="rate_rule_free_parameters", value=len(NAMES_R))]).to_csv(f"{DM}/cu_rate_closure.csv", index=False)

    # ---- rolling-origin back-test: re-estimate on 1997..origin, compare the next five years with two benchmarks ----
    RO = []
    for origin in (2010, 2015, 2020):
        pr_o = PR if origin == YC else problem(DH, origin)
        bo = best if origin == YC else multistart(pr_o, np.random.default_rng(20261119 + origin), x0)[0]
        ro = rc if origin == YC else run_history(pr_o.th2par(bo.x), DH, Y0, Y1, GROUPS, closed=True)
        ya, yb = origin + 1, origin + 5; mm = fit_metrics(ro, DH, ya, yb); bm = benchmarks(DH, origin, ya, yb)
        RO += [dict(origin=origin, window=f"{ya}-{yb}", variable=k, model_mape=mm[k][0], trend_mape=bm[k][0], const_mape=bm[k][1], eps_K=bo.x[0], eps_l=bo.x[3], cal_cost=bo.cost) for k in mm]
    pd.DataFrame(RO).to_csv(f"{DM}/cu_rolling_origin.csv", index=False)

    # ---- synthetic recovery -------------------------------------------------------------------
    # (a) partial test as before: synthetic targets, reference trends still taken from the observed series
    truth = np.array([0.40, 0.05, 0.13, 0.25, 0.40, 1.5, best.x[6], 2.0, 0.0])
    rt = run_history(PR.th2par(truth), DH, Y0, Y1, GROUPS, closed=True)
    sd = {k: float(np.std(np.log(rc[k][cal] / PR.OBS[k][cal]))) for k in W}
    rec = np.array([PR.fit(LO + rng.random(len(LO)) * (HI - LO), kwargs=dict(target={k: rt[k] * np.exp(rng.normal(0, sd[k], len(rt[k]))) for k in W})).x for _ in range(24)])
    tab = pd.DataFrame({"truth": truth, "mean": rec.mean(0), "sd": rec.std(0), "p10": np.percentile(rec, 10, axis=0), "p90": np.percentile(rec, 90, axis=0), "range_low": LO, "range_high": HI}, index=NAMES)
    # (b) full test: every series that the estimation reads within the sample is synthetic (use, mine output, mine capacity, secondary
    # output, price and stocks), so that the reference trends, the demand regression and the recovery rate are re-estimated on
    # synthetic data as well; the same multi-start setting as for the observed data. The activity driver and the pre-sample
    # history are initial conditions and stay as observed.
    sd_cap = float(np.std(np.log(rc["cap"][cal] / DH["mine_cap"].loc[Y0:YC].values)))
    rng_f = np.random.default_rng(20261121); NREP, NSTART = 24, 12
    recf = []
    for _ in range(NREP):
        Ds = {k: v.copy() for k, v in DH.items()}
        for k, kk, s_ in (("usage", "usage", sd["usage"]), ("mine", "mine", sd["mine"]), ("sec", "sec", sd["sec"]), ("price", "price", sd["price"]), ("stocks", "stocks", sd["stocks"]), ("cap", "mine_cap", sd_cap)):
            Ds[kk].loc[Y0:Y1] = rt[k] * np.exp(rng_f.normal(0, s_, len(rt[k])))
        Ds["use_long"].loc[Y0:Y1] = Ds["usage"].loc[Y0:Y1]
        prs = problem(Ds, YC)
        recf.append(multistart(prs, rng_f, x0, n=NSTART)[0].x)
    recf = np.array(recf)
    tab["full_mean"], tab["full_sd"], tab["full_p10"], tab["full_p90"] = recf.mean(0), recf.std(0), np.percentile(recf, 10, axis=0), np.percentile(recf, 90, axis=0)
    tab["full_replications"], tab["full_starts"] = NREP, NSTART
    tab.to_csv(f"{DM}/cu_synthetic_recovery.csv")
    pd.DataFrame(report, columns=["quantity", "estimate", "std_error", "r2"]).to_csv(f"{DM}/cu_open_loop_diagnostics.csv", index=False)
    # inputs of the forward model that come from the history
    pd.DataFrame({"year": Pn.index, "p_rel": Pn.values, "pd_rel": Pd.values}).to_csv(f"{DM}/cu_price_history_rel.csv", index=False)
    pd.DataFrame({"year": use_long.index, "use_kt": use_long.values}).to_csv(f"{DM}/cu_use_long.csv", index=False)
    print(pd.DataFrame(V).round(3).to_string(index=False))
