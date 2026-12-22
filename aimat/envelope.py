"""Feasibility bound: the largest cumulative AI capacity (GW-years) that satisfies the
cohort, material and equipment balances over the whole horizon (linear programme with
perfect foresight). The bound holds for the sum of served GW-years; the capacity path that
attains it is one optimal path and is not an upper bound quarter by quarter."""
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
from .core import _surv


class _Vars:
    def __init__(self):
        self.n = 0; self.idx = {}; self.lb = []; self.ub = []
    def add(self, name, size, lb=0.0, ub=np.inf):
        self.idx[name] = np.arange(self.n, self.n + size)
        self.n += size
        self.lb += list(np.broadcast_to(lb, size)); self.ub += list(np.broadcast_to(ub, size))
        return self.idx[name]


def envelope(cfg, potential, protect=1.0, equip=True, eps_start=1e-4, eps_other=1e-3, big=1e3, target_C=None, extra_quarters=None, extra_cap=None, method="highs"):
    """Maximise sum_t C_t * 0.25 subject to balances.

    target_C, extra_quarters, extra_cap : finite-intervention mode. `extra_quarters` lists the
                quarters in which additional supply of the first material may be injected. With
                `target_C` the programme returns the least total injection that reaches the
                target capacity path; with `extra_cap` it maximises capacity for a given budget.
    method    : HiGHS method; if the solver does not report an optimum the programme is
                solved again with the other HiGHS methods and the method used is returned.

    potential : dict material -> array[T] of qualified supply potential per quarter
    protect   : competing uses have first call on current output up to this share of
                their requests: X_other[t] >= min(protect * D_other[t], potential[t])
                (1 = AI is the residual user, 0 = AI has absolute priority)
    equip     : if False, transformer manufacturing capacity is assumed sufficient and
                transformer material is charged at site start (material-side envelope)
    Returns dict with paths, duals of the supply-potential bounds (GW-years per unit of
    extra supply in each quarter) and of the equipment capacity."""
    T, ai, mats = cfg["T"], cfg["ai"], cfg["materials"]
    names = list(mats); K = len(names)
    eq = cfg.get("equip") if equip else None
    eq_all = cfg.get("equip")
    LB, LH = int(ai["LB_q"]), int(ai["LH_q"])
    Cstar = np.asarray(ai["Cstar"], float)[:T]
    hB, hH = np.asarray(ai["hist_B"], float), np.asarray(ai["hist_H"], float)
    SB = _surv(len(hB) + T + 2, ai["life_B_q"], ai.get("shape_B", 3.0))
    SH = _surv(len(hH) + T + 2, ai["life_H_q"], ai.get("shape_H", 3.0))
    legB = np.array([hB @ SB[len(hB) + t - np.arange(len(hB))] for t in range(T)])
    legH = np.array([hH @ SH[len(hH) + t - np.arange(len(hH))] for t in range(T)])
    wipB = np.zeros(T); wipH = np.zeros(T)
    if "wip_B" in ai: wipB[: len(ai["wip_B"])] = ai["wip_B"]
    if "wip_H" in ai: wipH[: len(ai["wip_H"])] = ai["wip_H"]
    aB = np.array([np.asarray(mats[n]["aB"], float) + np.asarray(mats[n].get("aG", np.zeros(T)), float) for n in names])
    aH = np.array([mats[n]["aH"] for n in names], float)
    Do = np.array([np.asarray(mats[n]["D0"], float).sum(axis=0) for n in names])     # K x T
    mpm = np.zeros(K); grid_dyn = np.zeros(K, bool)
    if eq_all:
        mpm = np.array([eq_all["mat_per_mva"].get(n, 0.0) for n in names], float)
        grid_dyn = np.array([n in eq_all.get("grid_request_from_orders", []) for n in names])
        b = eq_all["b_mva_per_gw"]
        if eq is None:                       # fold transformer material into site starts
            aB = aB + (np.array([eq_all.get("mat_per_mva_dc", eq_all["mat_per_mva"]).get(n, 0.0) for n in names], float) * b)[:, None]
    v = _Vars()
    NB = v.add("NB", T); NH = v.add("NH", T); JB = v.add("JB", T); JH = v.add("JH", T)
    C = v.add("C", T, 0.0, Cstar)
    pot = np.array([np.asarray(potential[n], float)[:T] for n in names])
    Xo = [v.add(f"Xo{k}", T, np.minimum(protect * Do[k], pot[k]), Do[k]) for k in range(K)]
    S = [v.add(f"S{k}", T, 0.0, np.asarray(potential[names[k]], float)[:T]) for k in range(K)]
    I = [v.add(f"I{k}", T) for k in range(K)]
    inj = None
    if extra_quarters is not None:           # additional supply of the first material, allowed in the listed quarters only
        ubx = np.zeros(T); ubx[np.asarray(extra_quarters)] = np.inf
        inj = v.add("inj", T, 0.0, ubx)
    if eq:
        Fpath = np.asarray(eq["F_path"], float)[:T]
        Pdc = v.add("Pdc", T); Pgr = v.add("Pgr", T); slg = v.add("slg", T)
    rows_eq, b_eq, rows_ub, b_ub, tags = [], [], [], [], []
    def row(pairs):
        r = np.zeros(v.n)
        for ix, coef in pairs:
            r[ix] += coef
        return r
    L = np.tril(np.ones((T, T)))
    # material balances
    for k in range(K):
        I0 = mats[names[k]]["I0"]
        for t in range(T):
            pr = [(I[k][t], 1.0), (S[k][t], -1.0), (NB[t], aB[k, t]), (NH[t], aH[k, t]), (Xo[k][t], 1.0)]
            if inj is not None and k == 0: pr.append((inj[t], -1.0))
            if t > 0: pr.append((I[k][t - 1], -1.0))
            if eq and mpm[k] > 0:
                pr.append((Pdc[t], mpm[k]))
                if grid_dyn[k]: pr.append((Pgr[t], mpm[k]))
            rows_eq.append(row(pr)); b_eq.append(I0 if t == 0 else 0.0)
    for t in range(T):
        # construction complete before commissioning
        pr = [(JB[: t + 1], 1.0)]
        if t - LB >= 0: pr.append((NB[: t - LB + 1], -1.0))
        rows_ub.append(row(pr)); b_ub.append(wipB[: t + 1].sum()); tags.append(("constr_B", 0, t))
        pr = [(JH[: t + 1], 1.0)]
        if t - LH >= 0: pr.append((NH[: t - LH + 1], -1.0))
        rows_ub.append(row(pr)); b_ub.append(wipH[: t + 1].sum()); tags.append(("constr_H", 0, t))
        # operating capacity limited by hardware and site stocks
        r = row([(C[t], 1.0)]); r[JH[: t + 1]] -= SH[t - np.arange(t + 1)]
        rows_ub.append(r); b_ub.append(legH[t]); tags.append(("cap_H", 0, t))
        r = row([(C[t], 1.0)]); r[JB[: t + 1]] -= ai.get("headroom", 1.0) * SB[t - np.arange(t + 1)]
        rows_ub.append(r); b_ub.append(ai.get("headroom", 1.0) * legB[t]); tags.append(("cap_B", 0, t))
        if eq:
            rows_ub.append(row([(Pdc[t], 1.0), (Pgr[t], 1.0)])); b_ub.append(Fpath[t]); tags.append(("F", 0, t))
            rows_ub.append(row([(JB[: t + 1], b), (Pdc[: t + 1], -1.0)])); b_ub.append(eq.get("stock_dc0", 0.0)); tags.append(("tr_gate", 0, t))
            rows_ub.append(row([(Pdc[: t + 1], 1.0), (NB[: t + 1], -b)])); b_ub.append(eq.get("backlog_dc0", 0.0)); tags.append(("tr_order", 0, t))
            Og = np.asarray(eq["Ogrid"], float)
            rows_ub.append(row([(Pgr[: t + 1], 1.0)])); b_ub.append(eq.get("backlog_grid0", 0.0) + Og[: t + 1].sum()); tags.append(("gr_order", 0, t))
            lag = int(eq.get("grid_lag_q", 0))
            need = protect * (Og[: max(t - lag + 1, 0)].sum())
            rows_ub.append(row([(Pgr[: t + 1], -1.0), (slg[t], -1.0)])); b_ub.append(-need); tags.append(("gr_protect", 0, t))
    if inj is not None and extra_cap is not None:
        rows_ub.append(row([(inj, 1.0)])); b_ub.append(extra_cap); tags.append(("inj_cap", 0, 0))
    c = np.zeros(v.n)
    c[C] = -0.25
    c[NB] = eps_start; c[NH] = eps_start
    for k in range(K):
        c[Xo[k]] = -eps_other / max(Do[k].mean(), 1e-9)
    if eq:
        c[slg] = big / max(np.asarray(eq["Ogrid"]).mean(), 1e-9)
    if target_C is not None:                 # finite intervention: least additional supply that reaches the target path
        for t in range(T):
            rows_ub.append(row([(C[t], -1.0)])); b_ub.append(-float(target_C[t]) + 1e-9); tags.append(("target", 0, t))
        c = np.zeros(v.n); c[inj] = 1.0
    A_ub, A_eq = sparse.csr_matrix(np.array(rows_ub)), sparse.csr_matrix(np.array(rows_eq))
    tried = []
    for meth in dict.fromkeys((method, "highs-ipm", "highs-ds")):     # same programme, numerical fallback only
        res = linprog(c, A_ub=A_ub, b_ub=np.array(b_ub), A_eq=A_eq, b_eq=np.array(b_eq), bounds=list(zip(v.lb, v.ub)), method=meth)
        tried.append((meth, int(res.status)))
        if res.status == 0:
            break
    if res.status != 0:
        raise RuntimeError(f"feasibility bound: no optimum found, solver statuses {tried}: {res.message}")
    x = res.x
    out = dict(status=0, solver=tried[-1][0], solver_fallback=len(tried) > 1, C=x[C], Cstar=Cstar, NB=x[NB], NH=x[NH], JB=x[JB], JH=x[JH],
               served_GWyr=float(x[C].sum() * 0.25), gap_GWyr=float((Cstar - x[C]).sum() * 0.25), names=names,
               extra=(x[inj] if inj is not None else None), Xo=np.array([x[i] for i in Xo]), Do=Do, S=np.array([x[i] for i in S]), I=np.array([x[i] for i in I]),
               )
    up = -res.upper.marginals                      # >= 0 : objective gain per unit of a relaxed upper bound
    out["dual_supply"] = np.array([up[i] for i in S])       # GW-years per unit material per quarter
    um = -res.ineqlin.marginals
    tg = np.array([t[0] for t in tags])
    if eq:
        out["Pdc"], out["Pgr"], out["dual_F"] = x[Pdc], x[Pgr], um[tg == "F"]
        out["slack_grid"] = x[slg]
    lo = res.lower.marginals
    out["dual_protect"] = np.array([lo[i] for i in Xo])      # GW-years lost per unit of protected delivery
    return out
