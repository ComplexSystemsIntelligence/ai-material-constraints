"""Quarterly simulation of AI capacity deployment under material and equipment balances.

Intent, orders, construction and commissioning are separate variables. Capacity is added
only from delivered material and equipment; inventories can never become negative."""
import numpy as np
from .cohorts import Cohort, weibull_survival, fixed_survival, delay_kernel, split_kernel


def _surv(n, life_q, shape):
    """Weibull survival, or a fixed service life when shape is None."""
    return fixed_survival(n, int(round(life_q))) if shape is None else weibull_survival(n, life_q, shape)

SECT = ["AI", "CDC", "GRID", "EV", "ROE"]
OTH = SECT[1:]


def allocate(usable, req, rule="prorata", protect=1.0):
    """Split `usable` among sector requests `req` (ordered as SECT)."""
    req = np.maximum(np.asarray(req, float), 0.0)
    tot = req.sum()
    if tot <= usable + 1e-12:
        return req.copy()
    usable = max(usable, 0.0)
    if rule in ("prorata", "price"):
        return req * usable / tot
    x = np.zeros_like(req)
    if rule == "ai_priority":
        x[0] = min(req[0], usable)
        rest = usable - x[0]
        o = req[1:].sum()
        if o > 0:
            x[1:] = req[1:] * min(1.0, rest / o)
        return x
    if rule == "ai_residual":
        prot = protect * req[1:]
        s1 = prot * min(1.0, usable / max(prot.sum(), 1e-12))
        rest = usable - s1.sum()
        x[0] = min(req[0], rest)
        rest -= x[0]
        rem = req[1:] - s1
        if rem.sum() > 0:
            s1 = s1 + rem * min(1.0, rest / rem.sum())
        x[1:] = s1
        return x
    raise ValueError(rule)


def _frac(deliv, req):
    m = req > 1e-15
    return float(np.min(deliv[m] / req[m])) if m.any() else 1.0


def simulate(cfg):
    """Run one trajectory. `cfg` is a plain dict (see build functions and tests)."""
    T = cfg["T"]
    ai = cfg["ai"]
    mats = cfg["materials"]
    names = list(mats)
    K = len(names)
    rule, protect = cfg.get("rule", "prorata"), cfg.get("protect", 1.0)
    eq = cfg.get("equip")

    LB, LH = int(ai["LB_q"]), int(ai["LH_q"])
    gB = delay_kernel(LB, ai.get("delay_kind", "fixed"))
    gH = delay_kernel(LH, ai.get("delay_kind", "fixed"))
    LBmax = int(ai.get("look_q", LB))
    nS = len(ai["hist_B"]) + T + max(len(gB), len(gH), LBmax) + 8
    cohB = Cohort(ai["hist_B"], T, _surv(nS, ai["life_B_q"], ai.get("shape_B", 3.0)))
    nS = len(ai["hist_H"]) + T + max(len(gB), len(gH), LBmax) + 8
    cohH = Cohort(ai["hist_H"], T, _surv(nS, ai["life_H_q"], ai.get("shape_H", 3.0)))
    Cstar = np.asarray(ai["Cstar"], float)
    assert len(Cstar) >= T + max(len(gB), len(gH), LBmax) + 1, "extend Cstar beyond the horizon for look-ahead"
    theta = ai.get("theta", 1.0)
    headroom = ai.get("headroom", 1.0)

    schedB = np.zeros(T + len(gB) + 1)
    schedH = np.zeros(T + len(gH) + 1)
    if "wip_B" in ai:
        schedB[: len(ai["wip_B"])] += ai["wip_B"]
    if "wip_H" in ai:
        schedH[: len(ai["wip_H"])] += ai["wip_H"]
    readyB = readyH = 0.0
    lostB = lostH = 0.0

    I = np.array([mats[n]["I0"] for n in names], float)
    aB = np.array([np.asarray(mats[n]["aB"], float) + np.asarray(mats[n].get("aG", np.zeros(T)), float) for n in names])
    aH = np.array([mats[n]["aH"] for n in names], float)
    D0 = np.array([mats[n]["D0"] for n in names], float)            # K x 4 x T
    eps_s = np.array([mats[n].get("eps_s", np.zeros(4)) for n in names], float)
    eps_l = np.array([mats[n].get("eps_l", np.zeros(4)) for n in names], float)
    eps_ai = ai.get("eps_price", 0.0)
    eps_tar = ai.get("eps_target", 0.0)             # price elasticity of the capacity that developers aim for (0: target is given)
    Pd_start = {n: getattr(mats[n]["supply"], "Pd", mats[n]["supply"].price) for n in names if mats[n]["supply"].price is not None}

    def _asset_surv(n, which):
        """Survival of the copper in an AI asset layer, counted from delivery: the metal stays in
        the work in progress for the lead time and then leaves with the asset vintage that holds it."""
        lead, life, shape = (LH, ai["life_H_q"], ai.get("shape_H", 3.0)) if which == "H" else (LB, ai["life_B_q"], ai.get("shape_B", 3.0))
        S = np.ones(n); S[lead:] = _surv(n, life, shape)[: n - lead]
        return S
    scrap = {}
    aB_site = np.array([np.asarray(mats[n]["aB"], float) for n in names])       # site layer without the grid attribution
    for k, n in enumerate(names):
        sc = mats[n].get("scrap")
        if sc:
            follow = sc.get("follow_asset", {})                  # groups whose metal leaves use with an AI asset layer ("H" or "B")
            scrap[k] = {g: Cohort(sc["hist"][g], T, _asset_surv(len(sc["hist"][g]) + T + 2, follow[g]) if g in follow else
                                  weibull_survival(len(sc["hist"][g]) + T + 2, sc["life_q"][g], sc.get("shape", {}).get(g, 3.0)))
                        for g in sc["life_q"]}

    if eq:
        F = float(eq["F0"])
        b = eq["b_mva_per_gw"]
        mpm = np.array([eq["mat_per_mva"].get(n, 0.0) for n in names], float)                              # grid units
        mpm_dc = np.array([eq.get("mat_per_mva_dc", eq["mat_per_mva"]).get(n, 0.0) for n in names], float)   # data-centre units
        grid_dyn = np.array([n in eq.get("grid_request_from_orders", []) for n in names])
        # order book by quarter of placement, served first in, first out; slot 0 holds the orders open at the start
        q_dc = np.zeros(T + 2); q_grid = np.zeros(T + 2); head = 0
        q_dc[0], q_grid[0] = eq.get("backlog_dc0", 0.0), eq.get("backlog_grid0", 0.0)
        back_dc, back_grid = q_dc[0], q_grid[0]
        tr_stock = eq.get("stock_dc0", 0.0)
        gF = delay_kernel(eq["build_q"], eq.get("build_kind", "fixed"))
        schedF = np.zeros(T + len(gF) + 1)
        announcedF = np.asarray(eq.get("announced", np.zeros(T)), float)
        cumO = np.zeros(T)
        cumD = np.zeros(T)
        prod_q = eq.get("prod_q", 0.0)
        gP = split_kernel(prod_q)                       # production time: a unit started in quarter t is completed prod_q quarters later
        schedP_dc = np.zeros(T + len(gP) + 1); schedP_grid = np.zeros(T + len(gP) + 1)
        wip_tr = np.asarray(eq.get("wip_tr_dc", np.zeros(0)), float)     # units ordered before the start, completed when their sites need them
        schedP_dc[: len(wip_tr)] += wip_tr
        credit = float(wip_tr.sum())                    # orders already placed for sites that are started within the horizon
        O_exp = eq.get("O_exp0", eq["Ogrid"][0])
        lead_exp = (back_dc + back_grid) / max(F, 1e-12) + prod_q
        R_lead = np.zeros(T)

    R = {k: np.zeros(T) for k in ("C", "B", "H", "Cstar", "NBdes", "NHdes", "NB", "NH", "JB", "JH",
                                   "fB", "fH", "fTr", "readyB", "readyH", "gate_tr")}
    R["I"] = np.zeros((K, T)); R["S"] = np.zeros((K, T)); R["price"] = np.full((K, T), np.nan)
    R["req"] = np.zeros((K, 5, T)); R["dlv"] = np.zeros((K, 5, T))
    R["lim_B"] = np.full(T, -1); R["lim_H"] = np.full(T, -1)
    if eq:
        for k in ("F", "back_dc", "back_grid", "prod_dc", "prod_grid", "tr_stock", "done_dc", "done_grid"):
            R[k] = np.zeros(T)

    C_prev = min(cohB.stock(-1), cohH.stock(-1)) if cohB.h > 0 else 0.0
    for t in range(T):
        # ---- desired starts (intent) -------------------------------------------------
        ftar = 1.0                                  # targets are lowered while a material is dearer than at the start, never raised
        if eps_tar:
            for n in Pd_start:
                ftar *= min(1.0, (getattr(mats[n]["supply"], "Pd", mats[n]["supply"].price) / Pd_start[n]) ** (-eps_tar))
        def target(lead, given_up=0.0):
            # capacity wanted when the start arrives, less the starts that an earlier shortage cut and that developers gave up
            return ftar * Cstar[t + lead] - given_up
        LBe = LB
        if eq and eq.get("anticipate", True):
            LBe = int(min(LBmax, max(LB, np.ceil(lead_exp))))
        wipB = schedB[t: t + LBe + 1].sum() + readyB
        NBdes = max(0.0, target(LBe, lostB) - cohB.projected(t - 1, LBe + 1) - wipB)
        siteLH = cohB.projected(t - 1, LH + 1) + schedB[t: t + LH + 1].sum() + readyB
        wipH = schedH[t: t + LH + 1].sum() + readyH
        NHdes = max(0.0, min(target(LH, lostH), siteLH * headroom) - cohH.projected(t - 1, LH + 1) - wipH)
        pr = np.array([mats[n]["supply"].price if mats[n]["supply"].price is not None else 1.0 for n in names])
        if eps_ai:
            NBdes *= float(np.prod(pr ** (-eps_ai)))
        # ---- equipment production plan ----------------------------------------------
        if eq:
            back = back_dc + back_grid
            planned = min(F, back)
            plan, rem, s_ = [], planned, head          # oldest orders first; data-centre and grid orders of one quarter share its slot
            while rem > 1e-12 and s_ <= t:
                tot_ = q_dc[s_] + q_grid[s_]
                if tot_ > 1e-12:
                    x_ = min(rem, tot_); plan.append((s_, q_dc[s_] * x_ / tot_, q_grid[s_] * x_ / tot_)); rem -= x_
                s_ += 1
            pl_dc = sum(p_[1] for p_ in plan); pl_grid = sum(p_[2] for p_ in plan)
        # ---- requests ---------------------------------------------------------------
        reqB = aB[:, t] * NBdes
        reqH = aH[:, t] * NHdes
        reqTr = mpm_dc * pl_dc if eq else np.zeros(K)
        req = np.zeros((K, 5))
        req[:, 0] = reqB + reqH + reqTr
        for k, n in enumerate(names):
            sup = mats[n]["supply"]
            pf = np.ones(4)
            if sup.price is not None:
                Pd = getattr(sup, "Pd", sup.price)
                pf = sup.price ** (-eps_s[k]) * Pd ** (-(eps_l[k] - eps_s[k]))
            req[k, 1:] = D0[k, :, t] * pf
            if eq and grid_dyn[k]:
                req[k, 2] = mpm[k] * pl_grid
        # ---- supply, allocation, deliveries -----------------------------------------
        dlv = np.zeros((K, 5))
        fB_k = np.ones(K); fH_k = np.ones(K); fTr_k = np.ones(K)
        S = np.zeros(K)
        for k, n in enumerate(names):
            sup = mats[n]["supply"]
            tot = req[k].sum()
            if k in scrap:
                eol = sum(c.outflow(t) for c in scrap[k].values())
                S[k] = sup.inflow(t, tot, I[k], eol_outflow=eol)
            else:
                S[k] = sup.inflow(t, tot, I[k])
            usable = I[k] + S[k]
            x = allocate(usable, req[k], rule, protect)
            dlv[k] = x
            if req[k, 0] > 0:
                share = x[0] / req[k, 0]
                fB_k[k] = share if reqB[k] > 0 else 1.0
                fH_k[k] = share if reqH[k] > 0 else 1.0
                fTr_k[k] = share if reqTr[k] > 0 else 1.0
        fB, fH, fTr = fB_k.min(), fH_k.min(), fTr_k.min()
        R["lim_B"][t] = int(np.argmin(fB_k)) if fB < 1 - 1e-9 else -1
        R["lim_H"][t] = int(np.argmin(fH_k)) if fH < 1 - 1e-9 else -1
        take_ai = fB * reqB + fH * reqH + fTr * reqTr
        for k in range(K):
            back_k = dlv[k, 0] - take_ai[k]               # material AI cannot use (Leontief)
            dlv[k, 0] = take_ai[k]
            short = req[k, 1:] - dlv[k, 1:]
            if back_k > 1e-15 and short.sum() > 1e-15:
                dlv[k, 1:] += short * min(1.0, back_k / short.sum())
            I[k] = I[k] + S[k] - dlv[k].sum()
            assert I[k] > -1e-9, f"negative inventory {names[k]} at t={t}"
            I[k] = max(I[k], 0.0)
        NB, NH = fB * NBdes, fH * NHdes
        lostB += (1.0 - theta) * (NBdes - NB); lostH += (1.0 - theta) * (NHdes - NH)      # theta = 1: every lost start is requested again
        schedB[t + np.arange(len(gB))] += NB * gB
        schedH[t + np.arange(len(gH))] += NH * gH
        # ---- equipment --------------------------------------------------------------
        if eq:
            prod_dc = fTr * pl_dc
            mgrid = (mpm > 0) & (req[:, 2] > 0)
            f_grid = float(np.min(dlv[mgrid, 2] / req[mgrid, 2])) if mgrid.any() else 1.0
            prod_grid = f_grid * pl_grid
            # production starts leave the order book; the units are completed after the production time
            schedP_dc[t + np.arange(len(gP))] += prod_dc * gP
            schedP_grid[t + np.arange(len(gP))] += prod_grid * gP
            done_dc, done_grid = schedP_dc[t], schedP_grid[t]
            used = min(credit, b * NB); credit -= used                   # sites whose units were ordered before the start do not order again
            for s_, d_, g_ in plan:                                       # units started leave their slot of the order book
                q_dc[s_] -= fTr * d_; q_grid[s_] -= f_grid * g_
            while head <= t and q_dc[head] + q_grid[head] <= 1e-12:
                head += 1
            q_dc[t + 1] += b * NB - used; q_grid[t + 1] += eq["Ogrid"][t]
            back_dc, back_grid = float(q_dc.sum()), float(q_grid.sum())
            tr_stock += done_dc
            cumO[t] = (cumO[t - 1] if t else 0.0) + b * NB - used + eq["Ogrid"][t]
            cumD[t] = (cumD[t - 1] if t else 0.0) + done_dc + done_grid
            # waiting time of a new order: the order book divided by the rate at which plants actually start units,
            # which is plant capacity reduced by any shortage of copper or core steel
            rate = F * ((prod_dc + prod_grid) / planned if planned > 0 else 1.0)
            lead_q = (back_dc + back_grid) / max(rate, 1e-12)
            lead_exp += (lead_q + prod_q - lead_exp) / eq.get("tau_lead_q", 4.0)
            R_lead[t] = lead_q + prod_q
            # capacity acquisition: follow expected orders and work off the excess order book
            O_exp += (b * NB + eq["Ogrid"][t] - O_exp) / eq.get("tau_o_q", 8.0)
            desired = O_exp + max(0.0, back_dc + back_grid - eq.get("L_star_q", 4.0) * O_exp) / eq.get("T_corr_q", 12.0)
            startF = eq.get("expand", 1.0) * max(0.0, desired - F - schedF[t + 1:].sum()) / eq.get("tau_adj_q", 4.0)
            schedF[t + np.arange(len(gF))] += startF * gF
            for kk, v in zip(("F", "back_dc", "back_grid", "prod_dc", "prod_grid", "tr_stock", "done_dc", "done_grid"),
                             (F, back_dc, back_grid, prod_dc, prod_grid, tr_stock, done_dc, done_grid)):
                R[kk][t] = v
            F += announcedF[t] + schedF[t]
        # ---- commissioning ----------------------------------------------------------
        readyB += schedB[t]
        JB = min(readyB, tr_stock / b) if eq else readyB
        R["gate_tr"][t] = float(eq is not None and readyB - JB > 1e-9)
        readyB -= JB
        if eq:
            tr_stock -= b * JB
        cohB.add(t, JB)
        readyH += schedH[t]
        room = cohB.stock(t) * headroom - cohH.stock(t)
        JH = min(readyH, max(room, 0.0))
        readyH -= JH
        cohH.add(t, JH)
        # ---- in-use additions for scrap cohorts --------------------------------------
        for k in scrap:
            g = scrap[k]
            smap = mats[names[k]]["scrap"].get("map")
            site, gridtr = fB * aB_site[k, t] * NBdes, fB * (aB[k, t] - aB_site[k, t]) * NBdes + fTr * reqTr[k]
            streams = {"AI_H": fH * reqH[k], "AI_B": site, "AI_G": gridtr}       # grid attribution and transformers follow grid lifetimes
            if "AI_G" not in (smap if smap is not None else g):
                streams["AI_B"] += streams.pop("AI_G")
            streams.update({s: dlv[k, 1 + j] for j, s in enumerate(OTH)})
            for s, amt in streams.items():
                if smap is None:
                    g[s].add(t, amt)
                else:
                    for grp, share in smap[s]:
                        g[grp].add(t, share * amt)
        # ---- supply state update ------------------------------------------------------
        for k, n in enumerate(names):
            mats[n]["supply"].update(t, requested=req[k].sum(), inventory=I[k])
            if mats[n]["supply"].price is not None:
                R["price"][k, t] = mats[n]["supply"].price
        Bt, Ht = cohB.stock(t), cohH.stock(t)
        C_prev = min(Bt, Ht)
        for kk, v in zip(("C", "B", "H", "Cstar", "NBdes", "NHdes", "NB", "NH", "JB", "JH", "fB", "fH", "fTr", "readyB", "readyH"),
                         (C_prev, Bt, Ht, Cstar[t], NBdes, NHdes, NB, NH, JB, JH, fB, fH, fTr, readyB, readyH)):
            R[kk][t] = v
        R["I"][:, t] = I; R["S"][:, t] = S; R["req"][:, :, t] = req; R["dlv"][:, :, t] = dlv
    R["names"] = names
    R["eol"] = {names[k]: {grp: np.array([c.outflow(t) for t in range(T)]) for grp, c in scrap[k].items()} for k in scrap}   # metal leaving use, by group
    if eq:
        R["cumO"], R["cumD"], R["lead_q"] = cumO, cumD, R_lead
    return R


def metrics(R, years=(2030, 2035, 2045), t0_year=2025):
    """Served-to-desired ratios at the end of reporting years and the gap integral."""
    out = {}
    for y in years:
        t = (y - t0_year + 1) * 4 - 1
        if t < len(R["C"]):
            out[f"ratio_{y}"] = R["C"][t] / R["Cstar"][t]
            out[f"C_{y}"] = R["C"][t]
    gap = np.maximum(R["Cstar"] - R["C"], 0.0)
    out["gap_GWyr"] = float(gap.sum() * 0.25)
    out["served_GWyr"] = float(R["C"].sum() * 0.25)
    return out
