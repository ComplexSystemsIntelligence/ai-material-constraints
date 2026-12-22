"""Builds model configurations from the curated data tables in data/model/."""
import numpy as np, pandas as pd
from .supply import PotentialSupply, CapacitySupply, CopperCycle

T, Y0, LOOK = 84, 2025, 44            # 2025Q1..2045Q4, look-ahead quarters beyond the horizon
OTH = ["CDC", "GRID", "EV", "ROE"]


def load(datadir="data/model"):
    D = dict(CU=pd.read_csv(f"{datadir}/cu_forward_sets.csv"), PH=pd.read_csv(f"{datadir}/cu_price_history_rel.csv", index_col=0),
             UL=pd.read_csv(f"{datadir}/cu_use_long.csv", index_col=0),
             H=pd.read_csv(f"{datadir}/cu_history.csv", index_col=0), PJ=pd.read_csv(f"{datadir}/cu_projections_iea.csv", index_col=0),
             AI=pd.read_csv(f"{datadir}/ai_annual.csv", index_col=0), MP=pd.read_csv(f"{datadir}/model_parameters.csv", index_col=0))
    return D


def par(D, name, which="value"):
    return float(D["MP"].loc[name, which])


def flow_q(years, vals, n=T, y0=Y0, tail="hold", tail_rate=None):
    """Annual flows at given years -> quarterly flows (per quarter), linear in time."""
    years, vals = np.asarray(years, float), np.asarray(vals, float)
    tq = y0 + (np.arange(n) + 0.5) / 4.0
    out = np.interp(tq, years + 0.5, vals)
    if tail == "trend":
        r = (vals[-1] / vals[-2]) ** (1.0 / (years[-1] - years[-2])) if tail_rate is None else 1.0 + tail_rate
        m = tq > years[-1] + 0.5
        out[m] = vals[-1] * r ** (tq[m] - years[-1] - 0.5)
    return out / 4.0


def ai_block(D, case="base", life_yr=None, LB=None, LH=None, post_g=None, site_life=None, theta=1.0, growth_mult=1.0,
             life_actual=None, shape_H=None, delay_kind="fixed"):
    """Desired AI IT capacity (GW) and initial cohorts. The desired path is the stock implied
    by the shipment path with the model's own service life, so that ample supply reproduces
    the published shipments."""
    life_yr = par(D, "hw_life_yr") if life_yr is None else life_yr
    LB = int(par(D, "LB_q")) if LB is None else int(LB)
    LH = int(par(D, "LH_q")) if LH is None else int(LH)
    post_g = par(D, "post2035_growth") if post_g is None else post_g
    site_life = par(D, "site_life_yr") if site_life is None else site_life
    A = D["AI"]
    ship = A["ship_base"].loc[2015:2035]
    yrs = np.arange(2015, Y0 + (T + LOOK) // 4 + 1)
    s = np.array([ship.get(y, np.nan) for y in yrs], float)
    for i in range(len(s)):
        if np.isnan(s[i]):
            s[i] = s[i - 1] * (1.0 + post_g)
    q = np.repeat(s / 4.0, 4)                                   # GW IT per quarter from 2015Q1
    Lq = int(round(life_yr * 4))
    cs = np.concatenate([[0.0], np.cumsum(q)])
    Cb = np.array([cs[i + 1] - cs[max(i + 1 - Lq, 0)] for i in range(len(q))])   # stock at end of quarter i
    h = (Y0 - 2015) * 4
    C25 = Cb[h + 3]
    # scenario cases: scale the increments over end-2025 by the ratio of electricity increments
    r = np.ones(len(q))
    if case in ("liftoff", "headwinds", "higheff"):
        base, cse = A["twh_base"], A[f"twh_{case}"]
        yy = np.arange(2026, 2036)
        ratio = (cse.loc[yy].values - base.loc[2025]) / (base.loc[yy].values - base.loc[2025])
        tq = 2015 + (np.arange(len(q)) + 1) / 4.0
        r = np.interp(tq, np.concatenate([[2026.0], yy + 1.0]), np.concatenate([[1.0], ratio]))
    C = np.where(np.arange(len(q)) > h + 3, C25 + (Cb - C25) * (1.0 + growth_mult * (r - 1.0)) if case != "base" else C25 + (Cb - C25) * growth_mult, Cb)
    if case == "stall":
        i30 = h + (2030 - Y0 + 1) * 4 - 1
        C = np.where(np.arange(len(q)) > i30, Cb[i30], Cb)
    hist_H = q[:h].copy()
    inc = np.diff(Cb[: h + 1], prepend=0.0)
    hist_B = np.maximum(inc[:h], 0.0)
    hist_B[-1] += Cb[h - 1] - hist_B.sum()                      # site stock equals hardware stock at the start
    base_nb = np.maximum(np.diff(Cb, prepend=Cb[0]), 0.0)[h:]   # base-case net site additions per quarter
    base_nh = q[h:]
    # shipments and net additions implied by the desired path of this case (equal to the base values in the Base Case)
    ship = q.copy()
    for i in range(h + 4, len(q)):
        ship[i] = max(C[i] - C[i - 1] + (ship[i - Lq] if i - Lq >= 0 else 0.0), 0.0)
    case_nb, case_nh = np.maximum(np.diff(C, prepend=C[0]), 0.0)[h:], ship[h:]
    ai = dict(Cstar=C[h:], LB_q=LB, LH_q=LH, life_B_q=site_life * 4.0, shape_B=4.0, life_H_q=float(Lq), shape_H=None,
              hist_B=hist_B, hist_H=hist_H, theta=theta, wip_B=base_nb[:LB].copy(), wip_H=base_nh[:LH].copy(), look_q=LOOK - 4, delay_kind=delay_kind)
    if life_actual is not None:          # hardware kept in service longer than the life behind the desired path (life extension, reuse)
        ai["life_H_q"] = float(round(life_actual * 4))
    if shape_H is not None:
        ai["shape_H"] = shape_H
    return ai, dict(base_nb=base_nb, base_nh=base_nh, Cbase=Cb[h:], case_nb=case_nb, case_nh=case_nh)


def competing_cu(D, aux, scen="steps", bom="central"):
    """Requested refined copper of competing uses (kt per quarter), net of the data-centre
    copper that the IEA totals already contain (subtracted once, at central intensities)."""
    PJ, A = D["PJ"], D["AI"]
    yrs = PJ.index.values
    g = flow_q(yrs, PJ[f"grid_{scen}"].values); e = flow_q(yrs, PJ[f"ev_{scen}"].values); o = flow_q(yrs, PJ[f"roe_{scen}"].values)
    cH, cB, cG = par(D, "cu_H"), par(D, "cu_B"), par(D, "cu_G")
    conv = A["conv_add_mw"].dropna()
    conv_q = flow_q(conv.index.values, conv.values / 1000.0)                     # GW IT per quarter
    cdc = conv_q * (cH + cB) * par(D, "conv_cu_factor")
    nb, nh = aux["base_nb"][:T], aux["base_nh"][:T]
    roe = o - (cB * nb + cH * nh) - cdc
    grid = g - cG * nb
    assert roe.min() > 0 and grid.min() > 0
    return np.vstack([cdc, grid, e, roe])


def cu_potential(D, sec_growth=None, mined_tail="trend", mined_mult=1.0):
    """Exogenous refined-copper potential (kt per quarter): IEA base-case mined supply times the
    primary yield plus secondary refined output on its measured trend, capped by refining."""
    PJ, H = D["PJ"], D["H"]
    m = PJ["mining_world_base"].dropna(); rf = PJ["refining_world_base"].dropna()
    mined = flow_q(m.index.values, m.values, tail=mined_tail) * mined_mult
    refcap = flow_q(rf.index.values, rf.values)
    g = par(D, "sec_growth") if sec_growth is None else sec_growth
    tq = (np.arange(T) + 0.5) / 4.0
    sec = H.loc[2025, "ref_secondary"] / 4.0 * (1.0 + g) ** (tq - 0.5)
    return np.minimum(par(D, "prim_yield") * mined + sec, refcap), dict(mined=mined, sec=sec, refcap=refcap)


BOM = {"low": "low", "central": "value", "high": "high"}
GROUPS = ("building", "consumer", "transport", "infrastructure", "industrial", "other")


WORLDS = {"announced_strong": dict(cset="strong", replenish=0.0),      # announced projects only, literature elasticities
          "replenish_weak": dict(cset="calibrated", replenish=1.0),    # historical autonomous growth continues, calibrated elasticities
          "announced_weak": dict(cset="calibrated", replenish=0.0)}    # stress: announced projects only, calibrated elasticities


def cu_cycle(D, cset="calibrated", over=None, mined_tail="trend", mined_mult=1.0, outage=None, replenish=0.0):
    """Price-responsive copper cycle for 2025-2045 with in-use cohorts initialised from 1900-2024."""
    c = D["CU"][D["CU"]["set"] == cset].set_index("param")["value"].to_dict()
    c.update(over or {})
    PJ = D["PJ"]; m = PJ["mining_world_base"].dropna(); rf = PJ["refining_world_base"].dropna()
    M = flow_q(m.index.values, m.values, tail=mined_tail)
    trend = M[0] * np.exp(par(D, "replenish_rate") * np.arange(T) / 4.0)
    M = (M + replenish * np.maximum(trend - M, 0.0)) * mined_mult
    if outage is not None:
        M = M * outage
    ph = D["PH"]
    # announced refineries to 2030; a refinery takes about five years to build, so later capacity follows throughput
    K = np.where(np.arange(T) < 24, flow_q(rf.index.values, rf.values), np.inf)
    p = dict(M_exo=M, u_ref=1.0, K_ref=K, rho_sec=c["rho_sec"], eps_chi=c["eps_chi"], eps_K=c["eps_K"], eps_u=c["eps_u"],
             tau_d_q=c["tau_d_q"], tau_brown_q=c["tau_brown_q"], tau_green_q=c["tau_green_q"], share_brown=c["share_brown"], prim_yield=c["prim_yield"],
             closure=c.get("closure", "level"), price_A=c["price_A"], price_b=c["price_b"], tau_P_q=c["tau_P_q"], beta=c.get("beta", 0.0), cov_star=c.get("cov_star", 0.3),
             P0=float(ph.loc[2024, "p_rel"]), Pd0=float(ph.loc[2024, "pd_rel"]), lnP_hist=np.log(np.repeat(ph.loc[:2024, "p_rel"].values, 4)), u_max=1.25,
             rho_max=c.get("rho_max", par(D, "rho_max")))
    sup = CopperCycle(T, p)
    hq = np.repeat(D["UL"].loc[:2024, "use_kt"].values / 4.0, 4)
    hist, life, shape = {}, {}, {}
    for g in GROUPS:
        hist[g] = par(D, f"share_{g}") * hq; life[g] = par(D, f"life_{g}") * 4.0; shape[g] = 3.0
    z = np.zeros(len(hq))
    hist["ai_hw"], life["ai_hw"], shape["ai_hw"] = z.copy(), par(D, "hw_life_yr") * 4.0, 6.0
    hist["ai_site"], life["ai_site"], shape["ai_site"] = z.copy(), par(D, "site_life_yr") * 4.0, 4.0
    roe = {g: par(D, f"share_{g}") for g in ("building", "consumer", "industrial", "other")}
    roe["transport"] = par(D, "share_transport") - 0.03          # electric vehicles are a separate stream
    tot = sum(roe.values())
    # copper in AI hardware and sites leaves use with the asset vintage that holds it (same life as the asset, counted from commissioning);
    # the grid attribution and the transformers follow the lifetime of infrastructure. The AI hardware installed before 2025 is part of
    # the historical end-use stock and is not tracked separately.
    smap = {"AI_H": [("ai_hw", 1.0)], "AI_B": [("ai_site", 1.0)], "AI_G": [("infrastructure", 1.0)], "CDC": [("infrastructure", 1.0)], "GRID": [("infrastructure", 1.0)],
            "EV": [("transport", 1.0)], "ROE": [(g, v / tot) for g, v in roe.items()]}
    return sup, dict(hist=hist, life_q=life, shape=shape, map=smap, follow_asset={"ai_hw": "H", "ai_site": "B"}), c


def build(D, variant="B1", case="base", bom="central", rule="prorata", protect=None, scen="steps", theta=1.0,
          life_yr=None, LB=None, LH=None, post_g=None, mined_mult=1.0, sec_growth=None, growth_mult=1.0, equip=False, eq_over=None,
          retrofit=None, gallium=None, cu_over=None, cset="calibrated", cu_par=None, cu_outage=None, eps_ai=0.0, eps_target=0.0, world=None, replenish=0.0, flat_bom=False, life_actual=None, shape_H=None, delay_kind="fixed"):
    """Model configuration for one run.

    variant     B0 no supply feedback, B1 fixed supply potential with an allocation rule,
                B2 price-responsive copper cycle, B3 = B2 with the transformer and electrical-steel chain
    case        AI demand case: base, liftoff, headwinds, higheff, stall
    bom         copper intensity set: low, central, high; cu_over=(hardware, site, grid) in t/MW IT overrides it
    rule        allocation in B1: prorata, ai_priority, ai_residual; protect = protected share of competing uses
    scen        IEA scenario of competing copper demand: steps, cps, hds
    world       supply world of B2/B3 (see WORLDS); cu_par overrides single copper-cycle parameters
    growth_mult multiple of post-2025 AI capacity growth; post_g growth of shipments after 2035
    life_yr     hardware life used to derive desired capacity; life_actual the life realised in operation
    retrofit    share of hardware replacement that also renews site copper
    flat_bom    comparison account in which every shipped MW of hardware carries hardware, site and grid copper
    mined_mult, sec_growth, cu_outage   changes to the copper supply potential
    equip, eq_over, gallium             transformer chain and gallium block with parameter overrides
    eps_ai      price elasticity of AI site starts; eps_target price elasticity of the capacity target itself (lowered when copper is
                dearer than at the start); delay_kind fixed or erlang; shape_H Weibull shape of hardware life
    """
    ai, aux = ai_block(D, case, life_yr, LB, LH, post_g, theta=theta, growth_mult=growth_mult, life_actual=life_actual, shape_H=shape_H, delay_kind=delay_kind)
    ai["eps_price"] = eps_ai; ai["eps_target"] = eps_target
    w = BOM[bom]
    cH, cB, cG = (par(D, k, w) for k in ("cu_H", "cu_B", "cu_G"))
    if cu_over:
        cH, cB, cG = cu_over
    retrofit = par(D, "retrofit_share") if retrofit is None else retrofit
    # share of the hardware started in quarter t that replaces retired hardware when it arrives (t + LH), in the demand case of this run
    LHq = int(ai["LH_q"]); arr = np.arange(T) + LHq
    repl = 1.0 - np.minimum(aux["case_nb"][arr] / np.maximum(aux["case_nh"][arr], 1e-9), 1.0)
    aH = cH + retrofit * cB * repl
    cB_site, cG_site = cB, cG
    if flat_bom:      # flat-intensity account: every shipped MW carries the full bill of materials, and nothing is charged to site starts
        aH, cB_site, cG_site = np.full(T, cH + cB + cG), 0.0, 0.0
    D0 = competing_cu(D, aux, scen)
    pot, parts = cu_potential(D, sec_growth, mined_mult=mined_mult)
    ample = variant == "B0"
    mats = {"Cu": dict(I0=float(D["H"].loc[2024, "stocks_eoy"]), aB=np.full(T, cB_site), aG=np.full(T, cG_site), aH=aH, D0=D0)}
    if variant in ("B2", "B3"):
        w_ = dict(WORLDS[world]) if world else dict(cset=cset, replenish=replenish)
        sup, scrap, c = cu_cycle(D, w_["cset"], cu_par, mined_mult=mined_mult, outage=cu_outage, replenish=w_["replenish"])
        e = np.array([c["eps_s"]] * 4); el = np.array([c["eps_l"]] * 4)
        mats["Cu"].update(supply=sup, scrap=scrap, eps_s=e, eps_l=el,
                          D0=D0 * sup.P ** c["eps_s"] * sup.Pd ** (c["eps_l"] - c["eps_s"]))      # IEA path = requests at 2025 price conditions
        rule = "price" if rule == "prorata" else rule
        equip = equip or variant == "B3"
    else:
        mats["Cu"]["supply"] = PotentialSupply(np.full(T, 1e12) if ample else pot, I_target_q=D["H"].loc[2024, "stocks_eoy"] / D["H"].loc[2024, "usage"] * 4.0)
    cfg = dict(T=T, ai=ai, materials=mats, rule=rule, protect=par(D, "protect_share") if protect is None else protect, aux=aux, potential={"Cu": pot}, parts=parts)
    if equip:
        add_equipment(D, cfg, scen, **(eq_over or {}))
    if gallium is not None:
        add_gallium(D, cfg, **gallium)
    return cfg


def add_equipment(D, cfg, scen="steps", lead0=None, pressure=None, expand=None, build_q=None, goes_util=None, goes_expand=None,
                  goes_per_mva=None, goes_per_mva_dc=None, output_gva=None, prod_q=None, anticipate=True):
    """Transformer chain shared with the grid: one order book worked off in proportion to the two backlogs, plant capacity with delayed
    expansion, a production time between the start and the completion of a unit, copper and core steel charged at the start of
    production, GOES mill capacity with a 3-5 year expansion delay.

    The scale of the chain is the annual output of the transformer pool in 2025 (`output_gva`, registry `tr_output_2025`), taken from
    published estimates and independent of the steel content. Core steel per MVA (`goes_per_mva`, both classes; `goes_per_mva_dc`,
    data-centre units only) therefore changes the steel requirement of a given output and nothing else. Electrical steel used outside the
    pool (distribution transformers and other uses) is an exogenous request that brings the mills to the assumed utilisation in 2025; it
    is computed at the central steel content and does not move with the steel content tested.

    Initial state, identical with and without ordering ahead: the transformers of the sites under construction are in stock, the units of
    the sites that are needed before a first order placed in 2025 could arrive are in the pipeline and arrive when needed, and the grid
    order book corresponds to the initial waiting time."""
    g = lambda k, v: par(D, k) if v is None else v
    lead0, pressure, expand, build_q = g("tr_lead0_q", lead0), g("tr_order_pressure", pressure), g("tr_expand", expand), int(g("tr_build_q", build_q))
    goes_util, goes_expand = g("goes_util_2025", goes_util), g("goes_expand_rate", goes_expand)
    gpm_c = par(D, "tr_goes_per_mva") * 1e-6                          # kt per MVA, central
    gpm = g("tr_goes_per_mva", goes_per_mva) * 1e-6
    gpm_dc = gpm if goes_per_mva_dc is None else goes_per_mva_dc * 1e-6
    cpm = par(D, "tr_cu_per_mva") * 1e-6
    b = par(D, "mva_per_mw") * par(D, "pue_ai") * 1000.0              # MVA per GW IT
    cap_q = par(D, "goes_cap_2020") * 1000.0 / 4.0                    # kt per quarter
    PJ = D["PJ"]; idx = flow_q(PJ.index.values, PJ[f"grid_{scen}"].values); idx = idx / idx[0]
    F0 = g("tr_output_2025", output_gva) * 1000.0 / 4.0               # MVA per quarter produced in 2025
    Ogrid = pressure * F0 * idx                                       # MVA per quarter ordered by the grid
    prod_q = par(D, "tr_prod_weeks") / 13.0 if prod_q is None else prod_q
    mats, ai, aux = cfg["materials"], cfg["ai"], cfg["aux"]
    mats["Cu"]["aB"] = mats["Cu"]["aB"] - b * cpm                     # transformer copper is charged at manufacture
    mill_q = int(round(par(D, "goes_mill_lead_yr") * 4))
    other = np.maximum(goes_util * cap_q - gpm_c * F0, 0.0) * idx     # electrical steel used outside the transformer pool
    D0 = np.zeros((4, T)); D0[3] = other
    mats["GOES"] = dict(I0=cap_q * goes_util, supply=CapacitySupply(T, cap_q, g_rate=goes_expand, build_q=mill_q, u_trigger=0.9, I_target_q=1.0),
                        aB=np.zeros(T), aH=np.zeros(T), D0=D0)
    LB = ai["LB_q"]
    wait0 = max(lead0 - prod_q, 0.0)
    n_pre = max(int(np.ceil(lead0)) - LB, 0)                          # quarters of site need that a first order in 2025 would miss
    wip_tr = np.zeros(LB + n_pre); wip_tr[LB:] = b * aux["case_nb"][LB: LB + n_pre]
    cfg["equip"] = dict(F0=F0, b_mva_per_gw=b, mat_per_mva={"Cu": cpm, "GOES": gpm}, mat_per_mva_dc={"Cu": cpm, "GOES": gpm_dc},
                        grid_request_from_orders=["GOES"], Ogrid=Ogrid, backlog_grid0=wait0 * F0, backlog_dc0=0.0, wip_tr_dc=wip_tr,
                        stock_dc0=b * aux["base_nb"][:LB].sum(), expand=expand, build_q=build_q, prod_q=prod_q, anticipate=anticipate,
                        goes_other0=float(other[0]), F_path=None)
    cfg["potential"]["GOES"] = np.full(T, cap_q)


def add_gallium(D, cfg, per_mw=None, growth=None, expand=None, build_q=None, outage=None):
    """High-purity gallium as a capacity-limited stress case (tonnes). Charged to hardware."""
    g = lambda k, v: par(D, k) if v is None else v
    per_mw, growth, expand, build_q = g("ga_per_mw", per_mw), g("ga_other_growth", growth), g("ga_expand_rate", expand), int(g("ga_build_q", build_q))
    cap_q, prod_q = par(D, "ga_hp_cap_2024") / 4.0, par(D, "ga_hp_prod_2024") / 4.0
    tq = (np.arange(T) + 0.5) / 4.0 + 1.0                              # years since 2024
    other = prod_q * (1.0 + growth) ** tq
    D0 = np.zeros((4, T)); D0[3] = other
    cfg["materials"]["Ga"] = dict(I0=prod_q, supply=CapacitySupply(T, cap_q, g_rate=expand, build_q=build_q, u_trigger=0.9, I_target_q=1.0, outage=outage),
                                  aB=np.zeros(T), aH=np.full(T, per_mw), D0=D0)        # kg per MW = t per GW
    cfg["potential"]["Ga"] = np.full(T, cap_q)
