"""Simulation experiments E1-E14. Writes one CSV per experiment to results/."""
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from aimat.inputs import load, build, WORLDS
from aimat.core import simulate, metrics
from aimat.envelope import envelope

pathlib.Path("results").mkdir(exist_ok=True)
D = load(); MP = D["MP"]; mp = lambda k, w="value": float(MP.loc[k, w])
yq = lambda y: (y - 2025 + 1) * 4 - 1                      # index of the last quarter of year y
ann = lambda x, y: x[yq(y) - 3: yq(y) + 1].sum()           # annual sum of a quarterly flow
QUICK = "--quick" in sys.argv


def run_sim(variant, **kw):
    cfg = build(D, variant, **kw); R = simulate(cfg); m = metrics(R)
    Do = cfg["materials"]["Cu"]["D0"].sum(0)
    out = dict(r2030=m["ratio_2030"], r2035=m["ratio_2035"], r2045=m["ratio_2045"], C2030=m["C_2030"], C2035=m["C_2035"], C2045=m["C_2045"], gap_GWyr=m["gap_GWyr"],
               gap_share=m["gap_GWyr"] / (R["Cstar"].sum() * 0.25), ai_cu_Mt=R["dlv"][0, 0].sum() / 1e3, others_served=R["dlv"][0, 1:].sum() / Do.sum(),
               others_2035=ann(R["dlv"][0, 1:].sum(0), 2035) / ann(Do, 2035), others_2045=ann(R["dlv"][0, 1:].sum(0), 2045) / ann(Do, 2045), min_inventory=R["I"][0].min())
    sup = cfg["materials"]["Cu"]["supply"]
    if hasattr(sup, "rec"):
        out.update({f"P{y}": sup.rec["P"][yq(y) - 3: yq(y) + 1].mean() for y in (2030, 2035, 2040, 2045)}, mine_2035=ann(sup.rec["mine"], 2035) / 1e3, sec_2035=ann(sup.rec["secondary"], 2035) / 1e3,
                   mine_2045=ann(sup.rec["mine"], 2045) / 1e3, sec_2045=ann(sup.rec["secondary"], 2045) / 1e3)
    if "equip" in cfg:
        out.update(gate_q=int(R["gate_tr"].sum()), lead_2030=R["lead_q"][yq(2030)], lead_max=R["lead_q"].max())
    return out, cfg, R


def paths():
    """Quarterly trajectories behind the main figures."""
    rows = []
    tq = 2025 + (np.arange(84) + 1) / 4.0
    for case in ("headwinds", "base", "liftoff", "stall"):
        cfg = build(D, "B1", case=case)
        for pr in (0.0, 0.9, 0.95, 0.98, 0.99, 1.0):
            e = envelope(cfg, cfg["potential"], protect=pr, equip=False)
            rows += [dict(kind="envelope", case=case, setting=f"protect={pr}", t=t, C=c, Cstar=cs) for t, c, cs in zip(tq, e["C"], e["Cstar"])]
        for rule in ("ai_priority", "prorata", "ai_residual"):
            _, _, R = run_sim("B1", case=case, rule=rule, protect=1.0)
            rows += [dict(kind="B1", case=case, setting=rule, t=t, C=c, Cstar=cs) for t, c, cs in zip(tq, R["C"], R["Cstar"])]
        for w in WORLDS:
            _, cfg2, R = run_sim("B3", case=case, world=w); sup = cfg2["materials"]["Cu"]["supply"]; Do = cfg2["materials"]["Cu"]["D0"].sum(0)
            rows += [dict(kind="B3", case=case, setting=w, t=t, C=c, Cstar=cs, price=p, mine=mi * 4, secondary=se * 4, others=o / d, ai_cu=a * 4)
                     for t, c, cs, p, mi, se, o, d, a in zip(tq, R["C"], R["Cstar"], sup.rec["P"], sup.rec["mine"], sup.rec["secondary"], R["dlv"][0, 1:].sum(0), Do, R["dlv"][0, 0])]
    cfg = build(D, "B0"); R = simulate(cfg); pot = build(D, "B1")["potential"]["Cu"]
    rows += [dict(kind="balance", case="base", setting="B0", t=t, ai_cu=a * 4, others=o * 4, potential=p * 4) for t, a, o, p in zip(tq, R["req"][0, 0], R["req"][0, 1:].sum(0), pot)]
    for lab, kw in (("cohort", {}), ("flat", dict(flat_bom=True))):
        for case in ("base", "liftoff"):
            R = simulate(build(D, "B0", case=case, **kw))
            rows += [dict(kind="ai_copper", case=case, setting=lab, t=t, ai_cu=a * 4, C=c) for t, a, c in zip(tq, R["req"][0, 0], R["C"])]
    pd.DataFrame(rows).to_csv("results/paths.csv", index=False)


def e1():
    E = []
    for case in ("headwinds", "base", "liftoff", "stall"):
        r, _, _ = run_sim("B0", case=case); E.append(dict(variant="B0", case=case, setting="no supply feedback", **r))
        for rule in ("ai_priority", "prorata", "ai_residual"):
            r, _, _ = run_sim("B1", case=case, rule=rule, protect=1.0); E.append(dict(variant="B1", case=case, setting=rule, **r))
        for w in WORLDS:
            r, _, _ = run_sim("B2", case=case, world=w); E.append(dict(variant="B2", case=case, setting=w, **r))
            r, _, _ = run_sim("B3", case=case, world=w); E.append(dict(variant="B3", case=case, setting=w, **r))
    pd.DataFrame(E).to_csv("results/E1_variants.csv", index=False)


def e2():
    E = []
    for case in ("headwinds", "base", "liftoff", "stall"):
        for bom in ("low", "central", "high"):
            cfg = build(D, "B1", case=case, bom=bom)
            for pr in (0.0, 0.5, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 1.0):
                e = envelope(cfg, cfg["potential"], protect=pr, equip=False)
                E.append(dict(case=case, bom=bom, protect=pr, **{f"r{y}": e["C"][yq(y)] / e["Cstar"][yq(y)] for y in (2030, 2035, 2040, 2045)}, gap_GWyr=e["gap_GWyr"],
                              gap_share=e["gap_GWyr"] / (e["Cstar"].sum() * 0.25), desired_GWyr=e["Cstar"].sum() * 0.25, others_served=e["Xo"].sum() / e["Do"].sum(), solver=e["solver"],
                              ai_cu_Mt=((e["NB"] * (cfg["materials"]["Cu"]["aB"] + cfg["materials"]["Cu"]["aG"])).sum() + (e["NH"] * cfg["materials"]["Cu"]["aH"]).sum()) / 1e3))
    pd.DataFrame(E).to_csv("results/E2_envelope_frontier.csv", index=False)


def e3():
    E = []
    for w in WORLDS:
        for case in ("base", "liftoff"):
            for bom in ("low", "central", "high"):
                a, ca, Ra = run_sim("B2", case=case, world=w, bom=bom); z, cz, Rz = run_sim("B2", case="base", world=w, bom=bom, growth_mult=0.0)
                dAI = (Ra["dlv"][0, 0].sum() - Rz["dlv"][0, 0].sum()) / 1e3; dO = (Ra["dlv"][0, 1:].sum() - Rz["dlv"][0, 1:].sum()) / 1e3
                sa, sz = ca["materials"]["Cu"]["supply"], cz["materials"]["Cu"]["supply"]
                E.append(dict(world=w, case=case, bom=bom, ai_cu_extra_Mt=dAI, others_change_Mt=dO, displacement=-dO / dAI, supply_change_Mt=(sa.rec["refined"].sum() - sz.rec["refined"].sum()) / 1e3,
                              dP2030_pct=100 * (a["P2030"] / z["P2030"] - 1), dP2035_pct=100 * (a["P2035"] / z["P2035"] - 1), dP2040_pct=100 * (a["P2040"] / z["P2040"] - 1),
                              ai_share_of_refined=Ra["dlv"][0, 0].sum() / Ra["dlv"][0].sum(), P2035=a["P2035"], P2040=a["P2040"]))
    pd.DataFrame(E).to_csv("results/E3_ai_marginal_effect.csv", index=False)


def e4():
    E = []
    for label, kw in [("cohort, central", {}), ("flat intensity", dict(flat_bom=True)), ("cohort, retrofit 0.25", dict(retrofit=0.25)), ("cohort, retrofit 0.5", dict(retrofit=0.5)),
                      ("cohort, life 4 yr", dict(life_yr=4)), ("cohort, life 6 yr", dict(life_yr=6)), ("cohort, low BOM", dict(bom="low")), ("cohort, high BOM", dict(bom="high")),
                      ("cohort, Lift-Off", dict(case="liftoff")), ("flat intensity, Lift-Off", dict(case="liftoff", flat_bom=True)), ("cohort, Headwinds", dict(case="headwinds")),
                      ("cohort, stall after 2030", dict(case="stall")), ("cohort, shipments +3.1%/yr after 2035", dict(post_g=0.031))]:
        R = simulate(build(D, "B0", **kw))
        E.append(dict(setting=label, **{f"cu_kt_{y}": ann(R["req"][0, 0], y) for y in (2026, 2030, 2035, 2040, 2045)}, cum_Mt=R["req"][0, 0].sum() / 1e3, C2030=R["C"][yq(2030)], C2035=R["C"][yq(2035)],
                      C2045=R["C"][yq(2045)], ship_2030=ann(R["NH"], 2030), ship_2035=ann(R["NH"], 2035), site_add_2030=ann(R["NB"], 2030), site_add_2035=ann(R["NB"], 2035)))
    pd.DataFrame(E).to_csv("results/E4_cohort_vs_flat.csv", index=False)


def e5():
    E = []
    for bom in ("low", "central", "high"):
        for pr in (0.90, 0.95, 0.98, 0.99, 1.0):
            for gm in (0.5, 1, 1.5, 2, 3, 4, 6, 8, 12):
                cfg = build(D, "B1", case="base", bom=bom, growth_mult=gm); e = envelope(cfg, cfg["potential"], protect=pr, equip=False)
                E.append(dict(bom=bom, protect=pr, growth_mult=gm, gap_share=e["gap_GWyr"] / (e["Cstar"].sum() * 0.25), C2035_desired=e["Cstar"][yq(2035)], C2035=e["C"][yq(2035)], solver=e["solver"]))
    pd.DataFrame(E).to_csv("results/E5_thresholds_envelope.csv", index=False)


def e6():
    """Transformer chain. The output of the pool is an independent input, so each row changes one thing against the central row."""
    E = []
    lo, hi = mp("tr_output_2025", "low"), mp("tr_output_2025", "high")
    cases = [("default", {}), ("no ordering ahead", dict(anticipate=False)), ("initial lead 15 quarters", dict(lead0=15)), ("initial lead 15 quarters, no ordering ahead", dict(lead0=15, anticipate=False)),
             ("order pressure 1.43", dict(pressure=1.43)), ("cautious expansion (0.5)", dict(expand=0.5)), ("cautious expansion, pressure 1.43, no ordering ahead", dict(expand=0.5, pressure=1.43, anticipate=False)),
             ("pool output low", dict(output_gva=lo)), ("pool output low, no ordering ahead", dict(output_gva=lo, anticipate=False)), ("pool output high", dict(output_gva=hi)),
             ("core steel low", dict(goes_per_mva=mp("tr_goes_per_mva", "low"))), ("core steel high", dict(goes_per_mva=mp("tr_goes_per_mva", "high"))),
             ("core steel of data-centre units 4000 kg/MVA", dict(goes_per_mva_dc=4000.0)), ("no GOES mill expansion", dict(goes_expand=0.0)),
             ("no GOES expansion, GOES utilisation 0.95", dict(goes_expand=0.0, goes_util=0.95)), ("no production time", dict(prod_q=0.0)), ("production time doubled", dict(prod_q=2 * mp("tr_prod_weeks") / 13.0)),
             ("production time doubled, no ordering ahead", dict(prod_q=2 * mp("tr_prod_weeks") / 13.0, anticipate=False))]
    for case in ("base", "liftoff"):
        for label, ek in cases:
            r, cfg, R = run_sim("B3", case=case, world="announced_strong", eq_over=ek); gi = R["names"].index("GOES"); eq = cfg["equip"]
            E.append(dict(case=case, setting=label, r2030=r["r2030"], r2035=r["r2035"], r2045=r["r2045"], gap_GWyr=r["gap_GWyr"], gap_share=r["gap_share"], gated_quarters=r["gate_q"], lead_2027=R["lead_q"][yq(2027)], lead_2030=r["lead_2030"],
                          lead_max=r["lead_max"], ai_share_goes=R["dlv"][gi, 0].sum() / R["dlv"][gi].sum(), grid_goes_served=R["dlv"][gi, 2].sum() / R["req"][gi, 2].sum(),
                          ai_orders_share=eq["b_mva_per_gw"] * R["NB"].sum() / R["cumO"][-1], output_GVA_2025=eq["F0"] * 4 / 1e3, output_GVA_2045=R["F"][-1] * 4 / 1e3, ai_orders_GVA_2026=eq["b_mva_per_gw"] * ann(R["NB"], 2026) / 1e3,
                          goes_pool_Mt_2025=eq["mat_per_mva"]["GOES"] * eq["F0"] * 4 / 1e3, goes_other_Mt_2025=eq["goes_other0"] * 4 / 1e3, steel_short_quarters=int((R["fTr"] < 1 - 1e-9).sum())))
    pd.DataFrame(E).to_csv("results/E6_equipment.csv", index=False)


def e7():
    E = []
    out99 = np.ones(84); out99[8:16] = 0.01               # loss of 99% of high-purity supply in 2027-2028
    for rule in ("prorata", "ai_residual"):
        for per_mw in (0.0025, 0.03, 0.3, 1.0, 1.9, 5.1):
            for label, gk in (("default", {}), ("no capacity expansion", dict(expand=0.0)), ("other demand +8%/yr, no expansion", dict(expand=0.0, growth=0.08)), ("two-year loss of 99% of supply", dict(outage=out99))):
                cfg = build(D, "B0", case="base", rule=rule, gallium=dict(per_mw=per_mw, **gk)); R = simulate(cfg); m = metrics(R); gi = R["names"].index("Ga")
                E.append(dict(rule=rule, ga_kg_per_MW=per_mw, setting=label, r2028=R["C"][yq(2028)] / R["Cstar"][yq(2028)], r2030=m["ratio_2030"], r2035=m["ratio_2035"], r2045=m["ratio_2045"],
                              gap_share=m["gap_GWyr"] / (R["Cstar"].sum() * 0.25), ai_ga_t_2030=ann(R["req"][gi, 0], 2030), ai_share_2030=ann(R["req"][gi, 0], 2030) / ann(R["req"][gi].sum(0), 2030),
                              other_served=R["dlv"][gi, 1:].sum() / R["req"][gi, 1:].sum(), cap_2035_t=cfg["materials"]["Ga"]["supply"].cap_path[yq(2035)] * 4))
    pd.DataFrame(E).to_csv("results/E7_gallium_stress.csv", index=False)


def e8():
    E = []
    cfg = build(D, "B1", case="base"); pot = cfg["potential"]["Cu"]; Do = cfg["materials"]["Cu"]["D0"].sum(0)
    e0 = envelope(cfg, cfg["potential"], protect=1.0, equip=False)
    moving = pot < Do                                      # quarters in which the protected delivery equals the potential and moves with it
    for step in (0.001, 0.01):
        e1_ = envelope(cfg, {"Cu": pot * (1 + step)}, protect=1.0, equip=False)
        E.append(dict(setting="envelope, competing uses fully protected", relaxation=f"copper potential +{step:.1%}", extra_Mt=pot.sum() * step / 1e3, gain_GWyr=e1_["served_GWyr"] - e0["served_GWyr"],
                      dual_prediction_GWyr=float(((e0["dual_supply"][0] - np.where(moving, e0["dual_protect"][0], 0.0)) * pot * step).sum())))
    E.append(dict(setting="envelope, competing uses fully protected", relaxation="value of 1 Mt of extra copper in a surplus quarter", extra_Mt=1.0, gain_GWyr=float(e0["dual_supply"][0][~moving].mean() * 1e3),
                  dual_prediction_GWyr=float(e0["dual_supply"][0][~moving].mean() * 1e3)))
    E.append(dict(setting="envelope, competing uses fully protected", relaxation="reference: served, desired, gap (GW-years); surplus quarters", extra_Mt=float((~moving).sum()), gain_GWyr=e0["served_GWyr"],
                  dual_prediction_GWyr=e0["Cstar"].sum() * 0.25))
    # finite intervention: the least additional copper with which the fully protected bound reaches the capacity path of ample supply.
    # A dual value is a local derivative and cannot be extrapolated to the whole gap, so the quantity is obtained by a separate programme.
    for case in ("base", "liftoff"):
        c = build(D, "B1", case=case); p_ = c["potential"]["Cu"]; surplus = np.where(p_ >= c["materials"]["Cu"]["D0"].sum(0))[0]
        ref = envelope(c, c["potential"], protect=1.0, equip=False); amp = envelope(c, {"Cu": np.full(84, 1e12)}, protect=0.0, equip=False)
        aicu = lambda e_: ((e_["NB"] * (c["materials"]["Cu"]["aB"] + c["materials"]["Cu"]["aG"])).sum() + (e_["NH"] * c["materials"]["Cu"]["aH"]).sum()) / 1e3
        for label, qs in (("surplus quarters", surplus), ("any quarter", np.arange(84))):
            m = envelope(c, c["potential"], protect=1.0, equip=False, target_C=amp["C"], extra_quarters=qs)
            E.append(dict(setting=f"finite intervention, {case}", relaxation=f"least additional copper for the ample-supply path, injected in {label}", extra_Mt=m["extra"].sum() / 1e3,
                          gain_GWyr=amp["served_GWyr"] - ref["served_GWyr"], dual_prediction_GWyr=float(ref["dual_supply"][0][surplus].mean() * m["extra"].sum())))
        E.append(dict(setting=f"finite intervention, {case}", relaxation="copper of the AI capacity not built (ample supply minus protected bound)", extra_Mt=aicu(amp) - aicu(ref), gain_GWyr=amp["served_GWyr"] - ref["served_GWyr"]))
        E.append(dict(setting=f"finite intervention, {case}", relaxation="cumulative supply potential (Mt); gap left without intervention (GW-years)", extra_Mt=p_.sum() / 1e3, gain_GWyr=ref["gap_GWyr"], dual_prediction_GWyr=amp["gap_GWyr"]))
        for pr in (1.0, 0.99):        # the bound holds for cumulative GW-years, not quarter by quarter
            R = simulate(build(D, "B1", case=case, rule="ai_residual", protect=pr)); eb = envelope(c, c["potential"], protect=pr, equip=False); dq = R["C"] - eb["C"]
            E.append(dict(setting=f"bound against simulation, {case}", relaxation=f"protect {pr:g}: quarters with simulated capacity above the optimal path; largest excess (GW); simulated GW-years", extra_Mt=float((dq > 1e-6).sum()),
                          gain_GWyr=float(dq.max()), dual_prediction_GWyr=float(np.minimum(R["C"], R["Cstar"]).sum() * 0.25)))
    served = lambda **kw: simulate(build(D, "B1", **kw))["C"].sum() * 0.25
    base = dict(case="base", rule="ai_residual", protect=1.0); ref = served(**base)
    cu = tuple(mp(k) for k in ("cu_H", "cu_B", "cu_G"))
    for label, kw in [("mined copper +0.1%", dict(mined_mult=1.001)), ("mined copper +1%", dict(mined_mult=1.01)), ("AI copper intensity -1%", dict(cu_over=tuple(0.99 * c for c in cu))),
                      ("AI copper intensity -10%", dict(cu_over=tuple(0.90 * c for c in cu))), ("protected share of competing uses -1 pp", dict(protect=0.99)), ("hardware life +1 yr (larger stock per shipment)", dict(life_yr=6)),
                      ("site lead time -1 quarter", dict(LB=7))]:
        k = dict(base); k.update(kw); E.append(dict(setting="B1 simulation, AI as residual user", relaxation=label, gain_GWyr=served(**k) - ref))
    pd.DataFrame(E).to_csv("results/E8_relaxation.csv", index=False)


def e9():
    cu = {k: mp(k) for k in ("cu_H", "cu_B", "cu_G")}
    site = (cu["cu_H"], cu["cu_B"] * 0.85 * 0.9, cu["cu_G"])
    levers = [("reference", {}, 1.0), ("site copper -23.5% (800 V DC -15%, aluminium for 10% of the rest)", dict(cu_over=site), 1.0), ("hardware kept one year longer", dict(life_actual=6.0), 1.0),
              ("secondary copper +20%", {}, 1.2), ("all three", dict(cu_over=site, life_actual=6.0), 1.2)]
    E = []
    for case in ("base", "liftoff"):
        for label, kw, rm in levers:
            cfgA = build(D, "B1", case=case, **kw); parts = cfgA["parts"]
            pot = np.minimum(mp("prim_yield") * parts["mined"] + parts["sec"] * rm, parts["refcap"])
            eA = envelope(cfgA, {"Cu": pot}, protect=1.0, equip=False)
            row = dict(case=case, lever=label, env_gap_share=eA["gap_GWyr"] / (eA["Cstar"].sum() * 0.25), env_served_GWyr=eA["served_GWyr"])
            for w in ("announced_strong", "announced_weak"):
                c0 = D["CU"][D["CU"]["set"] == WORLDS[w]["cset"]].set_index("param")["value"]
                r, _, _ = run_sim("B2", case=case, world=w, cu_par=dict(rho_sec=float(c0["rho_sec"]) * rm), **kw)
                row.update({f"{w}_others_served": r["others_served"], f"{w}_P2035": r["P2035"], f"{w}_ai_cu_Mt": r["ai_cu_Mt"], f"{w}_r2035": r["r2035"]})
            E.append(row)
    pd.DataFrame(E).to_csv("results/E9_mitigation.csv", index=False)
    # copper leaving use in AI hardware compared with total secondary refined supply
    cfg = build(D, "B2", case="base", world="announced_strong"); R = simulate(cfg)
    out = R["eol"]["Cu"]["ai_hw"]; sec = cfg["materials"]["Cu"]["supply"].rec["secondary"]      # hardware installed from 2025 on; earlier hardware is in the historical stock
    pd.DataFrame([dict(year=y, ai_hardware_copper_leaving_use_kt=ann(out, y), secondary_refined_supply_kt=ann(sec, y)) for y in (2028, 2030, 2035, 2040, 2045)]).to_csv("results/E9_ai_hardware_scrap.csv", index=False)


PARS = [("cu_H", mp("cu_H", "low"), mp("cu_H", "high")), ("cu_B", mp("cu_B", "low"), mp("cu_B", "high")), ("cu_G", mp("cu_G", "low"), mp("cu_G", "high")),
        ("growth_mult", 0.64, 1.63), ("life_yr", 4.0, 6.0), ("retrofit", 0.0, 0.5), ("post_g", 0.0, 0.031), ("LB_q", 6.0, 12.0), ("mined_mult", 0.95, 1.05), ("sec_growth", 0.02, 0.04),
        ("protect", 0.95, 1.0), ("replenish", 0.0, 1.0), ("eps_K", 0.16, 0.85), ("eps_l", 0.09, 0.57), ("eps_s", 0.02, 0.25), ("eps_chi", 0.0, 0.6), ("price_b", 1.0, 2.0), ("rho_max", 0.4, 0.7),
        ("demand_scen", 0.0, 3.0)]
NAMES = [p[0] for p in PARS]; BND = {p[0]: (p[1], p[2]) for p in PARS}; SC = ["cps", "steps", "hds"]
CENTRAL = {"cu_H": mp("cu_H"), "cu_B": mp("cu_B"), "cu_G": mp("cu_G"), "growth_mult": 1.0, "life_yr": 5.0, "retrofit": 0.0, "post_g": 0.0, "LB_q": 8.0, "mined_mult": 1.0, "sec_growth": mp("sec_growth"),
           "protect": 1.0, "replenish": 0.5, "eps_K": 0.45, "eps_l": 0.25, "eps_s": 0.13, "eps_chi": 0.4, "price_b": 1.5, "rho_max": 0.5, "demand_scen": 1.5}
OUT = ["envelope gap share", "log copper price 2035", "competing uses served", "AI copper 2025-45 (Mt)", "AI capacity ratio 2035 (price world)"]


def evaluate(v, which="all"):
    scen = SC[min(int(v["demand_scen"]), 2)]
    common = dict(case="base", growth_mult=v["growth_mult"], life_yr=round(v["life_yr"] * 4) / 4, retrofit=v["retrofit"], post_g=v["post_g"], LB=int(round(v["LB_q"])), scen=scen,
                  cu_over=(v["cu_H"], v["cu_B"], v["cu_G"]), mined_mult=v["mined_mult"])
    y1 = np.nan
    if which in ("all", "gap"):
        cfg1 = build(D, "B1", sec_growth=v["sec_growth"], **common); e = envelope(cfg1, cfg1["potential"], protect=v["protect"], equip=False); y1 = e["gap_GWyr"] / (e["Cstar"].sum() * 0.25)
        if which == "gap":
            return y1
    cfg2 = build(D, "B2", cset="calibrated", replenish=v["replenish"], cu_par=dict(eps_K=v["eps_K"], eps_l=v["eps_l"], eps_s=v["eps_s"], eps_chi=v["eps_chi"], price_b=v["price_b"], rho_max=v["rho_max"]), **common)
    R = simulate(cfg2); sup = cfg2["materials"]["Cu"]["supply"]; Do = cfg2["materials"]["Cu"]["D0"].sum(0); lp = np.log(sup.rec["P"][yq(2035) - 3: yq(2035) + 1].mean())
    if which == "price":
        return lp
    return [y1, lp, R["dlv"][0, 1:].sum() / Do.sum(), R["dlv"][0, 0].sum() / 1e3, R["C"][yq(2035)] / R["Cstar"][yq(2035)]]


def e10():
    from SALib.sample import morris as ms, sobol as ss
    from SALib.analyze import morris as ma, sobol as sa
    prob = dict(num_vars=len(PARS), names=NAMES, bounds=[list(BND[n]) for n in NAMES])
    X = ms.sample(prob, N=20 if QUICK else 60, num_levels=4, seed=11); Y = np.array([evaluate(dict(zip(NAMES, x))) for x in X])
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for j, on in enumerate(OUT):
            a = ma.analyze(prob, X, Y[:, j], num_levels=4)
            rows += [dict(output=on, param=n, mu_star=m, sigma=s) for n, m, s in zip(NAMES, a["mu_star"], a["sigma"])]
    pd.DataFrame(rows).to_csv("results/E10_morris.csv", index=False)
    pd.DataFrame([dict(output=on, min=np.nanmin(Y[:, j]), max=np.nanmax(Y[:, j]), mean=np.nanmean(Y[:, j]), runs=len(X)) for j, on in enumerate(OUT)]).to_csv("results/E10_morris_output_ranges.csv", index=False)
    rows = []
    for which, sub, N in (("gap", ["mined_mult", "protect", "growth_mult", "cu_G", "cu_H", "cu_B", "demand_scen", "LB_q"], 64 if QUICK else 256),
                          ("price", ["eps_s", "eps_l", "replenish", "eps_K", "price_b", "mined_mult", "growth_mult", "demand_scen"], 64 if QUICK else 512)):
        pr = dict(num_vars=len(sub), names=sub, bounds=[list(BND[n]) for n in sub])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Xs = ss.sample(pr, N, calc_second_order=False, seed=7)
            Ys = np.array([evaluate({**CENTRAL, **dict(zip(sub, x))}, which) for x in Xs]); a = sa.analyze(pr, Ys, calc_second_order=False, seed=7)
        rows += [dict(output=which, param=n, S1=s1, S1_conf=c1, ST=st, ST_conf=ct, runs=len(Xs), share_above_5pct=float((Ys > 0.05).mean()) if which == "gap" else np.nan)
                 for n, s1, c1, st, ct in zip(sub, a["S1"], a["S1_conf"], a["ST"], a["ST_conf"])]
    pd.DataFrame(rows).to_csv("results/E10_sobol.csv", index=False)


def e11():
    E = []
    rate = pd.read_csv("data/model/cu_rate_closure.csv").set_index("param")["value"]
    def add(label, variant, **kw):
        r, _, _ = run_sim(variant, **kw)
        E.append(dict(test=label, variant=variant, r2030=r["r2030"], r2035=r["r2035"], r2045=r["r2045"], gap_share=r["gap_share"], ai_cu_Mt=r["ai_cu_Mt"], others_2035=r["others_2035"], P2035=r.get("P2035", np.nan)))
    rk = dict(case="base", rule="ai_residual", protect=0.99)
    add("reference (99% protected): fixed delays, fixed hardware life, catch-up", "B1", **rk)
    add("Erlang-3 construction delays", "B1", delay_kind="erlang", **rk)
    add("Weibull hardware life (shape 3)", "B1", shape_H=3.0, **rk)
    add("lost starts not ordered again", "B1", theta=0.0, **rk)
    add("pro rata allocation", "B1", case="base", rule="prorata")
    add("pro rata allocation, half of the lost starts ordered again", "B1", case="base", rule="prorata", theta=0.5)
    add("pro rata allocation, lost starts not ordered again", "B1", case="base", rule="prorata", theta=0.0)
    for w in WORLDS:
        add(f"{w}: stock-to-use price curve", "B2", case="base", world=w)
        add(f"{w}: rate-of-change price rule", "B2", case="base", world=w, cu_par=dict(closure="rate", beta=float(rate["beta"]), cov_star=float(rate["cov_star"])))
        add(f"{w}: Erlang delays and Weibull life", "B2", case="base", world=w, delay_kind="erlang", shape_H=3.0)
        add(f"{w}: AI starts respond to copper price (elasticity 0.05)", "B2", case="base", world=w, eps_ai=0.05)
        add(f"{w}: one-year loss of 25% of mine output in 2028", "B2", case="base", world=w, cu_outage=np.where((np.arange(84) >= 12) & (np.arange(84) < 16), 0.75, 1.0))
    pd.DataFrame(E).to_csv("results/E11_structural.csv", index=False)


def e12():
    """AI demand that responds to the copper price: the capacity target is lowered while copper is dearer than in 2025.
    The elasticity that the cost share of copper suggests is about 0.01 to 0.03; larger values are stress settings."""
    E = []
    for w in WORLDS:
        for case in ("base", "liftoff"):
            for eps in (0.0, 0.02, 0.1, 0.25, 0.5):
                r, _, _ = run_sim("B2", case=case, world=w, eps_target=eps)
                E.append(dict(world=w, case=case, eps_target=eps, r2030=r["r2030"], r2035=r["r2035"], r2045=r["r2045"], gap_share=r["gap_share"], others_2045=r["others_2045"], P2035=r["P2035"], P2045=r["P2045"]))
            for th in (0.5, 0.0):          # re-ordering of lost starts has no effect where the price clears the market
                r, _, _ = run_sim("B2", case=case, world=w, theta=th)
                E.append(dict(world=w, case=case, eps_target=0.0, theta=th, r2030=r["r2030"], r2035=r["r2035"], r2045=r["r2045"], gap_share=r["gap_share"], others_2045=r["others_2045"], P2035=r["P2035"], P2045=r["P2045"]))
    pd.DataFrame(E).to_csv("results/E12_ai_demand.csv", index=False)


def e13():
    """Geologically constrained copper supply. Metal output of the reference mine path declines by a given rate per year on top of the
    published project list, as it would if ore throughput kept to the list and the grade fell faster. In the setting "none" mine capacity
    does not respond to the price at all (eps_K = 0). The bound uses the same decline of the mined part of the supply potential."""
    E, P = [], []; tm = (np.arange(84) + 0.5) / 4.0; yrs = range(2025, 2046)
    for case in ("base", "liftoff"):
        for d in (0.0, 0.01, 0.015, 0.02, 0.03):
            mult = (1.0 - d) ** tm
            cfg = build(D, "B1", case=case, mined_mult=mult)
            for pr in (0.9, 0.95, 0.99, 1.0):
                e = envelope(cfg, cfg["potential"], protect=pr, equip=False)
                E.append(dict(kind="bound", case=case, decline=d, protect=pr, gap_share=e["gap_GWyr"] / (e["Cstar"].sum() * 0.25), solver=e["solver"]))
            for resp, over in (("weak", {}), ("none", dict(eps_K=0.0))):
                for eps in (0.0, 0.02, 0.1):
                    r, c2, R = run_sim("B2", case=case, world="announced_weak", cu_par=over, mined_mult=mult, eps_target=eps)
                    rec = c2["materials"]["Cu"]["supply"].rec; at = np.where(rec["P"] > 9.99)[0]
                    E.append(dict(kind="market", case=case, decline=d, response=resp, eps_target=eps, r2035=r["r2035"], r2045=r["r2045"], gap_share=r["gap_share"], others_2035=r["others_2035"], others_2045=r["others_2045"],
                                  P2035=r["P2035"], P2045=r["P2045"], mine_2035=r["mine_2035"], mine_2045=r["mine_2045"], quarters_at_ceiling=len(at), first_ceiling_year=2025 + at[0] // 4 if len(at) else np.nan))
                    if eps == 0.0: P += [dict(case=case, decline=d, response=resp, year=y, mine_Mt=ann(rec["mine"], y) / 1e3, price=rec["P"][yq(y) - 3: yq(y) + 1].mean()) for y in yrs]
    pd.DataFrame(E).to_csv("results/E13_geology.csv", index=False); pd.DataFrame(P).to_csv("results/E13_geology_paths.csv", index=False)


def e14():
    """Two bottlenecks outside the global material balance, as stress settings.
    trade : a share of mine output is unavailable to the market during 2028-2032 (export restrictions seen from the importing side).
    power : sites are complete but wait for electricity longer than developers planned. Material use is unchanged; capacity counts as
            served only when the site has power. `share` is the share of new sites that is affected."""
    E = []
    for case in ("base", "liftoff"):
        for loss in (0.0, 0.1, 0.2, 0.3):
            m = np.ones(84); m[12:32] = 1.0 - loss
            cfg = build(D, "B1", case=case, mined_mult=m)
            for pr in (0.9, 0.95, 0.99, 1.0):
                e = envelope(cfg, cfg["potential"], protect=pr, equip=False)
                E.append(dict(kind="trade_bound", case=case, loss=loss, protect=pr, gap_share=e["gap_GWyr"] / (e["Cstar"].sum() * 0.25), solver=e["solver"]))
            for w in ("announced_strong", "announced_weak"):
                r, c2, R = run_sim("B2", case=case, world=w, mined_mult=m); rec = c2["materials"]["Cu"]["supply"].rec; Do = c2["materials"]["Cu"]["D0"].sum(0)
                k = slice(12, 32)
                E.append(dict(kind="trade_market", case=case, loss=loss, world=w, min_ratio=(R["C"] / R["Cstar"][:84])[k].min(), r2035=r["r2035"], gap_share=r["gap_share"], price_peak=rec["P"][k].max(), price_mean=rec["P"][k].mean(),
                              others_window=R["dlv"][0, 1:].sum(0)[k].sum() / Do[k].sum()))
        _, _, R = run_sim("B2", case=case, world="announced_strong")
        for wait in (4, 8, 12, 16):
            for share in (0.25, 0.5, 1.0):
                late = np.array([R["JB"][max(t - wait + 1, 0): t + 1].sum() for t in range(84)]) * share
                P = np.minimum(R["B"] - late, R["C"]); idle = R["C"] - P
                E.append(dict(kind="power", case=case, wait_yr=wait / 4, share=share, r2030=P[yq(2030)] / R["Cstar"][yq(2030)], r2035=P[yq(2035)] / R["Cstar"][yq(2035)], r2045=P[yq(2045)] / R["Cstar"][yq(2045)],
                              gap_share=np.maximum(R["Cstar"][:84] - P, 0).sum() / R["Cstar"][:84].sum(), idle_max_GW=idle.max(), idle_GWyr=idle.sum() * 0.25))
    pd.DataFrame(E).to_csv("results/E14_trade_power.csv", index=False)


if __name__ == "__main__":
    for f in (paths, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14):
        f(); print("done", f.__name__, flush=True)
