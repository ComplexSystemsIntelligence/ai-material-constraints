"""Named key numbers quoted in the article, read from the result tables."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from aimat.inputs import load, build, par

D = load(); R = {f.stem: pd.read_csv(f) for f in pathlib.Path("results").glob("E*.csv")}
yq = lambda y: (y - 2025 + 1) * 4 - 1; ann = lambda x, y: x[yq(y) - 3: yq(y) + 1].sum()
KN = {}
def kn(name, value, unit="", src=""): KN[name] = dict(value=float(value), unit=unit, source=src)
E1 = R["E1_variants"]; g1 = lambda v, c, s, col: float(E1[(E1.variant == v) & (E1.case == c) & (E1.setting == s)][col].iloc[0])
for c in ("headwinds", "base", "liftoff", "stall"):
    for y in (2030, 2035, 2045): kn(f"C{y}_{c}", g1("B0", c, "no supply feedback", f"C{y}"), "GW IT", "E1")
    kn(f"aicu_{c}", g1("B0", c, "no supply feedback", "ai_cu_Mt"), "Mt", "E1")
    for rule in ("ai_priority", "prorata", "ai_residual"):
        for y in (2030, 2035, 2045): kn(f"B1_{rule}_{c}_r{y}", g1("B1", c, rule, f"r{y}"), "", "E1")
        for col, tag in (("gap_share", "gap"), ("others_2035", "others2035"), ("others_2045", "others2045")): kn(f"B1_{rule}_{c}_{tag}", g1("B1", c, rule, col), "", "E1")
    for w in ("announced_strong", "replenish_weak", "announced_weak"):
        for v in ("B2", "B3"):
            kn(f"{v}_{w}_{c}_r2035", g1(v, c, w, "r2035"), "", "E1"); kn(f"{v}_{w}_{c}_gap", g1(v, c, w, "gap_share"), "", "E1")
        for col in ("P2030", "P2035", "P2040", "P2045", "others_2035", "others_2045", "mine_2035", "sec_2035", "mine_2045", "sec_2045"): kn(f"B2_{w}_{c}_{col}", g1("B2", c, w, col), "", "E1")
E2 = R["E2_envelope_frontier"]
for c in ("headwinds", "base", "liftoff", "stall"):
    for b in ("low", "central", "high"):
        for pr in (0.0, 0.9, 0.95, 0.98, 0.99, 1.0):
            r = E2[(E2.case == c) & (E2.bom == b) & (np.isclose(E2.protect, pr))].iloc[0]
            kn(f"env_{c}_{b}_p{pr}_gap", r.gap_share, "", "E2"); kn(f"env_{c}_{b}_p{pr}_others", r.others_served, "", "E2"); kn(f"env_{c}_{b}_p{pr}_aicu", r.ai_cu_Mt, "Mt", "E2")
            if b == "central":
                for y in (2030, 2035, 2045): kn(f"env_{c}_p{pr}_r{y}", r[f"r{y}"], "", "E2")
E3 = R["E3_ai_marginal_effect"]
kn("disp_min", E3.displacement.min(), "", "E3"); kn("disp_max", E3.displacement.max(), "", "E3"); kn("disp_median", E3.displacement.median(), "", "E3")
kn("aishare_min", E3.ai_share_of_refined.min(), "", "E3"); kn("aishare_max", E3.ai_share_of_refined.max(), "", "E3")
bc = E3[(E3.case == "base") & (E3.bom == "central")]
kn("dP2030_base_central_min", bc.dP2030_pct.min(), "%", "E3"); kn("dP2030_base_central_max", bc.dP2030_pct.max(), "%", "E3"); kn("dP2030_max", E3.dP2030_pct.max(), "%", "E3"); kn("dP2035_absmax", E3.dP2035_pct.abs().max(), "%", "E3")
kn("aicu_extra_base_central", bc.ai_cu_extra_Mt.iloc[0], "Mt", "E3"); kn("aicu_extra_min", E3.ai_cu_extra_Mt.min(), "Mt", "E3"); kn("aicu_extra_max", E3.ai_cu_extra_Mt.max(), "Mt", "E3")
E4 = R["E4_cohort_vs_flat"].set_index("setting")
for s, tag in (("cohort, central", "cohort"), ("flat intensity", "flat"), ("cohort, retrofit 0.25", "retro25"), ("cohort, retrofit 0.5", "retro50"), ("cohort, low BOM", "lowbom"), ("cohort, high BOM", "highbom"), ("cohort, Lift-Off", "cohort_lo"),
               ("flat intensity, Lift-Off", "flat_lo"), ("cohort, life 4 yr", "life4"), ("cohort, life 6 yr", "life6"), ("cohort, shipments +3.1%/yr after 2035", "postg")):
    for col in ("cu_kt_2026", "cu_kt_2030", "cu_kt_2035", "cu_kt_2045", "cum_Mt", "C2045"): kn(f"E4_{tag}_{col}", E4.loc[s, col], "", "E4")
for col in ("ship_2030", "site_add_2030", "ship_2035", "site_add_2035"): kn(col, E4.loc["cohort, central", col], "GW/yr", "E4")
AM = pd.read_csv("data/model/amoah_reference.csv").set_index("year"); am = AM.amoah_total_copper_kt
kn("amoah_cu_2030", am.loc[2030], "kt", "Amoah supplement"); kn("amoah_cu_2035", am.loc[2035], "kt", "Amoah supplement")
kn("amoah_cap_2035", AM.loc[2035, "amoah_new_ai_capacity_gw_it"], "GW IT", "Amoah supplement"); kn("amoah_cu_per_mw_2035", AM.loc[2035, "amoah_total_cu_t_per_mw"], "t/MW IT", "Amoah supplement")
# like-for-like split of the 2035 contrast: accounting (same shipments, same intensities), intensity with grid attribution, capacity path
tot_ = par(D, "cu_H") + par(D, "cu_B") + par(D, "cu_G")
kn("dec_accounting_2035", KN["E4_flat_cu_kt_2035"]["value"] / KN["E4_cohort_cu_kt_2035"]["value"], "", "E4"); kn("dec_intensity_2035", AM.loc[2035, "amoah_total_cu_t_per_mw"] / tot_, "", "Amoah supplement, model_parameters")
kn("dec_path_2035", AM.loc[2035, "amoah_total_copper_kt"] / AM.loc[2035, "amoah_total_cu_t_per_mw"] / (KN["E4_flat_cu_kt_2035"]["value"] / tot_), "", "Amoah supplement, E4")
kn("dec_total_2035", am.loc[2035] / KN["E4_cohort_cu_kt_2035"]["value"], "", "E4"); kn("amoah_cap_over_netgrowth_2035", AM.loc[2035, "amoah_new_ai_capacity_gw_it"] / KN["site_add_2035"]["value"], "", "E4")
E8 = R["E8_relaxation"]
kn("dual_GWyr_per_Mt", E8[E8.relaxation.str.contains("1 Mt")].gain_GWyr.iloc[0], "GW-yr/Mt", "E8"); r = E8[E8.relaxation.str.contains("reference")].iloc[0]
kn("env_served_ref", r.gain_GWyr, "GW-yr", "E8"); kn("env_desired_ref", r.dual_prediction_GWyr, "GW-yr", "E8"); kn("surplus_quarters", r.extra_Mt, "quarters", "E8")
r = E8[E8.relaxation == "copper potential +0.1%"].iloc[0]; kn("fd_gain_01", r.gain_GWyr, "GW-yr", "E8"); kn("dual_gain_01", r.dual_prediction_GWyr, "GW-yr", "E8"); kn("extra_Mt_01", r.extra_Mt, "Mt", "E8")
cfg = build(D, "B1"); pot = cfg["potential"]["Cu"]; Do = cfg["materials"]["Cu"]["D0"].sum(0)
kn("potential_cum_Mt", pot.sum() / 1e3, "Mt", "inputs")
for c_, tag in (("base", ""), ("liftoff", "_liftoff")):      # finite gap from a separate minimisation, not from the dual value
    fi = E8[E8.setting == f"finite intervention, {c_}"]
    kn(f"gap_in_Mt{tag}", fi[fi.relaxation.str.contains("surplus quarters")].extra_Mt.iloc[0], "Mt", "E8"); kn(f"gap_in_Mt_anyq{tag}", fi[fi.relaxation.str.contains("any quarter")].extra_Mt.iloc[0], "Mt", "E8")
    kn(f"gap_in_Mt_notbuilt{tag}", fi[fi.relaxation.str.contains("not built")].extra_Mt.iloc[0], "Mt", "E8"); kn(f"gap_in_pct_potential{tag}", 100 * KN[f"gap_in_Mt{tag}"]["value"] / fi[fi.relaxation.str.contains("cumulative supply potential")].extra_Mt.iloc[0], "%", "E8")
    kn(f"gap_ample_GWyr{tag}", fi[fi.relaxation.str.contains("cumulative supply potential")].dual_prediction_GWyr.iloc[0], "GW-yr", "E8")
    bs = E8[(E8.setting == f"bound against simulation, {c_}") & E8.relaxation.str.contains("protect 1:")].iloc[0]
    kn(f"sim_above_bound_q{tag}", bs.extra_Mt, "quarters", "E8"); kn(f"sim_above_bound_GW{tag}", bs.gain_GWyr, "GW", "E8"); kn(f"sim_resid_GWyr{tag}", bs.dual_prediction_GWyr, "GW-yr", "E8")
kn("gap_dual_extrapolated_Mt", (KN["env_desired_ref"]["value"] - KN["env_served_ref"]["value"]) / KN["dual_GWyr_per_Mt"]["value"], "Mt", "E8 (not used in the text: a local dual value does not give a finite quantity)")
for y in (2030, 2035, 2040, 2045):
    kn(f"pot_over_comp_{y}", ann(pot, y) / ann(Do, y), "", "inputs"); kn(f"potential_{y}", ann(pot, y), "kt", "inputs"); kn(f"competing_{y}", ann(Do, y), "kt", "inputs")
E6 = R["E6_equipment"]; d = E6[E6.setting == "default"].iloc[0]
kn("tr_ai_orders_GVA_2026", d.ai_orders_GVA_2026, "GVA/yr", "E6"); kn("tr_ai_orders_share", d.ai_orders_share, "", "E6"); kn("tr_ai_share_goes", d.ai_share_goes, "", "E6")
kn("tr_goes_pool_Mt_2025", d.goes_pool_Mt_2025, "Mt/yr", "E6"); kn("tr_goes_other_Mt_2025", d.goes_other_Mt_2025, "Mt/yr", "E6")
L6 = E6[E6.case == "liftoff"].set_index("setting"); B6 = E6[E6.case == "base"].set_index("setting"); noah = L6.index.str.contains("no ordering ahead")
queue = ["default", "initial lead 15 quarters", "order pressure 1.43", "cautious expansion (0.5)", "pool output low", "pool output high", "production time doubled"]     # lead-time, order-book and scale settings with ordering ahead
kn("tr_gap_default_lo", L6.loc["default", "gap_share"], "", "E6"); kn("tr_gap_default_base", B6.loc["default", "gap_share"], "", "E6")
kn("tr_gap_ahead_queue_max", max(L6.loc[queue, "gap_share"].max(), B6.loc[queue, "gap_share"].max()), "", "E6"); kn("tr_r2035_ahead_queue_min", min(L6.loc[queue, "r2035"].min(), B6.loc[queue, "r2035"].min()), "", "E6")
kn("tr_gap_noahead_min", L6[noah].gap_share.min(), "", "E6"); kn("tr_gap_noahead_max", L6[noah].gap_share.max(), "", "E6"); kn("tr_r2030_noahead_min", L6[noah].r2030.min(), "", "E6"); kn("tr_r2030_noahead_max", L6[noah].r2030.max(), "", "E6")
kn("tr_gap_noahead_default", L6.loc["no ordering ahead", "gap_share"], "", "E6"); kn("tr_gap_noahead_base_min", B6[noah].gap_share.min(), "", "E6"); kn("tr_gap_noahead_base_max", B6[noah].gap_share.max(), "", "E6")
kn("tr_gap_steel_high", L6.loc["core steel high", "gap_share"], "", "E6"); kn("tr_r2030_steel_high", L6.loc["core steel high", "r2030"], "", "E6"); kn("tr_grid_goes_steel_high", L6.loc["core steel high", "grid_goes_served"], "", "E6")
kn("tr_grid_goes_default", L6.loc["default", "grid_goes_served"], "", "E6"); kn("tr_gap_dcsteel", L6.loc["core steel of data-centre units 4000 kg/MVA", "gap_share"], "", "E6")
kn("tr_gap_noprod", L6.loc["no production time", "gap_share"], "", "E6"); kn("tr_gap_prod2", L6.loc["production time doubled", "gap_share"], "", "E6"); kn("tr_gap_prod2_noahead", L6.loc["production time doubled, no ordering ahead", "gap_share"], "", "E6")
kn("tr_lead_max_central", L6.loc["default", "lead_max"], "quarters", "E6"); kn("tr_output_2045", L6.loc["default", "output_GVA_2045"], "GVA/yr", "E6")
b3 = E1[E1.variant == "B3"]; kn("B3_gap_max", b3.gap_share.max(), "", "E1"); kn("B3_r_min", b3[["r2030", "r2035", "r2045"]].min().min(), "", "E1")
E7 = R["E7_gallium_stress"]; p = E7[E7.rule == "prorata"]
kn("ga_share_min", p.ai_share_2030.min(), "", "E7"); kn("ga_share_max", p.ai_share_2030.max(), "", "E7"); kn("ga_default_r2045_min", p[p.setting == "default"].r2045.min(), "", "E7"); kn("ga_default_r2030_min", p[p.setting == "default"].r2030.min(), "", "E7")
kn("ga_noexp_r2045_min", p[p.setting == "no capacity expansion"].r2045.min(), "", "E7"); kn("ga_noexp_r2045_max", p[p.setting == "no capacity expansion"].r2045.max(), "", "E7")
kn("ga_outage_r2028_min", p[p.setting == "two-year loss of 99% of supply"].r2028.min(), "", "E7"); kn("ga_outage_r2028_max", p[p.setting == "two-year loss of 99% of supply"].r2028.max(), "", "E7")
kn("ga_outage_r2030_min", p[p.setting == "two-year loss of 99% of supply"].r2030.min(), "", "E7")
E9 = R["E9_mitigation"]
for c in ("base", "liftoff"):
    for lev, tag in (("reference", "ref"), ("site copper -23.5% (800 V DC -15%, aluminium for 10% of the rest)", "site"), ("hardware kept one year longer", "life"), ("secondary copper +20%", "sec"), ("all three", "all")):
        r = E9[(E9.case == c) & (E9.lever == lev)].iloc[0]
        kn(f"E9_{c}_{tag}_gap", r.env_gap_share, "", "E9"); kn(f"E9_{c}_{tag}_aicu_strong", r.announced_strong_ai_cu_Mt, "Mt", "E9"); kn(f"E9_{c}_{tag}_P2035_strong", r.announced_strong_P2035, "", "E9"); kn(f"E9_{c}_{tag}_P2035_weak", r.announced_weak_P2035, "", "E9")
sc = R["E9_ai_hardware_scrap"].set_index("year")
for y in (2030, 2035, 2045): kn(f"ai_hw_scrap_{y}", sc.loc[y, "ai_hardware_copper_leaving_use_kt"], "kt", "E9"); kn(f"sec_supply_{y}", sc.loc[y, "secondary_refined_supply_kt"], "kt", "E9")
S = R["E10_sobol"]
for o in ("gap", "price"):
    for _, r in S[S.output == o].iterrows(): kn(f"sobol_{o}_{r.param}_ST", r.ST, "", "E10")
kn("sobol_gap_share_above_5pct", S[S.output == "gap"].share_above_5pct.iloc[0], "", "E10")
mr = pd.read_csv("results/E10_morris_output_ranges.csv").set_index("output")
kn("morris_ai_ratio_min", mr.loc["AI capacity ratio 2035 (price world)", "min"], "", "E10"); kn("morris_runs", mr.runs.iloc[0], "", "E10"); kn("morris_aicu_min", mr.loc["AI copper 2025-45 (Mt)", "min"], "Mt", "E10"); kn("morris_aicu_max", mr.loc["AI copper 2025-45 (Mt)", "max"], "Mt", "E10")
E11 = R["E11_structural"]; b2 = E11[E11.variant == "B2"]
kn("struct_B2_r2035_min", b2.r2035.min(), "", "E11"); kn("struct_B2_gap_max", b2.gap_share.max(), "", "E11"); kn("struct_P2035_min", b2.P2035.min(), "", "E11"); kn("struct_P2035_max", b2.P2035.max(), "", "E11")
kn("struct_prorata_nocatch_gap", E11[E11.test == "pro rata allocation, lost starts not ordered again"].gap_share.iloc[0], "", "E11"); kn("struct_prorata_nocatch_r2045", E11[E11.test == "pro rata allocation, lost starts not ordered again"].r2045.iloc[0], "", "E11")
kn("struct_prorata_half_gap", E11[E11.test == "pro rata allocation, half of the lost starts ordered again"].gap_share.iloc[0], "", "E11")
E12 = R["E12_ai_demand"]; E12 = E12.assign(theta=E12.theta.fillna(1.0)) if "theta" in E12 else E12.assign(theta=1.0)
for w_, wt in (("announced_strong", "strong"), ("replenish_weak", "replenish"), ("announced_weak", "stress")):
    for e_ in (0.02, 0.1, 0.5):
        r_ = E12[(E12.world == w_) & (E12.case == "base") & np.isclose(E12.eps_target, e_) & (E12.theta == 1.0)].iloc[0]
        kn(f"aid_{wt}_e{e_:g}_gap", r_.gap_share, "", "E12"); kn(f"aid_{wt}_e{e_:g}_r2045", r_.r2045, "", "E12"); kn(f"aid_{wt}_e{e_:g}_r2035", r_.r2035, "", "E12")
kn("aid_theta_gap_max", E12[E12.theta < 1.0].gap_share.max(), "", "E12"); kn("aid_e002_gap_max", E12[np.isclose(E12.eps_target, 0.02)].gap_share.max(), "", "E12"); kn("aid_e002_r2045_min", E12[np.isclose(E12.eps_target, 0.02)].r2045.min(), "", "E12")
kn("aid_e05_r2045_min", E12[np.isclose(E12.eps_target, 0.5)].r2045.min(), "", "E12"); kn("aid_e01_r2045_min", E12[np.isclose(E12.eps_target, 0.1)].r2045.min(), "", "E12"); kn("aid_e01_gap_max", E12[np.isclose(E12.eps_target, 0.1)].gap_share.max(), "", "E12"); kn("struct_resid_gap_min", E11[(E11.variant == "B1") & E11.test.str.contains("catch-up|Erlang|Weibull|reference") & ~E11.test.str.contains("pro rata")].gap_share.min(), "", "E11")
kn("struct_resid_gap_max", E11[(E11.variant == "B1") & ~E11.test.str.contains("pro rata")].gap_share.max(), "", "E11")
V = pd.read_csv("data/model/cu_validation_metrics.csv")
for _, r in V.iterrows(): kn(f"val_{r.set}_{r.variable}_cal", r.mape_cal, "", "validation"); kn(f"val_{r.set}_{r.variable}_hold", r.mape_hold, "", "validation")
F = pd.read_csv("data/model/cu_forward_sets.csv")
for _, r in F.iterrows(): kn(f"par_{r.set}_{r.param}", r.value, "", "calibration")
dg = pd.read_csv("data/model/cu_open_loop_diagnostics.csv")
for i, r in dg.iterrows(): kn(f"diag_{i}_estimate", r.estimate, r.quantity, "diagnostics"); kn(f"diag_{i}_se", r.std_error if pd.notna(r.std_error) else np.nan, r.quantity, "diagnostics"); kn(f"diag_{i}_r2", r.r2 if pd.notna(r.r2) else np.nan, r.quantity, "diagnostics")
sr = pd.read_csv("data/model/cu_synthetic_recovery.csv", index_col=0)
for p_ in sr.index:
    for c in ("truth", "mean", "sd", "p10", "p90", "full_mean", "full_sd", "full_p10", "full_p90"): kn(f"rec_{p_}_{c}", sr.loc[p_, c], "", "synthetic recovery")
kn("rec_full_starts", sr.full_starts.iloc[0], "", "synthetic recovery"); kn("rec_full_replications", sr.full_replications.iloc[0], "", "synthetic recovery")
RO_ = pd.read_csv("data/model/cu_rolling_origin.csv")
for v_ in ("usage", "mine", "sec", "price", "stocks", "cap"):
    x_ = RO_[RO_.variable == v_]
    kn(f"roll_{v_}_beats_both", int(((x_.model_mape < x_.trend_mape) & (x_.model_mape < x_.const_mape)).sum()), "windows of 3", "rolling origin"); kn(f"roll_{v_}_beats_trend", int((x_.model_mape < x_.trend_mape).sum()), "windows of 3", "rolling origin")
    kn(f"roll_{v_}_beats_const", int((x_.model_mape < x_.const_mape).sum()), "windows of 3", "rolling origin")
kn("roll_mine_best_margin", (RO_[RO_.variable == "mine"].trend_mape - RO_[RO_.variable == "mine"].model_mape).max(), "", "rolling origin (largest advantage of the model over the trend, mine production)")
kn("roll_epsK_max", RO_.eps_K.max(), "", "rolling origin"); kn("roll_epsl_max", RO_.eps_l.max(), "", "rolling origin")
rc = pd.read_csv("data/model/cu_rate_closure.csv").set_index("param")["value"]
for k in rc.index: kn(f"rate_{k}", rc[k], "", "rate closure")
# ---- inputs quoted in the article ---------------------------------------------------------
for k_, r_ in D["MP"].iterrows():
    for w_ in ("value", "low", "high"):
        if pd.notna(r_[w_]): kn(f"mp_{k_}_{w_}", r_[w_], r_["unit"], "model_parameters")
for y in (1997, 2015, 2024, 2025):
    for c in D["H"].columns:
        if pd.notna(D["H"].loc[y, c]): kn(f"hist_{y}_{c}", D["H"].loc[y, c], "", "cu_history")
for per in D["PJ"].index:
    for c in D["PJ"].columns:
        if pd.notna(D["PJ"].loc[per, c]): kn(f"iea_{c}_{per}", D["PJ"].loc[per, c], "kt", "cu_projections_iea")
for y in (2024, 2025, 2030, 2035):
    for c in D["AI"].columns:
        if pd.notna(D["AI"].loc[y, c]): kn(f"ai_{c}_{y}", D["AI"].loc[y, c], "", "ai_annual")
SC = pd.read_csv("data/model/screening.csv", index_col=0)
for m_, r_ in SC.iterrows():
    kn(f"scr_{m_}_share2035", r_.share_2035, "", "screening"); kn(f"scr_{m_}_share2030", r_.share_2030, "", "screening")
    kn(f"scr_{m_}_low2035", r_.share_2035 * r_.lo_over_mid, "", "screening"); kn(f"scr_{m_}_high2035", r_.share_2035 * r_.hi_over_mid, "", "screening"); kn(f"scr_{m_}_supply_t", r_.supply_t, "t", "screening")
SA = pd.read_csv("data/model/screening_alt.csv")
for _, r_ in SA.iterrows(): kn(f"scralt_{r_.material}", r_.share, "", "screening_alt")
kn("scr_Ga_conflict", SA[SA.material == "Ga"].share.iloc[0] / SC.loc["Ga", "share_2035"], "", "screening")
kn("C2025_base", build(D, "B0")["ai"]["Cstar"][3], "GW IT", "inputs")
kn("usage_growth_1997_2025", (D["H"].loc[2025, "usage"] / D["H"].loc[1997, "usage"]) ** (1 / 28) - 1, "1/yr", "cu_history")
kn("iea_gap_cover_2035", 1.0 - par(D, "cu_gap_2035_iea"), "", "model_parameters")
kn("C2024_base", build(D, "B0")["ai"]["hist_H"][-int(par(D, "hw_life_yr") * 4):].sum(), "GW IT", "inputs")
kn("cohort_over_flat_cum", KN["E4_cohort_cum_Mt"]["value"] / KN["E4_flat_cum_Mt"]["value"], "", "E4"); kn("cohort_over_flat_2035", KN["E4_cohort_cu_kt_2035"]["value"] / KN["E4_flat_cu_kt_2035"]["value"], "", "E4")
kn("cohort_over_amoah_2035", KN["E4_cohort_cu_kt_2035"]["value"] / KN["amoah_cu_2035"]["value"], "", "E4")
E5_ = R["E5_thresholds_envelope"]
for _, r_ in E5_.iterrows(): kn(f"thr_{r_.bom}_p{r_.protect:g}_g{r_.growth_mult:g}", r_.gap_share, "", "E5")
kn("cu_total_per_mw", par(D, "cu_H") + par(D, "cu_B") + par(D, "cu_G"), "t/MW IT", "model_parameters")
kn("cu_cost_share_capex", (par(D, "cu_H") + par(D, "cu_B") + par(D, "cu_G")) * D["H"].loc[2025, "price_real2024"] / (par(D, "capex_ai_usd_per_kw") * 1000.0), "", "model_parameters, cu_history")
kn("cu_cost_per_mw_musd", (par(D, "cu_H") + par(D, "cu_B") + par(D, "cu_G")) * D["H"].loc[2025, "price_real2024"] / 1e6, "million USD per MW IT", "model_parameters, cu_history")
E6_ = R["E6_equipment"]; kn("tr_grid_goes_min", E6_.grid_goes_served.min(), "", "E6"); kn("tr_grid_goes_max", E6_.grid_goes_served.max(), "", "E6")
g8 = p[p.setting == "other demand +8%/yr, no expansion"]; kn("ga_noexp8_r2045_min", g8.r2045.min(), "", "E7"); kn("ga_noexp8_r2045_max", g8.r2045.max(), "", "E7"); kn("ga_default_r2028_min", p[p.setting == "default"].r2028.min(), "", "E7")
kn("ga_share_amoah", p[(p.setting == "default") & np.isclose(p.ga_kg_per_MW, 0.03)].ai_share_2030.iloc[0], "", "E7"); kn("ga_share_iea", p[(p.setting == "default") & np.isclose(p.ga_kg_per_MW, 5.1)].ai_share_2030.iloc[0], "", "E7")
kn("struct_rate_strong_P2035", E11[E11.test == "announced_strong: rate-of-change price rule"].P2035.iloc[0], "", "E11"); kn("struct_rate_strong_others", E11[E11.test == "announced_strong: rate-of-change price rule"].others_2035.iloc[0], "", "E11")
kn("struct_outage_strong_others", E11[E11.test.str.contains("announced_strong: one-year loss")].others_2035.iloc[0], "", "E11")
kn("n_params_registry", len(D["MP"]), "", "model_parameters"); kn("hist_cal_last", 2015, "", "calibration"); kn("morris_gap_max", mr.loc["envelope gap share", "max"], "", "E10")
kn("B1_prorata_gapmax", 1.0 - min(KN[f"B1_prorata_base_r{y}"]["value"] for y in (2030, 2035, 2045)), "", "E1")
for v_ in (0.9, 0.95, 0.98, 0.99): kn(f"thr_p{int(round(100 * v_))}", v_, "", "experiment design")
kn("struct_B2_shortfall_max", 1.0 - KN["struct_B2_r2035_min"]["value"], "", "E11")
pr_ = D["H"].price_real2024.loc[1997:2025]; kn("hist_price_ratio", pr_.max() / pr_.min(), "", "cu_history")
PRF = pd.read_csv("data/model/cu_profiles.csv"); kn("prof_epsK_075_price", PRF[(PRF.param == "eps_K") & np.isclose(PRF.value, 0.75)].hold_mape_price.iloc[0], "", "cu_profiles")
kn("rec_replications", sr.full_replications.iloc[0], "", "scripts/calibrate_copper.py (number of synthetic replications)")
kn("rate_full_cost_ratio", KN["rate_full_cal_cost"]["value"] / KN["rate_level_rule_cal_cost"]["value"], "", "rate closure"); kn("rate_cost_ratio", KN["rate_cal_cost"]["value"] / KN["rate_level_rule_cal_cost"]["value"], "", "rate closure")
# ---- simple benchmarks for the held-out decade (estimated on 1997-2015 only) ------------------
SV = pd.read_csv("data/model/cu_history_sim_vs_obs.csv"); SV = SV[SV.set == "calibrated"].set_index("year")
for v_ in ("usage", "mine", "sec", "price", "stocks", "cap"):
    o_ = SV[f"{v_}_obs"]; tr_ = o_.loc[1997:2015]; ho_ = o_.loc[2016:2025]; b_ = np.polyfit(tr_.index - 1997, np.log(tr_.values), 1)
    kn(f"val_trend_{v_}_hold", np.mean(np.abs(np.exp(np.polyval(b_, ho_.index - 1997)) / ho_.values - 1)), "", "log-linear trend fitted on 1997-2015")
    kn(f"val_const_{v_}_hold", np.mean(np.abs(o_.loc[2015] / ho_.values - 1)), "", "2015 level held constant")
# ---- initial conditions and horizon ----------------------------------------------------------
c0_ = build(D, "B1"); kn("wip_site_GW", c0_["ai"]["wip_B"].sum(), "GW IT", "inputs"); kn("wip_hw_GW", c0_["ai"]["wip_H"].sum(), "GW IT", "inputs")
kn("wip_site_cu_kt", c0_["ai"]["wip_B"].sum() * (par(D, "cu_B") + par(D, "cu_G")), "kt", "inputs"); kn("horizon_quarters", c0_["T"], "quarters", "inputs"); kn("horizon_years", c0_["T"] / 4, "years", "inputs")
kn("flat_over_cohort_cum", 1.0 / KN["cohort_over_flat_cum"]["value"], "", "E4"); kn("flat_over_cohort_cum_lo", KN["E4_flat_lo_cum_Mt"]["value"] / KN["E4_cohort_lo_cum_Mt"]["value"], "", "E4")
kn("retro50_over_flat_cum", KN["E4_retro50_cum_Mt"]["value"] / KN["E4_flat_cum_Mt"]["value"], "", "E4")
# ---- worked examples of the elasticity form (response to a doubling of the price) ---------------
from aimat.cohorts import delay_kernel
F_ = pd.read_csv("data/model/cu_forward_sets.csv").pivot(index="param", columns="set", values="value")
ker_ = np.zeros(400)
for sh_, tau_ in ((F_["calibrated"].share_brown, F_["calibrated"].tau_brown_q), (1 - F_["calibrated"].share_brown, F_["calibrated"].tau_green_q)):
    k_ = delay_kernel(tau_, "erlang", 3); ker_[: len(k_)] += sh_ * k_
W_ = np.cumsum(ker_)
kn("ex_lag_half_yr", np.argmax(W_ >= 0.5) / 4.0, "years", "delay kernel of mine capacity: half of the weight"); kn("ex_lag_90_yr", np.argmax(W_ >= 0.9) / 4.0, "years", "delay kernel: nine tenths of the weight")
for tag_, set_ in (("weak", "calibrated"), ("strong", "strong")):
    f_ = F_[set_]
    kn(f"ex_mine_double_{tag_}", 2.0 ** f_.eps_K - 1.0, "", "long-run rise of mine capacity after a doubling of price"); kn(f"ex_mine_double_5y_{tag_}", np.exp(f_.eps_K * np.log(2.0) * W_[19]) - 1.0, "", "the same after five years")
    kn(f"ex_dem_double_long_{tag_}", 1.0 - 2.0 ** (-f_.eps_l), "", "long-run fall of competing requests after a doubling of price")
kn("ex_dem_double_short", 1.0 - 2.0 ** (-F_["calibrated"].eps_s), "", "immediate fall of competing requests after a doubling of price")
kn("ex_price_half_cover", 2.0 ** F_["calibrated"].price_b, "", "factor on the price when stocks relative to use are halved"); kn("ex_cover_ref_weeks", 13.0 * F_["calibrated"].price_A ** (1.0 / F_["calibrated"].price_b), "weeks", "stocks in weeks of use at the 2025 price")
kn("ex_tau_d_yr", F_["calibrated"].tau_d_q / 4.0, "years", "smoothing time of the price in long-run demand"); kn("ex_tau_brown_yr", F_["calibrated"].tau_brown_q / 4.0, "years", ""); kn("ex_tau_green_yr", F_["calibrated"].tau_green_q / 4.0, "years", "")
# ---- E13: geologically constrained supply ------------------------------------------------------
E13 = R["E13_geology"]; B13 = E13[E13.kind == "bound"]; M13 = E13[(E13.kind == "market")]
kn("geo_grade_rate_hist", 1.0 - (1.0 - 0.40) ** (1.0 / 33.0), "1/yr", "average annual decline implied by a 40% fall of mine grade over 1991-2024 (BHP 2024)")
for d_ in (0.0, 0.01, 0.015, 0.02, 0.03):
    t_ = f"{1000 * d_:.0f}"; kn(f"geo_yield2045_{t_}", (1.0 - d_) ** 20.5, "", "metal output relative to the project list in mid-2045")
    for c_ in ("base", "liftoff"):
        for p_ in (0.9, 0.95, 0.99, 1.0): kn(f"geo_gap_{c_}_{t_}_p{p_}", B13[(B13.case == c_) & np.isclose(B13.decline, d_) & (B13.protect == p_)].gap_share.iloc[0], "", "E13")
        for q_ in ("weak", "none"):
            for e_, et_ in ((0.0, ""), (0.02, "_e002"), (0.1, "_e01")):
                r_ = M13[(M13.case == c_) & np.isclose(M13.decline, d_) & (M13.response == q_) & np.isclose(M13.eps_target, e_)].iloc[0]
                for col_ in ("r2035", "r2045", "gap_share", "others_2035", "others_2045", "P2035", "mine_2035", "mine_2045", "first_ceiling_year"): kn(f"geo_{c_}_{t_}_{q_}{et_}_{col_}", r_[col_], "", "E13")
# ---- E14: trade disruption and waiting for power -----------------------------------------------
E14 = R["E14_trade_power"]
for c_ in ("base", "liftoff"):
    for l_ in (0.0, 0.1, 0.2, 0.3):
        for p_ in (0.9, 0.95, 0.99, 1.0): kn(f"trade_{c_}_{100 * l_:.0f}_p{p_}", E14[(E14.kind == "trade_bound") & (E14.case == c_) & np.isclose(E14.loss, l_) & (E14.protect == p_)].gap_share.iloc[0], "", "E14")
        for w_ in ("announced_strong", "announced_weak"):
            r_ = E14[(E14.kind == "trade_market") & (E14.case == c_) & np.isclose(E14.loss, l_) & (E14.world == w_)].iloc[0]
            for col_ in ("min_ratio", "price_peak", "others_window"): kn(f"trade_{c_}_{100 * l_:.0f}_{w_}_{col_}", r_[col_], "", "E14")
    for w_ in (1, 2, 3, 4):
        for h_ in (0.25, 0.5, 1.0):
            r_ = E14[(E14.kind == "power") & (E14.case == c_) & np.isclose(E14.wait_yr, w_) & np.isclose(E14.share, h_)].iloc[0]
            for col_ in ("r2030", "gap_share", "idle_max_GW"): kn(f"power_{c_}_{w_}yr_{100 * h_:.0f}_{col_}", r_[col_], "", "E14")
kn("trade_min_ratio", E14[E14.kind == "trade_market"].min_ratio.min(), "", "E14")
pd.DataFrame(KN).T.to_csv("results/key_numbers.csv")
print(len(KN), "key numbers written to results/key_numbers.csv")
