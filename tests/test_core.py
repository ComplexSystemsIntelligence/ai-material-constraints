"""Balance and limit-case tests. All numbers below are SYNTHETIC TEST FIXTURES,
chosen for easy arithmetic. They are not data and never enter any reported result."""
import numpy as np, copy
from aimat.core import simulate, allocate, metrics, SECT
from aimat.supply import PotentialSupply, CapacitySupply, CopperCycle

T = 84


def fixture(supply_per_q=1e9, I0=0.0, equip=False, fold_trafo=False, growth=0.05):
    Cstar = 10.0 * (1 + growth) ** np.arange(T + 40)
    LB, LH = 8, 2
    hist = np.zeros(40); hist[-1] = 10.0           # 10 GW in place at the start
    ai = dict(Cstar=Cstar, LB_q=LB, LH_q=LH, life_B_q=np.inf, life_H_q=np.inf,
              hist_B=hist.copy(), hist_H=hist.copy(), theta=1.0)
    # work in progress consistent with the desired path, so that the ample-supply run can track it
    ai["wip_B"] = np.diff(Cstar[: LB + 1], prepend=10.0)[:LB]; ai["wip_B"][0] = Cstar[0] - 10.0
    ai["wip_H"] = ai["wip_B"][:LH].copy()
    aB = np.full(T, 20.0); aH = np.full(T, 5.0)
    b, cu_tr, goes_tr = 1500.0, 0.001, 0.002          # MVA/GW, kt/MVA
    mats = {"Cu": dict(I0=I0, supply=PotentialSupply(np.full(T, supply_per_q)), aB=aB + (b * cu_tr if fold_trafo else 0), aH=aH,
                       D0=np.tile(np.array([[10.0], [100.0], [50.0], [300.0]]), (1, T)))}
    cfg = dict(T=T, ai=ai, materials=mats, rule="prorata")
    if equip:
        mats["GOES"] = dict(I0=I0, supply=PotentialSupply(np.full(T, supply_per_q)), aB=np.zeros(T), aH=np.zeros(T), D0=np.zeros((4, T)))
        cfg["equip"] = dict(F0=1e9, b_mva_per_gw=b, mat_per_mva={"Cu": cu_tr, "GOES": goes_tr}, build_q=8,
                            Ogrid=np.zeros(T), stock_dc0=1e9, grid_request_from_orders=["GOES"])
    return cfg


def test_ample_supply_tracks_desired_path():
    R = simulate(fixture())
    assert np.allclose(R["C"], R["Cstar"], rtol=1e-9), np.abs(R["C"] / R["Cstar"] - 1).max()


def test_mass_balance_and_nonnegative_inventory():
    for rule in ("prorata", "ai_priority", "ai_residual"):
        cfg = fixture(supply_per_q=430.0, I0=500.0); cfg["rule"] = rule
        R = simulate(cfg)
        resid = 500.0 + R["S"][0].sum() - R["dlv"][0].sum() - R["I"][0, -1]
        assert abs(resid) < 1e-6, resid
        assert R["I"].min() >= 0
        assert (R["dlv"] <= R["req"] + 1e-9).all()


def test_no_input_no_growth():
    cfg = fixture(supply_per_q=0.0, I0=0.0)
    cfg["ai"]["wip_B"][:] = 0; cfg["ai"]["wip_H"][:] = 0
    R = simulate(cfg)
    assert np.allclose(R["C"], 10.0) and R["NB"].sum() == 0 and R["NH"].sum() == 0


def test_stock_exhaustion_halts_deployment():
    cfg = fixture(supply_per_q=0.0, I0=2000.0); cfg["rule"] = "ai_priority"
    R = simulate(cfg)
    used = R["dlv"][0, 0].sum()
    assert used <= 2000.0 + 1e-9
    last = np.nonzero(R["NB"] + R["NH"] > 1e-12)[0].max()
    assert last < T - 1 and R["I"][0, -1] < 1e-9
    assert R["C"][-1] < R["Cstar"][-1]


def test_capacity_needs_delivered_material():
    cfg = fixture(supply_per_q=430.0, I0=0.0)
    R = simulate(cfg)
    built = R["NB"].sum() * 20.0 + R["NH"].sum() * 5.0
    assert abs(built - R["dlv"][0, 0].sum()) < 1e-6


def test_rule_ordering_for_ai():
    out = {}
    for rule in ("ai_priority", "prorata", "ai_residual"):
        cfg = fixture(supply_per_q=440.0); cfg["rule"] = rule
        out[rule] = metrics(simulate(cfg))["served_GWyr"]
    assert out["ai_priority"] >= out["prorata"] - 1e-9 >= out["ai_residual"] - 2e-9, out


def test_transformer_copper_counted_once():
    Ra = simulate(fixture(equip=True))
    Rb = simulate(fixture(fold_trafo=True))
    # same copper to AI over the run apart from transformers still in production at the end
    ca, cb = Ra["dlv"][0, 0, :60].sum(), Rb["dlv"][0, 0, :60].sum()
    assert abs(ca / cb - 1) < 0.02, (ca, cb)
    assert np.allclose(Ra["C"], Rb["C"], rtol=1e-6)


def test_transformer_capacity_gates_commissioning():
    cfg = fixture(equip=True)
    cfg["equip"].update(F0=50.0, stock_dc0=0.0)       # far below b * starts
    R = simulate(cfg)
    assert R["gate_tr"].sum() > 0 and R["C"][-1] < R["Cstar"][-1]
    assert R["I"].min() >= 0


def test_allocate_conserves():
    req = np.array([5.0, 1.0, 10.0, 4.0, 30.0])
    for rule in ("prorata", "ai_priority", "ai_residual"):
        x = allocate(20.0, req, rule, 0.8)
        assert abs(x.sum() - 20.0) < 1e-9 and (x <= req + 1e-12).all() and (x >= 0).all()
    assert allocate(20.0, req, "ai_priority")[0] == 5.0
    assert allocate(20.0, req, "ai_residual", 1.0)[0] == 0.0


def test_zero_collection_gives_zero_old_scrap():
    p = dict(M_exo=np.full(T, 100.0), u_ref=1.0, rho_sec=0.0, eps_K=0.5, eps_u=0.0, tau_d_q=20, tau_brown_q=12, tau_green_q=40, share_brown=0.5,
             price_A=0.1, price_b=1.5, tau_P_q=2.0, P0=1.0)
    cu = CopperCycle(T, p)
    cfg = fixture(); cfg["materials"]["Cu"]["supply"] = cu
    hist = {g: np.full(80, 10.0) for g in ("AI_H", "AI_B", "CDC", "GRID", "EV", "ROE")}
    cfg["materials"]["Cu"]["scrap"] = dict(hist=hist, life_q={g: 40.0 for g in hist})
    cfg["materials"]["Cu"]["I0"] = 400.0
    R = simulate(cfg)
    assert cu.rec["secondary"].sum() == 0.0
    assert R["I"].min() >= 0


def test_price_response_of_copper_cycle():
    """Higher prices raise mine output after the delay and never before it."""
    base = dict(M_exo=np.full(T, 100.0), u_ref=1.0, rho_sec=0.0, eps_K=0.5, eps_u=0.0, tau_d_q=20, tau_brown_q=12, tau_green_q=40,
                share_brown=0.5, price_A=0.1, price_b=1.5, tau_P_q=2.0, P0=1.0, closure="none", u_max=2.0)
    cu = CopperCycle(T, base)
    out = []
    for t in range(T):
        cu.P = 2.0 if t >= 4 else 1.0
        out.append(cu.inflow(t, 100.0, 50.0)); cu.update(t, requested=100.0, inventory=50.0)
    out = np.array(out)
    assert np.allclose(out[:5], 100.0) and out[-1] > 120.0 and np.all(np.diff(out) >= -1e-9)
    assert out[-1] < 100.0 * 2.0 ** 0.5 + 1e-6


def _data_case():
    from aimat.inputs import load, build, par
    D = load()
    return D, build, par


def test_flat_account_is_full_bill_of_materials_per_shipped_unit():
    """The comparison account charges hardware, site and grid copper to every shipped unit and nothing else."""
    D, build, par = _data_case()
    total = sum(par(D, k) for k in ("cu_H", "cu_B", "cu_G"))
    for case in ("base", "liftoff", "headwinds"):
        R = simulate(build(D, "B0", case=case, flat_bom=True))
        assert np.allclose(R["req"][0, 0], total * R["NH"], rtol=1e-12, atol=1e-9)


def test_least_additional_copper_closes_the_gap_and_exceeds_the_dual_extrapolation():
    """A finite supply requirement comes from a separate programme; the dual value is a local derivative
    and understates it. The least injection equals the copper of the capacity that is not built."""
    from aimat.envelope import envelope
    D, build, par = _data_case()
    c = build(D, "B1"); pot = c["potential"]["Cu"]; Do = c["materials"]["Cu"]["D0"].sum(0); surplus = np.where(pot >= Do)[0]
    ref = envelope(c, c["potential"], protect=1.0, equip=False); amp = envelope(c, {"Cu": np.full(T, 1e12)}, protect=0.0, equip=False)
    m = envelope(c, c["potential"], protect=1.0, equip=False, target_C=amp["C"], extra_quarters=surplus)
    assert (m["C"] >= amp["C"] - 1e-6).all()
    dual_extrapolation = ref["gap_GWyr"] / ref["dual_supply"][0][surplus].mean()
    assert m["extra"].sum() > 1.3 * dual_extrapolation
    cu = lambda e: (e["NB"] * (c["materials"]["Cu"]["aB"] + c["materials"]["Cu"]["aG"])).sum() + (e["NH"] * c["materials"]["Cu"]["aH"]).sum()
    assert abs(m["extra"].sum() / (cu(amp) - cu(ref)) - 1) < 1e-3
    capped = envelope(c, c["potential"], protect=1.0, equip=False, extra_quarters=surplus, extra_cap=dual_extrapolation)
    assert capped["gap_GWyr"] > 50.0                                  # the extrapolated quantity leaves a large gap


def test_bound_holds_for_cumulative_capacity_not_quarter_by_quarter():
    from aimat.envelope import envelope
    D, build, par = _data_case()
    for pr in (0.95, 0.99, 1.0):
        R = simulate(build(D, "B1", rule="ai_residual", protect=pr)); c = build(D, "B1")
        e = envelope(c, c["potential"], protect=pr, equip=False)
        assert np.minimum(R["C"], R["Cstar"]).sum() * 0.25 <= e["served_GWyr"] + 1e-6
    assert (R["C"] > e["C"] + 1e-6).any()                              # single quarters may lie above the optimal path


def test_tie_breaking_terms_do_not_change_the_bound():
    from aimat.envelope import envelope
    D, build, par = _data_case()
    c = build(D, "B1")
    a = envelope(c, c["potential"], protect=1.0, equip=False); b = envelope(c, c["potential"], protect=1.0, equip=False, eps_start=0.0, eps_other=0.0)
    assert abs(a["served_GWyr"] - b["served_GWyr"]) < 1e-6


def test_ai_copper_leaves_use_with_the_asset_vintage():
    """Copper in AI hardware is not available as scrap before the hardware that holds it retires,
    also when the hardware is kept in service longer."""
    D, build, par = _data_case()
    for kw in ({}, dict(life_actual=6.0)):
        c = build(D, "B2", world="announced_strong", **kw); R = simulate(c)
        out = R["eol"]["Cu"]["ai_hw"]; first = int(np.flatnonzero(out > 1e-9)[0])
        assert first == int(c["ai"]["LH_q"] + c["ai"]["life_H_q"])


def test_production_time_delays_transformer_delivery():
    """A unit ordered in quarter t starts production in t + 1 and is completed after the production time."""
    for prod in (0.0, 2.0, 5.0):
        cfg = fixture(equip=True); cfg["equip"].update(prod_q=prod, stock_dc0=0.0, F0=1e9)
        R = simulate(cfg)
        first_order = int(np.flatnonzero(R["NB"] > 1e-12)[0]); first_done = int(np.flatnonzero(R["done_dc"] > 1e-12)[0])
        assert first_done - first_order == 1 + int(prod), (prod, first_order, first_done)


def test_steel_content_does_not_change_the_scale_of_the_transformer_pool():
    D, build, par = _data_case()
    ref = build(D, "B3", world="announced_strong")["equip"]
    for kw in (dict(goes_per_mva=710.4), dict(goes_per_mva_dc=4000.0)):
        eq = build(D, "B3", world="announced_strong", eq_over=kw)["equip"]
        assert eq["F0"] == ref["F0"] and np.allclose(eq["Ogrid"], ref["Ogrid"]) and eq["goes_other0"] == ref["goes_other0"]


def test_initial_equipment_state_does_not_depend_on_ordering_ahead():
    D, build, par = _data_case()
    for lead0 in (8, 15):
        a = build(D, "B3", world="announced_strong", eq_over=dict(lead0=lead0, anticipate=True))["equip"]
        b = build(D, "B3", world="announced_strong", eq_over=dict(lead0=lead0, anticipate=False))["equip"]
        for k in ("stock_dc0", "backlog_dc0", "backlog_grid0", "F0"):
            assert a[k] == b[k]
        assert np.allclose(a["wip_tr_dc"], b["wip_tr_dc"])


def test_reordering_share_has_no_effect_without_shortage():
    """Giving up lost starts only matters when starts are lost; with ample supply the path is the desired one for any theta."""
    for theta in (1.0, 0.5, 0.0):
        cfg = fixture(); cfg["ai"]["theta"] = theta
        R = simulate(cfg)
        assert np.allclose(R["C"][8:], R["Cstar"][8:T], rtol=1e-9)


def test_price_dependent_target_is_neutral_at_zero_elasticity_and_never_raises_capacity():
    D, build, par = _data_case()
    ref = simulate(build(D, "B2", world="announced_weak"))
    low = simulate(build(D, "B2", world="announced_weak", eps_target=0.5)); cheap = simulate(build(D, "B2", world="replenish_weak", eps_target=0.5))
    assert low["C"][-1] < 0.6 * ref["C"][-1]
    assert (cheap["C"] <= cheap["Cstar"] + 1e-6).all()
