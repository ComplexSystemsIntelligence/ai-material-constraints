"""Assembles the reproduction notebook from the project files (code and input tables as readable cells)."""
import pathlib, nbformat as nbf
R = pathlib.Path(".")
nb = nbf.v4.new_notebook(); C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))
wf = lambda path: code(f"%%writefile {path}\n" + (R / path).read_text().rstrip("\n"))

md("""
# Material constraints on AI infrastructure growth: reproduction notebook

This notebook contains the complete implementation and reproduces every table and figure of the article
*Material constraints on AI infrastructure growth: a dynamic assessment of feasible data-centre capacity*
(J. Abonyi and A. Gelencsér).

The model is global and quarterly (2025Q1–2045Q4). Its endpoint is the AI IT capacity (GW) that the supply of
copper, grain-oriented electrical steel, power transformers and gallium can support. The notebook proceeds in the order of the article:

1. input tables (public sources; each row carries its source and status),
2. the model code (cohorts, supply, simulation core, feasibility bound, scenario builder),
3. calibration and validation of the copper cycle on 1997–2025 data,
4. unit tests of the balances,
5. simulation experiments E1–E12,
6. the figures and the numbers quoted in the article.

Running all cells takes about ten minutes on a standard Colab instance; the calibration with its rolling-origin and
synthetic-recovery tests accounts for most of it. Nothing is downloaded except the `SALib` package (and `pytest` if it is missing).
""")
code("%pip install -q SALib pytest\nimport os\nfor d in ('aimat', 'scripts', 'tests', 'data/model', 'results', 'figures'): os.makedirs(d, exist_ok=True)\nimport numpy as np, pandas as pd\npd.set_option('display.width', 200); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 70)")

md("""
## 1. Input tables

All inputs are small tables, written out below as text so that every value can be read and changed.
`model_parameters.csv` is the parameter registry of the model: central value, low and high bound, unit, source,
and a status flag (`sourced`, `derived`, `assumed`, `provisional`). The other tables are time series:
the ICSG/USGS/World Bank copper history, the IEA copper projections, the IEA-based AI demand cases, and the
bill-of-materials screening.
""")
for f in ("model_parameters.csv", "cu_history.csv", "cu_projections_iea.csv", "ai_annual.csv", "screening.csv", "screening_alt.csv", "amoah_reference.csv"):
    wf(f"data/model/{f}")
code("MP = pd.read_csv('data/model/model_parameters.csv', index_col=0)\nprint(MP.shape[0], 'parameters;', MP.status.value_counts().to_dict())\nMP[['value', 'low', 'high', 'unit', 'status']]")
md("""
### Screening of eighteen materials

The first step compares the material demand of new AI data-centre capacity with world supply in 2025.
The demand uses the bill of materials of Amoah et al. (2026); the share is recomputed here from the two columns.
Materials above one per cent of world supply go into the dynamic model (copper, electrical steel);
gallium is kept as a stress case because two sources differ by two orders of magnitude.
""")
code("S = pd.read_csv('data/model/screening.csv', index_col=0)\nS['share_2035_recomputed_pct'] = 100 * S.ai_2035_t / S.supply_t\nS['low_pct'] = S.share_2035_recomputed_pct * S.lo_over_mid; S['high_pct'] = S.share_2035_recomputed_pct * S.hi_over_mid\nS.sort_values('share_2035_recomputed_pct', ascending=False)[['supply_t', 'ai_2035_t', 'share_2035_recomputed_pct', 'low_pct', 'high_pct', 'decision']].round(3)")

md("""
## 2. Model code

### 2.1 Cohorts and delays (`aimat/cohorts.py`)
Assets are tracked by vintage. A cohort stores the quantity installed in each quarter and removes it according to a
survival function (fixed life or Weibull). Construction and delivery delays are discrete kernels (fixed or Erlang).
""")
wf("aimat/__init__.py"); wf("aimat/cohorts.py")
md("""
### 2.2 Material supply (`aimat/supply.py`)
Three supply representations of increasing detail:
`PotentialSupply` is a fixed path (variant B1); `CapacitySupply` is a capacity stock with a lead time (electrical steel, gallium refining);
`CopperCycle` is the price-responsive refined-copper cycle (variants B2 and B3). In the copper cycle, mine output follows an exogenous pipeline
multiplied by a lagged price response, secondary supply depends on the scrap flow and on price, competing demand has a short-run and a long-run price elasticity,
and the price is read from the stock-to-use ratio.
""")
wf("aimat/supply.py")
md("""
### 2.3 Simulation core (`aimat/core.py`)
One quarter of the simulation runs in a fixed order: desired capacity and orders, material requirement by asset layer
(hardware, site, attributed grid connection), allocation of the available material between AI and the competing uses,
construction starts limited by the allocated material and by transformer deliveries, commissioning, retirement, and the update of supply and price.
Every material obeys a stock–flow balance that the unit tests check.
""")
wf("aimat/core.py")
md("""
### 2.4 Feasibility bound (`aimat/envelope.py`)
The bound is a linear programme with perfect foresight. It maximises the cumulative served AI capacity (GW-years) subject to the same
balances, the supply potential, and a protected share of competing uses in every quarter. It bounds the cumulative capacity that any
allocation rule can reach; it does not bound every quarter, because a rule that builds earlier can be ahead of the optimal path for a while.
A second programme (`target_C`) finds the smallest finite addition of supply that closes the gap; the dual values of the first
programme are valid only for small changes.
""")
wf("aimat/envelope.py")
md("""
### 2.5 Scenario builder (`aimat/inputs.py`) and historical run (`aimat/copper_hist.py`)
`build()` turns the registry into a model configuration for a variant (B0–B3), a demand case and a supply world.
`copper_hist.py` runs the copper cycle over 1997–2025 for calibration and validation.
""")
wf("aimat/inputs.py"); wf("aimat/copper_hist.py")

md("""
## 3. Calibration and validation of the copper cycle

The copper cycle is fitted in closed loop on 1997–2015 and tested on 2016–2025, which were not used in the fit.
The hold-out run is conditional on the observed industrial activity of those years, so it tests the structure of the cycle and is not an
unconditional forecast; a linear trend and the 2015 level serve as benchmarks. The script also estimates the price rule in open loop,
re-estimates the rate-of-change rule in full, repeats the fit for three origins (2010, 2015, 2020), profiles each parameter, and tests on
synthetic data whether the full calibration recovers known parameters. The long-run supply elasticity turns out not to be identifiable from the
history; the forward experiments therefore use supply worlds instead of a single central calibration. This cell runs for about six minutes.
""")
wf("scripts/calibrate_copper.py")
code("%run scripts/calibrate_copper.py")
code("""
print('Mean absolute percentage error, calibration (1997-2015) and held-out (2016-2025) window')
display(pd.read_csv('data/model/cu_validation_metrics.csv').round(3))
print('Parameter sets used forward'); display(pd.read_csv('data/model/cu_forward_sets.csv').pivot(index='param', columns='set', values='value').round(3))
print('Open-loop diagnostics'); display(pd.read_csv('data/model/cu_open_loop_diagnostics.csv').round(3))
print('Synthetic recovery (restricted and full re-estimation)'); display(pd.read_csv('data/model/cu_synthetic_recovery.csv', index_col=0).round(3))
print('Rolling origin: MAPE (%) of model, trend and constant level over the five years after each origin'); display(pd.read_csv('data/model/cu_rolling_origin.csv').round(2))
print('Stock-to-use price rule against the rate-of-change rule'); display(pd.read_csv('data/model/cu_rate_closure.csv').round(3))
""")

md("## 4. Unit tests\nSeveral tests build the complete model, which reads the parameter sets written by the calibration above; the tests therefore run after it. The tests check mass balance, cohort accounting, the allocation rules, the order rule, the transformer order book and production pipeline, the scrap of retired AI assets, and the agreement between simulation and feasibility bound.")
wf("conftest.py"); wf("tests/test_core.py")
code("!python -m pytest -q tests -p no:cacheprovider")

md("""
## 5. A first run

Before the full set of experiments, one configuration is built and simulated step by step: the Base Case without supply
feedback (B0), and the same case with the price-responsive copper cycle (B2) in the supply world in which only announced projects add mine capacity.
""")
code("""
from aimat.inputs import load, build, WORLDS
from aimat.core import simulate, metrics
D = load()
b0 = simulate(build(D, 'B0', case='base'))
cfg2 = build(D, 'B2', case='base', world='announced_strong'); b2 = simulate(cfg2)
q = lambda y: (y - 2025 + 1) * 4 - 1
print(pd.DataFrame({'desired GW': [b0['Cstar'][q(y)] for y in (2025, 2030, 2035, 2045)], 'B0 GW': [b0['C'][q(y)] for y in (2025, 2030, 2035, 2045)],
                    'B2 GW': [b2['C'][q(y)] for y in (2025, 2030, 2035, 2045)], 'B2 price (2025 = 1)': [cfg2['materials']['Cu']['supply'].rec['P'][q(y)] for y in (2025, 2030, 2035, 2045)]}, index=[2025, 2030, 2035, 2045]).round(2))
print('supply worlds:', list(WORLDS))
""")

md("""
## 6. Experiments E1–E12

| | experiment | question |
|---|---|---|
| E1 | model variants B0–B3 | does supply feedback change the AI capacity path? |
| E2 | feasibility bound | how much AI capacity fits when competing uses are protected? |
| E3 | marginal effect of AI | what does AI demand do to price and to other users? |
| E4 | cohort against flat intensity | how much copper does replacement need? |
| E5 | thresholds | at what growth, intensity and protection does copper bind? |
| E6 | transformers and electrical steel | under which ordering behaviour and pool scale do equipment lead times gate capacity? |
| E7 | gallium stress | what happens under a hypothetical global loss of supply and under fixed refining capacity? |
| E8 | relaxation | how much additional copper closes the gap, and what is a marginal tonne worth? |
| E9 | mitigation | by how much does each lever reduce the gap? |
| E10 | global sensitivity | which parameters drive the results (Morris, Sobol)? |
| E11 | structural tests | do the conclusions survive other delay, lifetime, order and price rules? |
| E12 | price-dependent AI demand | how much capacity would developers give up if their target responded to the copper price? |
| E13 | geological decline | what happens if mine output declines faster than the project list and does not respond to the price? |
| E14 | trade and power | what happens if mine output is cut off for five years, or if completed sites wait for electricity? |
""")
wf("scripts/run_experiments.py")
code("%run scripts/run_experiments.py")
md("### E1: model variants")
code("""
E1 = pd.read_csv('results/E1_variants.csv')
E1[E1.case.isin(['base', 'liftoff'])][['variant', 'case', 'setting', 'C2030', 'C2035', 'C2045', 'r2030', 'r2035', 'r2045', 'gap_share', 'ai_cu_Mt', 'others_2035', 'others_2045', 'P2035', 'P2045']].round(3)
""")
md("### E2: feasibility bound (central copper intensity)")
code("""
E2 = pd.read_csv('results/E2_envelope_frontier.csv')
(100 * E2[E2.bom == 'central'].pivot(index='case', columns='protect', values='gap_share')).round(1).rename_axis(index='unserved AI capacity, % of desired GW-years', columns='protected share')
""")
md("### E3: marginal effect of AI demand in the price-responsive model")
code("pd.read_csv('results/E3_ai_marginal_effect.csv').round(3)")
md("### E4: cohort model against flat intensity")
code("pd.read_csv('results/E4_cohort_vs_flat.csv').round(1)")
md("### E5: activation thresholds")
code("""
E5 = pd.read_csv('results/E5_thresholds_envelope.csv')
for b in ('low', 'central', 'high'):
    print(b, 'copper intensity: unserved AI capacity, %'); display((100 * E5[E5.bom == b].pivot(index='protect', columns='growth_mult', values='gap_share')).round(0).astype(int).sort_index(ascending=False))
""")
md("### E6: transformers and electrical steel")
code("pd.read_csv('results/E6_equipment.csv').round(3)")
md("### E7: gallium stress")
code("E7 = pd.read_csv('results/E7_gallium_stress.csv'); E7[E7.rule == 'prorata'].round(3)")
md("### E8: finite intervention, dual values, and bound against simulation")
code("pd.read_csv('results/E8_relaxation.csv').round(2)")
md("### E9: mitigation levers")
code("display(pd.read_csv('results/E9_mitigation.csv').round(3)); pd.read_csv('results/E9_ai_hardware_scrap.csv').round(0)")
md("### E10: global sensitivity")
code("""
display(pd.read_csv('results/E10_morris_output_ranges.csv').round(3))
M = pd.read_csv('results/E10_morris.csv'); display(M.pivot(index='param', columns='output', values='mu_star').round(3))
pd.read_csv('results/E10_sobol.csv').round(3)
""")
md("### E11: structural tests")
code("pd.read_csv('results/E11_structural.csv').round(3)")
md("### E12: price-dependent demand for AI capacity")
code("pd.read_csv('results/E12_ai_demand.csv').round(3)")
md("### E13: mine output that declines faster than the project list")
code("""
E13 = pd.read_csv('results/E13_geology.csv')
display((100 * E13[E13.kind == 'bound'].pivot_table(index=['case', 'decline'], columns='protect', values='gap_share')).round(1))
E13[(E13.kind == 'market') & (E13.eps_target == 0)][['case', 'decline', 'response', 'r2035', 'r2045', 'others_2035', 'others_2045', 'mine_2035', 'mine_2045', 'P2035', 'first_ceiling_year']].round(3)
""")

md("### E14: trade disruption and waiting for power")
code("""
E14 = pd.read_csv('results/E14_trade_power.csv')
for k in ('trade_market', 'trade_bound', 'power'): display(E14[E14.kind == k].dropna(axis=1, how='all').drop(columns='kind').round(3))
""")

md("## 7. Numbers quoted in the article\nEvery number in the text of the article is read from `results/key_numbers.csv`, which the next script derives from the result tables.")
wf("scripts/key_numbers.py")
code("%run scripts/key_numbers.py\nKN = pd.read_csv('results/key_numbers.csv', index_col=0)\nKN.loc[['C2030_base', 'C2035_base', 'C2035_liftoff', 'aicu_base', 'E4_flat_cum_Mt', 'pot_over_comp_2035', 'env_base_central_p1.0_gap', 'env_base_central_p0.95_gap', 'B2_announced_strong_base_P2035', 'B2_announced_weak_base_P2035', 'B2_replenish_weak_base_P2035', 'disp_median', 'dual_GWyr_per_Mt']]")


md("## 8. Figures\nFigure 3 of the article (structure of the model) and Figure B.1 (transformer chain) are drawn in the manuscript source and are not produced here.")
wf("scripts/make_figures.py")
code("%run scripts/make_figures.py")
for f, t in (("fig1_demand_cases", "Figure 1. Demand cases and the composition of hardware shipments."), ("fig2_screening", "Figure 2. Screening of material demand against world supply."),
             ("fig4_copper_response", "Figure 4. The three relations of the copper market: price against stocks, and the response of demand and of mine capacity to a doubling of the price."),
             ("fig5_bound", "Figure 5. Served AI capacity by allocation rule and the feasibility bound."), ("fig6_thresholds", "Figure 6. Activation thresholds of the copper constraint."),
             ("fig_geology", "Figure 7. Mine output that declines faster than the project list."), ("fig7_requirement_levers", "Figure 8. Cohort accounting, price paths and levers."), ("figC1_history", "Figure C.1. Copper cycle against history; the shaded years were not used in the fit."),
             ("figD1_sensitivity", "Figure D.1. Global sensitivity analysis."), ("figD2_stress", "Figure D.2. Gallium and transformer stress tests.")):
    md(f"**{t}**"); code(f"from IPython.display import Image\nImage('figures/{f}.png', width=900)")
md("""
## 9. Changing an assumption

Each experiment is a call of `build()` followed by `simulate()` or `envelope()`. The cell below changes two assumptions,
a higher copper intensity of the grid connection and a doubling of AI growth, and reports the gap of the feasibility bound. Other options of `build()` are listed in its docstring.
""")
code("""
from aimat.envelope import envelope
for kw in (dict(), dict(growth_mult=2.0), dict(growth_mult=2.0, cu_over=(5.0, 25.0, 73.0))):
    cfg = build(D, 'B1', case='base', **kw); e = envelope(cfg, cfg['potential'], protect=0.95, equip=False)
    print(kw or 'reference', '-> unserved AI capacity: %.1f%% of desired GW-years' % (100 * e['gap_GWyr'] / (e['Cstar'].sum() * 0.25)))
""")
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, "AI_material_constraints_reproduction.ipynb"); print(len(C), "cells")
