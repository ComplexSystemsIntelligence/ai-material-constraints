"""Write the results page and the headline table from the stored result tables (run before sphinx-build)."""
import os
import shutil

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
GEN = os.path.join(HERE, "_generated"); os.makedirs(GEN, exist_ok=True)
for f in ("fig1_demand_cases", "fig2_screening", "fig4_copper_response", "fig5_bound", "fig6_thresholds", "fig_geology", "fig7_requirement_levers", "figD2_stress"):
    shutil.copy(os.path.join(ROOT, "figures", f + ".png"), os.path.join(HERE, "_static", f + ".png"))
K = pd.read_csv(os.path.join(ROOT, "results", "key_numbers.csv"), index_col=0)["value"]
pc = lambda k, d=0: f"{100 * K[k]:.{d}f}%"
n = lambda k, d=1: f"{K[k]:,.{d}f}"
E14 = pd.read_csv(os.path.join(ROOT, "results", "E14_trade_power.csv"))


def table(head, rows, widths=None):
    out = [".. list-table::", "   :header-rows: 1"] + ([f"   :widths: {widths}"] if widths else []) + [""]
    for r in [head] + rows:
        out += [("   * - " if i == 0 else "     - ") + str(c) for i, c in enumerate(r)]
    return "\n".join(out) + "\n"


def fig(name, alt):
    return f".. image:: _static/{name}.png\n   :class: fc-figure\n   :alt: {alt}\n"


head = table(["Question", "Answer in the Base Case"], [
    ["How much copper does AI growth need until 2045?", f"about {n('aicu_base')} Mt, a little over one third of what a simple per-megawatt estimate gives ({n('E4_flat_cum_Mt')} Mt)"],
    ["Is the planned capacity reached if price allocates copper?", "yes, in all three supply scenarios"],
    ["What if the full demand of other users is protected?", f"{pc('env_base_central_p1.0_gap')} of the planned AI capacity is not built"],
    ["How much copper would close that gap?", f"{n('gap_in_Mt')} Mt, or {n('gap_in_pct_potential')}% of supply"]], "45 55")
open(os.path.join(GEN, "headline.rst"), "w").write(head)

w = E14[(E14.kind == "power") & (E14.case == "base")]
P = [[f"{int(y)} year{'s' if y > 1 else ''}"] + [f"{100 * w[(w.wait_yr == y) & (w['share'] == s)].gap_share.iloc[0]:.1f}%" for s in (0.25, 0.5, 1.0)] for y in (1, 2, 3, 4)]
body = f"""Results
=======

All numbers on this page are read from the result tables in ``results/``. "Not built" means the share of the
planned capacity that is missing, summed over 2025–2045.

Copper requirement
------------------

Most accelerators shipped after 2030 replace hardware at existing sites, and these sites need no new building
and no new grid connection. Counting site and grid copper only for growth gives {n('aicu_base')} Mt of copper
until 2045. Applying the full copper content to every shipped megawatt gives {n('E4_flat_cum_Mt')} Mt.

{fig('fig7_requirement_levers', 'Copper requirement, prices and measures')}
Allocation decides
------------------

{table(['Rule', 'AI capacity reached in 2035', 'Requests of other users met in 2035'], [
    ['AI is served first', pc('B1_ai_priority_base_r2035'), pc('B1_ai_priority_base_others2035')],
    ['All users are cut equally', pc('B1_prorata_base_r2035'), pc('B1_prorata_base_others2035')],
    ['AI receives what is left', '0%', pc('B1_ai_residual_base_others2035')],
    ['Price decides, strong response', pc('B2_announced_strong_base_r2035'), pc('B2_announced_strong_base_others_2035')],
    ['Price decides, stress case', pc('B2_announced_weak_base_r2035'), pc('B2_announced_weak_base_others_2035')]], '40 30 30')}
The first three rows use a fixed supply that does not react to scarcity. The last two let price act on supply
and demand. AI capacity is reached under price allocation because copper is only about
{pc('cu_cost_share_capex', 1)} of the cost of an AI data centre, so AI demand is assumed to react little to its price.
If AI investment reacted much more strongly, less capacity would be built.

{fig('fig5_bound', 'AI capacity under alternative allocation rules')}
Protection turns this around. With {pc('thr_p99')} of the requests of other users protected,
{pc('env_base_central_p0.99_gap')} of the planned AI capacity is not built. With {pc('thr_p95')} protected, the gap
disappears in the Base Case.

When copper begins to limit AI
------------------------------

The chart shows the share of capacity not built for different growth rates, levels of protection and copper
content per megawatt. The Base Case has a growth multiple of 1.

{fig('fig6_thresholds', 'Capacity not built by growth, protection and copper intensity')}
Falling ore grades
------------------

Known mine projects already imply a decline after 2030. Ore grades may fall faster. An additional decline of
1.5% a year, close to the historical fall in ore grade, gives the following picture for 2045.

{table(['', 'Known projects only', 'Extra decline of 1.5% a year'], [
    ['Mine output', n('geo_base_0_weak_mine_2045') + ' Mt', n('geo_base_15_weak_mine_2045') + ' Mt'],
    ['AI capacity reached', pc('geo_base_0_weak_r2045'), pc('geo_base_15_weak_r2045')],
    ['Requests of other users met', pc('geo_base_0_weak_others_2045'), pc('geo_base_15_weak_others_2045')],
    ['Not built if 95% of other requests are protected', pc('geo_gap_base_0_p0.95', 1), pc('geo_gap_base_15_p0.95', 1)]], '44 28 28')}
The first three rows assume price allocation with a weak response. Prices reach the upper limit of the model
around 2035, so this is a stress test and not a forecast.

{fig('fig_geology', 'Effect of a faster decline of mine output')}
Trade disruption
----------------

If 20% of mine output is missing from the market between 2028 and 2032, AI still reaches its planned capacity
under price allocation. Other users receive {pc('trade_base_20_announced_weak_others_window')} to
{pc('trade_base_20_announced_strong_others_window')} of their requests. With 95% protection, the fast-growth case
loses {pc('trade_liftoff_20_p0.95', 1)} of its capacity, compared with {pc('trade_liftoff_0_p0.95', 1)} without the
disruption.

Waiting for electricity
-----------------------

A finished site without a power connection adds no capacity. The table gives the share of planned capacity
lost when new sites wait longer than expected.

{table(['Extra wait', '25% of sites affected', '50% of sites', 'All new sites'], P)}
Even one extra year at a quarter of the sites costs more capacity than copper scarcity does under price
allocation.

Transformers and gallium
------------------------

Developers who order transformers early lose almost no capacity. Those who do not lose up to
{pc('tr_gap_noahead_max', 1)} in the fast-growth case. Shortages of electrical steel affect grid equipment most.
Gallium limits AI mainly through refining capacity, and its content in the hardware matters little.
A two-year loss of almost all primary supply cuts capacity in 2028 to {pc('ga_outage_r2028_min')}–{pc('ga_outage_r2028_max')} of the plan.

{fig('figD2_stress', 'Transformer and gallium stress tests')}
What helps
----------

With full protection of other users, 20% more recycled copper almost closes the Base Case gap. Using less copper at
sites, or keeping hardware one year longer, lowers it from {pc('E9_base_ref_gap')} to {pc('E9_base_site_gap')}.
Measures that act on the whole copper market therefore support more capacity than savings inside data
centres. Their costs have not been compared.

What the results do not say
---------------------------

- They are scenarios, not forecasts, and no probabilities are attached to them.
- The model is global. It does not follow trade between regions.
- It does not include financing, cancelled projects or the manufacture of gas turbines.
- Capacity is measured as electrical power. Gains in computing per watt are not counted.
"""
open(os.path.join(HERE, "results.rst"), "w").write(body)
