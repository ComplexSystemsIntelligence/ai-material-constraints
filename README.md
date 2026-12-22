# Material constraints on AI infrastructure growth

Can material supply keep pace with the planned growth of AI data centres? This repository holds the model, the input data, the stored results and an executed notebook that reproduce the article

J. Abonyi, A. Gelencsér. *Material constraints on AI infrastructure growth: a dynamic assessment of feasible data-centre capacity.* Manuscript for *Resources Policy* (2026).

## The model

The quarterly stock-flow model covers 2025-2045. It tracks hardware and site vintages, so that the copper of buildings and grid connections is charged only to the capacity that needs it. AI data centres compete for copper with power grids, electric vehicles and the rest of the economy.

| Variant | Supply | Question |
|---|---|---|
| B0 | ample | How much material does the desired capacity require? |
| B1 | fixed copper supply potential, explicit allocation rules | How much capacity is reached when supply does not respond? |
| B2 | price-responsive copper cycle | Who gives way when price allocates copper? |
| B3 | B2 with transformers and electrical steel | Do equipment lead times delay capacity? |
| Bound | linear programme on the supply of B1 | What is the largest cumulative capacity the copper balance allows? |

## Results in brief

- **Accounting.** Separating replacement from growth reduces the estimated copper demand of AI to a little over one third of a flat-intensity estimate.
- **Allocation.** When price allocates copper and AI demand is insensitive to its price, desired capacity is reached in all three supply scenarios and other users give way. When other users are protected, a copper shortfall of about one per cent of supply removes a large part of AI capacity.
- **Geology.** If mine output declines faster than the published project list, AI still obtains nearly all its copper under price allocation, but other users receive much less, and weaker protection is enough to constrain AI.
- **Trade and power.** A five-year loss of mine output is absorbed by other users under price allocation. Unplanned waiting for a power connection can cost more capacity than copper scarcity does under price allocation.

## Reproduce

```
git clone https://github.com/ComplexSystemsIntelligence/ai-material-constraints
cd ai-material-constraints
pip install -r requirements.txt
python -m pytest -q tests
python scripts/calibrate_copper.py      # about 6 minutes; optional, its outputs are included
python scripts/run_experiments.py       # about 2 minutes
python scripts/key_numbers.py
python scripts/make_figures.py
python scripts/make_tex_inputs.py       # numbers and table rows of the manuscript
```

`AI_material_constraints_reproduction.ipynb` performs the same steps in one pass and also runs in [Google Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/ai-material-constraints/blob/main/AI_material_constraints_reproduction.ipynb). It takes about ten minutes.

## Contents

| Path | Content |
|---|---|
| `aimat/` | cohorts, supply representations, simulation core, feasibility bound, scenario builder, historical copper run |
| `scripts/` | calibration, experiments E1-E14, key numbers, figures, manuscript inputs, notebook builder |
| `tests/` | unit tests of balances, allocation, order book, production pipeline, scrap flows and limit cases |
| `data/model/` | input tables of the model; `model_parameters.csv` gives value, range, unit, status and source of each parameter |
| `data/registry/` | parameter registry with source locators, bibliography of the sources, log and coding of the literature search |
| `results/` | one CSV per experiment and `key_numbers.csv` with every number quoted in the article |
| `figures/` | figures of the article (PDF and PNG) |

| Experiment | Content |
|---|---|
| E1-E5 | model variants, feasibility bound, marginal effect of AI demand, cohort and flat accounting, thresholds |
| E6, E7 | transformer and electrical-steel chain, gallium stress |
| E8, E9 | additional copper needed to close the gap, interventions |
| E10-E12 | global sensitivity, structural tests, price-dependent AI demand |
| E13 | mine output that declines faster than the project list |
| E14 | five-year loss of mine output; sites that wait for electricity |

## Numerical reproducibility

Linear programmes are solved with HiGHS through `scipy.optimize.linprog`. Results agree across platforms and SciPy versions to the printed precision, not bit for bit: the least-squares calibration and the sensitivity indices depend on floating-point details of the linear-algebra libraries.

The bound limits cumulative capacity (GW-years) under a given supply and protected share. It does not limit capacity in each quarter.

## Limits of the inputs

Every parameter carries a status in the registry, and assumptions are varied in the sensitivity analysis. Three inputs are provisional because the primary document was not available to us: the text of Amoah et al. (2026), of which only the supplementary workbook was used; the Supporting Information of Glöser et al. (2013), whose lifetimes come from secondary reproductions; and two gallium papers of Frenzel et al., read as abstracts. No public source reports the global output of the power transformers that compete with data-centre units, so the transformer results are conditional on a market estimate.

## Authors

János Abonyi, HUN-REN–PE Complex Systems Monitoring Research Group and Human- and Society-Centered Artificial Intelligence Research Network, University of Pannonia; András Gelencsér, HUN-REN–PE Air Chemistry Research Group and Research Institute of Biomolecular, Environmental and Chemical Engineering, University of Pannonia; Veszprém, Hungary.

## Funding

This work was supported by the National Research, Development and Innovation Office (NKFIH) of Hungary under project ADVANCED_26 – 157695.

## Citation and licence

Please cite the article and this repository (`CITATION.cff`). Code: MIT. Data compiled by the authors and results: CC BY 4.0. Values taken from third parties remain subject to the terms of their sources; see [data/README.md](data/README.md).
