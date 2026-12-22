Data
====

The model reads small tables in ``data/model/``. ``model_parameters.csv`` lists every parameter with its
central value, range, unit, status and source. The registry in ``data/registry/`` gives the page, table or
cell in which each source value can be found.

.. list-table::
   :header-rows: 1
   :widths: 34 38 28

   * - Source
     - Used for
     - Terms of the source
   * - International Energy Agency reports, 2025 and 2026
     - AI demand cases, competing copper demand, mine and refinery projections
     - CC BY 4.0
   * - International Copper Study Group
     - annual world totals of copper production, use, stocks and capacity
     - © ICSG, publicly released; cite ICSG
   * - U.S. Geological Survey
     - historical mine production and gallium
     - public domain
   * - World Bank
     - copper price and industrial value added
     - CC BY 4.0
   * - Amoah et al. (2026), supplementary workbook
     - bill of materials in the screening
     - values cited, `doi:10.1016/j.resourpol.2026.105970 <https://doi.org/10.1016/j.resourpol.2026.105970>`_

The original reports and raw time series are not redistributed.

Limits of the inputs
--------------------

- Copper use per megawatt differs several-fold between published sources. All main results are tested with
  low and high values.
- No public statistic reports the world output of large transformers. The transformer results depend on a
  market estimate.
- Demand after 2035 is an assumption, because the published projections end there.
- The long-run reaction of mines to price cannot be read reliably from history. This is why the model uses
  three supply scenarios instead of one forecast.
