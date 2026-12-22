Reproduction
============

The executed notebook contains the full implementation, the calibration, all experiments and all figures. It
runs in about ten minutes.

.. button-link:: https://colab.research.google.com/github/ComplexSystemsIntelligence/ai-material-constraints/blob/main/AI_material_constraints_reproduction.ipynb
   :color: primary

   Open in Google Colab

On your own computer:

.. code-block:: bash

   git clone https://github.com/ComplexSystemsIntelligence/ai-material-constraints
   cd ai-material-constraints
   pip install -r requirements.txt
   python -m pytest -q tests
   python scripts/calibrate_copper.py      # optional, about 6 minutes; the outputs are included
   python scripts/run_experiments.py       # about 2 minutes
   python scripts/key_numbers.py
   python scripts/make_figures.py

.. list-table:: Experiments
   :header-rows: 1
   :widths: 14 86

   * - Name
     - Content
   * - E1–E5
     - model variants, feasibility bound, effect of AI demand, cohort and flat accounting, thresholds
   * - E6, E7
     - transformers and electrical steel, gallium
   * - E8, E9
     - additional copper needed to close the gap, measures
   * - E10–E12
     - sensitivity, structural tests, AI demand that reacts to price
   * - E13
     - mine output that declines faster than the project list
   * - E14
     - five-year loss of mine output; sites that wait for electricity

Results agree across platforms to the printed precision. The calibration and the sensitivity indices can
differ in later digits, because they depend on floating-point details of the numerical libraries.
