Material constraints on AI infrastructure growth
================================================

.. image:: _static/banner.png
   :alt: Can materials keep up with AI?
   :class: fc-banner

AI data centres need copper, transformers, electrical steel and gallium, and so do power grids, electric
vehicles and the rest of the economy. This site presents a model that asks how much AI capacity the supply
of these materials can support between 2025 and 2045, and who gives way when supply is short.

.. raw:: html

   <div class="fc-key">
   <p><b>Main result.</b> AI uses only a small share of the world's copper. If copper goes to whoever pays the
   market price, the planned AI capacity can be built and other users receive less. If other users are
   protected, a shortfall of about one per cent of supply is enough to stop a large part of AI growth. The rule
   that shares out the metal matters more than the amount AI needs.</p>
   </div>

.. include:: _generated/headline.rst

.. code-block:: bash

   git clone https://github.com/ComplexSystemsIntelligence/ai-material-constraints
   cd ai-material-constraints && pip install -r requirements.txt
   python scripts/run_experiments.py      # every result table, about two minutes

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Model
      :link: model
      :link-type: doc
      :class-card: fc-blue

      Hardware and site vintages, the copper market, transformers and gallium, and the bound on
      feasible capacity.

   .. grid-item-card:: Results
      :link: results
      :link-type: doc
      :class-card: fc-verm

      Copper requirement, allocation, thresholds, geology, trade, power supply and measures.

   .. grid-item-card:: Example gallery
      :link: auto_examples/index
      :link-type: doc
      :class-card: fc-green

      Runnable examples that build a scenario, simulate it and plot the outcome.

   .. grid-item-card:: Data
      :link: data
      :link-type: doc
      :class-card: fc-orange

      Input tables, the source of every parameter and the terms of the sources.

   .. grid-item-card:: Reproduction
      :link: reproduce
      :link-type: doc
      :class-card: fc-sky

      Scripts, tests and the executed notebook, also in Google Colab.

   .. grid-item-card:: API reference
      :link: api
      :link-type: doc
      :class-card: fc-pink

      Scenario builder, simulation core, supply modules and the linear programme.

.. toctree::
   :maxdepth: 1
   :hidden:

   model
   results
   auto_examples/index
   data
   reproduce
   api
   citing
