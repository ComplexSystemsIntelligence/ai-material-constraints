API reference
=============

The package ``aimat`` is used from the repository folder. A run has two steps: ``build`` creates a
configuration and ``simulate`` runs it.

.. code-block:: python

   from aimat.inputs import load, build
   from aimat.core import simulate, metrics

   D = load()
   R = simulate(build(D, "B2", case="base", world="announced_strong"))
   metrics(R)

Scenario builder
----------------

.. autofunction:: aimat.inputs.load
.. autofunction:: aimat.inputs.build
.. autofunction:: aimat.inputs.ai_block
.. autofunction:: aimat.inputs.cu_potential
.. autofunction:: aimat.inputs.cu_cycle
.. autofunction:: aimat.inputs.add_equipment
.. autofunction:: aimat.inputs.add_gallium

Simulation
----------

.. autofunction:: aimat.core.simulate
.. autofunction:: aimat.core.metrics
.. autofunction:: aimat.core.allocate

Supply modules
--------------

.. autoclass:: aimat.supply.PotentialSupply
.. autoclass:: aimat.supply.CapacitySupply
.. autoclass:: aimat.supply.CopperCycle

Feasibility bound
-----------------

.. autofunction:: aimat.envelope.envelope
