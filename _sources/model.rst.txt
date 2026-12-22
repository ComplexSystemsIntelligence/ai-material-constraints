Model
=====

The model is global and runs in quarterly steps from 2025 to 2045. Its outcome is the AI capacity in
operation, measured in GW of IT power.

Replacement is not growth
-------------------------

Servers are replaced after about five years. Buildings, power distribution and grid connections stay for
decades. The model therefore tracks vintages: hardware is charged for every shipment, while the copper of
sites and grid connections is charged only when capacity grows.

.. image:: _static/fig1_demand_cases.png
   :class: fc-figure
   :alt: Demand cases and hardware shipments

Four demand cases follow published projections of the International Energy Agency: the Base Case, a faster
case (Lift-Off), a slower case (Headwinds) and a case in which growth stops in 2030.

Which materials matter
----------------------

A screening compares the demand of new AI capacity with world supply. Copper and electrical steel need the
largest shares. Gallium is included because published estimates of its use differ by a factor of about one
hundred and one country dominates primary production.

.. image:: _static/fig2_screening.png
   :class: fc-figure
   :alt: Material demand of new AI capacity relative to world supply

Who gets the metal
------------------

Five sectors request copper: AI data centres, conventional data centres, power grids, electric vehicles and
the rest of the economy. Four variants describe supply and allocation.

.. list-table::
   :header-rows: 1
   :widths: 12 40 48

   * - Variant
     - Supply
     - Question
   * - B0
     - ample
     - How much material does the desired capacity require?
   * - B1
     - fixed supply potential, explicit allocation rules
     - What happens when supply does not respond?
   * - B2
     - copper market with mines, scrap, stocks and price
     - Who gives way when price allocates copper?
   * - B3
     - B2 with transformers and electrical steel
     - Do equipment lead times delay capacity?
   * - Bound
     - linear programme on the supply of B1
     - What is the most capacity that the copper balance allows?

The copper market
-----------------

Price rises when stocks fall. A higher price lowers the demand of other sectors, brings more scrap back and,
after years of delay, adds mine capacity. The size of these responses is uncertain, so three supply
scenarios span the plausible range:

- **Announced projects, strong response**: only known mine projects, but supply and demand react strongly to price.
- **Pipeline replenished, weak response**: new projects keep coming as in the past. This is the optimistic case.
- **Announced projects, weak response**: known projects only and little reaction to price. This is the stress case.

.. image:: _static/fig4_copper_response.png
   :class: fc-figure
   :alt: Price, demand and mine capacity responses

The bound on feasible capacity
------------------------------

A linear programme looks for the best possible plan. It may stockpile copper in early years, but it must
deliver a protected share of the requests of other users. The result limits the total capacity over the whole
period under the given supply. It does not limit capacity in each single quarter.
