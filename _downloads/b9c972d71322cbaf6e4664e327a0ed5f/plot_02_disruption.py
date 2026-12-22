"""
Five years without part of the mine output
==========================================

A share of mine output is missing from the market between 2028 and 2032. Price allocates the remaining copper.
The curves show yearly means, because the quarterly price swings strongly in the first year of the loss.

The price is relative to the reference price of the model. Requests are measured at that price, so other users can
receive more than 100% when copper is cheaper.
"""
import matplotlib.pyplot as plt
import numpy as np

from aimat.core import simulate
from aimat.inputs import build, load

D = load("../../data/model")
yearly = lambda x: np.asarray(x)[:84].reshape(21, 4).mean(1)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for loss, color, ls in ((0.0, "#8A8A8A", "-"), (0.1, "#56B4E9", "--"), (0.2, "#285780", "-"), (0.3, "#D55E00", ":")):
    m = np.ones(84); m[12:32] = 1 - loss
    cfg = build(D, "B2", case="base", world="announced_strong", mined_mult=m)
    R = simulate(cfg); year = np.arange(2025, 2046)
    ax[0].plot(year, yearly(cfg["materials"]["Cu"]["supply"].rec["P"]), color=color, ls=ls, lw=2, label=f"{loss:.0%} missing")
    ax[1].plot(year, 100 * yearly(R["dlv"][0, 1:].sum(0)) / yearly(cfg["materials"]["Cu"]["D0"].sum(0)), color=color, ls=ls, lw=2)
ax[0].set_ylabel("copper price (reference price = 1)"); ax[1].set_ylabel("requests of other users met (%)")
for a in ax:
    a.axvspan(2027.5, 2032.5, color="#EEF2F6", zorder=0); a.set_xlabel("year"); a.set_xticks(range(2025, 2046, 5))
ax[0].legend(frameon=False); fig.tight_layout()
