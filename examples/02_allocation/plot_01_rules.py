"""
Who gets the copper
===================

The same fixed supply is shared out by three rules. The rule decides whether AI capacity or the other
users absorb the shortage.
"""
import matplotlib.pyplot as plt
import numpy as np

from aimat.core import simulate
from aimat.inputs import build, load

D = load("../../data/model")
rules = {"ai_priority": ("AI first", "#285780", "-"), "prorata": ("equal cuts", "#009E73", "--"), "ai_residual": ("AI last", "#D55E00", ":")}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for rule, (label, color, ls) in rules.items():
    cfg = build(D, "B1", case="base", rule=rule)
    R = simulate(cfg)
    year = 2025 + np.arange(len(R["C"])) / 4
    want = cfg["materials"]["Cu"]["D0"].sum(0)
    ax[0].plot(year, 100 * R["C"] / R["Cstar"][:len(year)], color=color, ls=ls, lw=2.2, label=label)
    ax[1].plot(year, 100 * R["dlv"][0, 1:].sum(0) / want, color=color, ls=ls, lw=2.2)
ax[0].set_title("AI capacity", loc="left"); ax[1].set_title("Other users", loc="left")
ax[0].set_ylabel("share of target or request (%)"); ax[0].legend(frameon=False)
for a in ax:
    a.set_xlabel("year"); a.set_ylim(-3, 105)
fig.tight_layout()
