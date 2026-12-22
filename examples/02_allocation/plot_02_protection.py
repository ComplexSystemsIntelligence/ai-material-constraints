"""
How much protection AI growth can bear
======================================

The linear programme finds the largest AI capacity when a given share of the requests of other users must be
met. A small change in protection makes a large difference.
"""
import matplotlib.pyplot as plt

from aimat.envelope import envelope
from aimat.inputs import build, load

D = load("../../data/model")
protection = [0.95, 0.96, 0.97, 0.98, 0.99, 1.0]
fig, ax = plt.subplots(figsize=(7, 3.6))
for case, label, color, m in (("base", "Base Case", "#285780", "o"), ("liftoff", "Lift-Off", "#D55E00", "s")):
    cfg = build(D, "B1", case=case)
    gap = []
    for p in protection:
        e = envelope(cfg, cfg["potential"], protect=p, equip=False)
        gap.append(100 * e["gap_GWyr"] / (e["Cstar"].sum() * 0.25))
    print(label, [round(float(g), 1) for g in gap])
    ax.plot([100 * p for p in protection], gap, color=color, marker=m, lw=2.2, label=label)
ax.set_xlabel("protected share of the requests of other users (%)")
ax.set_ylabel("planned AI capacity not built (%)")
ax.legend(frameon=False); fig.tight_layout()
