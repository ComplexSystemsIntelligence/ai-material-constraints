"""
A faster decline of mine output
===============================

The decline of ore grade is represented by a yearly factor on mine output after 2025. The factor comes on top of the
decline that the list of known projects already contains.
"""
import matplotlib.pyplot as plt
import numpy as np

from aimat.envelope import envelope
from aimat.inputs import build, load

D = load("../../data/model")
rates = [0.0, 0.01, 0.015, 0.02, 0.03]
fig, ax = plt.subplots(figsize=(7, 3.6))
for case, label, color, m in (("base", "Base Case", "#285780", "o"), ("liftoff", "Lift-Off", "#D55E00", "s")):
    gap = []
    for g in rates:
        mult = (1 - g) ** ((np.arange(84) + 0.5) / 4)
        cfg = build(D, "B1", case=case, mined_mult=mult)
        e = envelope(cfg, cfg["potential"], protect=0.95, equip=False)
        gap.append(100 * e["gap_GWyr"] / (e["Cstar"].sum() * 0.25))
    print(label, [round(float(x), 1) for x in gap])
    ax.plot([100 * g for g in rates], gap, color=color, marker=m, lw=2.2, label=label)
ax.set_xlabel("extra decline of mine output (% per year)")
ax.set_ylabel("planned AI capacity not built (%)")
ax.set_title("95% of the requests of other users protected", loc="left", fontsize=10)
ax.legend(frameon=False); fig.tight_layout()
