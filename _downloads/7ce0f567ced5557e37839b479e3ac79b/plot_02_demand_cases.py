"""
Copper needed in the demand cases
=================================

With ample supply, the simulation returns the copper that each demand case requires until 2045.
"""
import matplotlib.pyplot as plt

from aimat.core import simulate
from aimat.inputs import build, load

D = load("../../data/model")
cases = {"base": "Base Case", "liftoff": "Lift-Off", "headwinds": "Headwinds", "stall": "Growth stops in 2030"}
copper = {}
for case, label in cases.items():
    R = simulate(build(D, "B0", case=case))
    copper[label] = R["dlv"][0, 0].sum() / 1e3        # kt to Mt
print({k: round(float(v), 1) for k, v in copper.items()})

fig, ax = plt.subplots(figsize=(7, 3))
b = ax.barh(list(copper)[::-1], list(copper.values())[::-1], color="#285780")
ax.bar_label(b, fmt="%.1f", padding=4)
ax.set_xlabel("copper for AI data centres, 2025-2045 (Mt)")
ax.margins(x=0.1); fig.tight_layout()
