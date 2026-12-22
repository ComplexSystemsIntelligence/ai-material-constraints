"""
Replacement and growth
======================

Most accelerators shipped after 2030 replace older hardware. New sites are only needed for growth. The
example builds the Base Case with ample supply and splits hardware deliveries into the two parts.
"""
import matplotlib.pyplot as plt
import numpy as np

from aimat.core import metrics, simulate
from aimat.inputs import build, load

D = load("../../data/model")
R = simulate(build(D, "B0", case="base"))
year = 2025 + np.arange(len(R["C"])) / 4

# %%
# Capacity follows the demand case, because nothing is scarce in variant B0.
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(year, R["C"], color="#285780", lw=2.5)
ax.set_xlabel("year"); ax.set_ylabel("AI capacity (GW of IT power)")
fig.tight_layout()

# %%
# The metrics give capacity in selected years and the share of the target that is reached.
for k, v in metrics(R).items():
    print(f"{k:12s} {v:10.3f}")
