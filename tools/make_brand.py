"""Banner, logo and favicon of the documentation (docs/_static)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "_static")
NAVY, BRAND, VERM, BAND = "#14304a", "#285780", "#D55E00", "#EEF2F6"


def bars(ax, x, y, w, h, n=5, gap=0.35):
    """Growing capacity bars under a flat supply line; the part above the line is not supplied."""
    b = w / (n + gap * (n - 1)); lim = y + 0.62 * h
    for i in range(n):
        top = y + h * (0.24 + 0.76 * i / (n - 1)); x0 = x + i * b * (1 + gap)
        ax.add_patch(Rectangle((x0, y), b, min(top, lim) - y, fc=BRAND, lw=0, zorder=2))
        if top > lim:
            ax.add_patch(Rectangle((x0, lim), b, top - lim, fc="white", ec=VERM, lw=1.6, hatch="////", zorder=2))
    ax.plot([x - 0.08 * w, x + 1.08 * w], [lim, lim], color=VERM, lw=4, zorder=3)


def banner():
    fig = plt.figure(figsize=(16, 4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 8); ax.set_ylim(0, 2); ax.axis("off")
    ax.add_patch(Rectangle((0.25, 0), 2.6, 2, color=BAND, lw=0))
    bars(ax, 0.6, 0.3, 1.9, 1.4)
    ax.text(3.2, 1.25, "AI material constraints", fontsize=46, fontweight="bold", color=NAVY, va="center")
    ax.text(3.23, 0.66, "how much data-centre capacity can copper, transformers,\nelectrical steel and gallium support by 2045?", fontsize=20,
            color=BRAND, va="center", linespacing=1.3)
    ax.add_patch(Rectangle((3.23, 0.22), 0.7, 0.04, color=VERM))
    fig.savefig(os.path.join(OUT, "banner.png"), dpi=100); plt.close(fig)


def square(name, px, n):
    fig = plt.figure(figsize=(1, 1), dpi=px)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.03, 0.03), 0.94, 0.94, boxstyle="round,pad=0,rounding_size=0.15", fc=BAND, lw=0))
    plt.rcParams["hatch.linewidth"] = 0.4
    lim = 0.6; b = 0.7 / (n + 0.35 * (n - 1))
    for i in range(n):
        top = 0.32 + 0.52 * i / (n - 1); x0 = 0.15 + i * b * 1.35
        ax.add_patch(Rectangle((x0, 0.16), b, min(top, lim) - 0.16, fc=BRAND, lw=0))
        if top > lim:
            ax.add_patch(Rectangle((x0, lim), b, top - lim, fc="#F3C9AD", lw=0))
    ax.plot([0.1, 0.9], [lim, lim], color=VERM, lw=3)
    fig.savefig(os.path.join(OUT, name), dpi=px, transparent=True); plt.close(fig)


banner(); square("logo.png", 512, 4); square("favicon.png", 64, 3)
