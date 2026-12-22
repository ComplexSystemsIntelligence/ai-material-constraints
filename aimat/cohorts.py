"""Cohort stocks with age-dependent exit (quarterly steps)."""
import numpy as np
from math import gamma


def weibull_survival(n, mean_life_q, shape):
    """Survival S[a], a = 0..n-1 quarters after commissioning (S[0] = 1)."""
    a = np.arange(n, dtype=float)
    if not np.isfinite(mean_life_q):
        return np.ones(n)
    scale = mean_life_q / gamma(1.0 + 1.0 / shape)
    return np.exp(-(a / scale) ** shape)


def fixed_survival(n, life_q):
    """All units leave exactly after life_q quarters."""
    return (np.arange(n) < life_q).astype(float)


def delay_kernel(mean_q, kind="fixed", order=3, nmax=None):
    """Discrete delay kernel g[j], j = 0..nmax, sum = 1.

    kind = 'fixed'  : all mass at round(mean_q)
    kind = 'erlang' : discretised Erlang(order) with the same mean
    """
    mean_q = float(mean_q)
    if kind == "fixed":
        g = np.zeros(int(round(mean_q)) + 1)
        g[int(round(mean_q))] = 1.0
        return g
    nmax = nmax or int(np.ceil(mean_q * 4)) + 4
    from scipy.stats import gamma as gdist
    edges = np.arange(nmax + 2) - 0.5
    edges[0] = 0.0
    cdf = gdist.cdf(edges, a=order, scale=mean_q / order)
    g = np.diff(cdf)
    return g / g.sum()


def split_kernel(mean_q):
    """Delay kernel with mass on the two neighbouring whole quarters, so that the mean delay is kept."""
    lo = int(np.floor(mean_q)); frac = float(mean_q) - lo
    g = np.zeros(lo + 2); g[lo], g[lo + 1] = 1.0 - frac, frac
    return g if frac > 1e-12 else g[: lo + 1]


class Cohort:
    """Stock built from dated additions; history occupies the first h slots."""

    def __init__(self, hist_adds, T, survival):
        hist_adds = np.asarray(hist_adds, dtype=float)
        self.h = len(hist_adds)
        self.T = T
        self.adds = np.zeros(self.h + T)
        self.adds[: self.h] = hist_adds
        self.S = np.asarray(survival, dtype=float)
        assert len(self.S) >= self.h + T + 1, "survival array too short"
        self.f = np.empty_like(self.S)
        self.f[0] = 0.0
        self.f[1:] = self.S[:-1] - self.S[1:]

    def add(self, t, amount):
        self.adds[self.h + t] += amount

    def stock(self, t):
        """Stock at the end of quarter t (additions of t included)."""
        i = self.h + t
        return float(self.adds[: i + 1] @ self.S[i::-1])

    def outflow(self, t):
        """Exits during quarter t."""
        i = self.h + t
        if i <= 0:
            return 0.0
        return float(self.adds[:i] @ self.f[i:0:-1])

    def projected(self, t, lead):
        """Stock at the end of t+lead from additions made up to and including t."""
        i = self.h + t
        idx = i + lead - np.arange(i + 1)
        idx = np.minimum(idx, len(self.S) - 1)
        return float(self.adds[: i + 1] @ self.S[idx])
