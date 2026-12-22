"""Supply modules: demand-pulled potential paths, capacity-limited by-products and
processed products, and a price-responsive copper cycle."""
import numpy as np
from .cohorts import Cohort, delay_kernel


class PotentialSupply:
    """Exogenous potential output per quarter (agency projection, weighted once).
    Output is pulled by requests plus restocking, so unused potential is not banked."""

    def __init__(self, potential, I_target_q=1.0):
        self.potential = np.asarray(potential, dtype=float)
        self.I_target_q = I_target_q
        self.price = None

    def inflow(self, t, requested, inventory):
        restock = max(0.0, self.I_target_q * requested - inventory)
        return float(min(self.potential[t], requested + restock))

    def update(self, t, **kw):
        pass


class CapacitySupply:
    """Capacity-limited qualified output with a ceiling (by-product potential or none)
    and capacity additions that follow sustained high utilisation after a build delay."""

    def __init__(self, T, cap0, ceiling=None, announced=None, u_trigger=0.9,
                 g_rate=0.0, build_q=8, build_kind="fixed", tau_u=4.0,
                 I_target_q=1.0, outage=None):
        self.T = T
        self.cap = float(cap0)
        self.ceiling = np.full(T, np.inf) if ceiling is None else np.asarray(ceiling, float)
        self.announced = np.zeros(T) if announced is None else np.asarray(announced, float)
        self.u_trigger, self.g_rate, self.tau_u = u_trigger, g_rate, tau_u
        self.kernel = delay_kernel(build_q, build_kind)
        self.sched = np.zeros(T + len(self.kernel) + 1)
        self.u_s = 0.0
        self.I_target_q = I_target_q
        self.outage = np.ones(T) if outage is None else np.asarray(outage, float)
        self.cap_path = np.zeros(T)
        self.price = None

    def effective_cap(self, t):
        return min(self.cap, self.ceiling[t]) * self.outage[t]

    def inflow(self, t, requested, inventory):
        restock = max(0.0, self.I_target_q * requested - inventory)
        self._last_req = requested + restock
        return float(min(self.effective_cap(t), requested + restock))

    def update(self, t, **kw):
        cap_eff = max(self.effective_cap(t), 1e-12)
        u = min(1.5, self._last_req / cap_eff)
        self.u_s += (u - self.u_s) / self.tau_u
        if self.u_s > self.u_trigger and self.g_rate > 0:
            start = self.g_rate * self.cap
            self.sched[t + np.arange(len(self.kernel))] += start * self.kernel
        self.cap_path[t] = self.cap
        self.cap += self.announced[t] + self.sched[t]


class CopperCycle:
    """Refined-copper cycle in elasticity form.

    Mine capacity = reference path (existing and committed capacity) x exp(eps_K * L),
    where L is a distributed lag of the log real price relative to its reference level
    (brownfield and greenfield delay kernels). Output adds a short-run utilisation
    response. Secondary refined supply follows the end-of-life outflow of the in-use
    cohorts. The price moves towards a stock-to-use curve A * coverage^(-b).
    Prices are relative to the reference real price (index 1)."""

    REC = ("M", "resp", "P", "mine", "secondary", "refined", "cov", "util")

    def __init__(self, T, p):
        self.T, self.p = T, p
        self.M_exo = np.asarray(p["M_exo"], float)           # kt per quarter
        self.u_ref = np.broadcast_to(np.asarray(p["u_ref"], float), (T,))
        self.K = np.broadcast_to(np.asarray(p.get("K_ref", np.inf), float), (T,))
        self.rho = np.broadcast_to(np.asarray(p["rho_sec"], float), (T,))
        self.P = float(p["P0"]); self.Pd = float(p.get("Pd0", p["P0"]))
        kind, order = p.get("delay_kind", "erlang"), p.get("erlang_order", 3)
        kb = delay_kernel(p["tau_brown_q"], kind, order); kg = delay_kernel(p["tau_green_q"], kind, order)
        n = max(len(kb), len(kg)); ker = np.zeros(n)
        ker[: len(kb)] += p["share_brown"] * kb; ker[: len(kg)] += (1 - p["share_brown"]) * kg
        self.kernel = ker
        hist = np.asarray(p.get("lnP_hist", np.zeros(n)), float)          # quarterly log price before t = 0
        if len(hist) < n:
            hist = np.concatenate([np.full(n - len(hist), hist[0] if len(hist) else 0.0), hist])
        self.lnP = np.concatenate([hist, np.zeros(T)]); self.h = len(hist)
        self.L0 = float(self.kernel @ self.lnP[self.h - 1:: -1][:n])       # lag state embodied in the reference path
        self.price = self.P
        self.rec = {k: np.zeros(T) for k in self.REC}

    def response(self, t):
        i = self.h + t - 1                                                # prices up to the previous quarter
        L = float(self.kernel @ self.lnP[i:: -1][: len(self.kernel)])
        return float(np.exp(self.p["eps_K"] * (L - self.L0)))

    def utilisation(self, t):
        p = self.p
        return float(np.clip(self.u_ref[t] * self.P ** p["eps_u"], p.get("u_min", 0.5), p.get("u_max", 0.97)))

    def inflow(self, t, requested, inventory, eol_outflow=0.0):
        p = self.p
        resp, u = self.response(t), self.utilisation(t)
        mine = self.M_exo[t] * resp * u
        rate = min(self.rho[t] * self.Pd ** p.get("eps_chi", 0.0), p.get("rho_max", 0.95))
        sec = rate * eol_outflow
        refined = min(self.K[t], p.get("prim_yield", 1.0) * mine + sec)
        self._f = (mine, sec, refined, u, resp)
        return float(refined)

    def update(self, t, requested=0.0, inventory=0.0, **kw):
        p = self.p
        mine, sec, refined, u, resp = self._f
        cov = inventory / max(requested, 1e-9)
        if p.get("closure", "level") == "level":
            target = p["price_A"] * max(cov, 1e-3) ** (-p["price_b"])
            self.P = float(np.clip(self.P + (target - self.P) / p.get("tau_P_q", 2.0), p.get("P_min", 0.1), p.get("P_max", 10.0)))
        elif p["closure"] == "rate":
            # alternative closure: the rate of price change follows the coverage gap
            dP = float(np.clip(p["beta"] * (p["cov_star"] - cov) / p["cov_star"], -0.3, 0.3))
            self.P = float(np.clip(self.P * (1.0 + dP), p.get("P_min", 0.1), p.get("P_max", 10.0)))
        for k, v in zip(self.REC, (self.M_exo[t] * resp, resp, self.P, mine, sec, refined, cov, u)):
            self.rec[k][t] = v
        self.lnP[self.h + t] = np.log(self.P)
        self.Pd += (self.P - self.Pd) / p["tau_d_q"]
        self.price = self.P
