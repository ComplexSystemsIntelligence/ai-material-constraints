"""Figures of the article. The result figures are drawn from the result tables; the two figures that
introduce the demand cases and the copper market are computed from the inputs and the parameter sets."""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path("figures"); OUT.mkdir(exist_ok=True)
INK, GREY, LIGHT = "#222222", "#8a8a8a", "#cfcfcf"
C_AI, C_ENV, C_ALT, C_WARN = "#1f5fa8", "#d1701f", "#3a8f6b", "#b03060"      # blue: desired/served; orange: constrained; green: second series; alarm


def style():
    mpl.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.3, "savefig.dpi": 300, "figure.dpi": 120,
                         "font.family": "DejaVu Sans", "axes.titlelocation": "left", "pdf.fonttype": 42, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})


def letter(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300); plt.close(fig)


def fig_screening():
    S = pd.read_csv("data/model/screening.csv", index_col=0); A = pd.read_csv("data/model/screening_alt.csv")
    S = S.sort_values("share_2035"); names = {"C": "Graphite", "REE": "Rare earths", "GOES": "Electrical steel (GOES)", "Cu": "Copper", "Li": "Lithium", "Ta": "Tantalum", "Ge": "Germanium", "Al": "Aluminium",
                                              "Co": "Cobalt", "Zn": "Zinc", "Ga": "Gallium", "Ni": "Nickel", "Pd": "Palladium", "Sn": "Tin", "In": "Indium", "Fe": "Iron and steel", "Ag": "Silver", "Si": "Silicon"}
    fig, ax = plt.subplots(figsize=(5.2, 4.2)); y = np.arange(len(S))
    ax.hlines(y, S.share_2035 * S.lo_over_mid, S.share_2035 * S.hi_over_mid, color=LIGHT, lw=3, zorder=1)
    ax.scatter(S.share_2035, y, s=22, color=C_AI, zorder=3, label="bill of materials of Amoah et al., 2035 (bar: low to high factor)")
    for _, r in A.iterrows():
        yy = list(S.index).index(r.material); unc = r.status == "press_unconfirmed"
        ax.scatter(r.share, yy, s=26, facecolors="none", edgecolors=C_WARN if unc else C_ENV, marker="D" if unc else "o", lw=1.0, zorder=4)
    ax.scatter([], [], s=26, facecolors="none", edgecolors=C_ENV, label="IEA, data centres in 2030, share of 2024 demand")
    ax.scatter([], [], s=26, facecolors="none", edgecolors=C_WARN, marker="D", label="trade-press intensity, unconfirmed")
    ax.axvline(0.01, color=GREY, lw=0.6, ls=":"); ax.text(0.0105, len(S) - 0.4, "1%", fontsize=7.5, color=GREY, va="top")
    ax.set_xscale("log"); ax.set_xlim(5e-6, 0.5); ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1]); ax.set_xticklabels(["0.001%", "0.01%", "0.1%", "1%", "10%"])
    ax.set_yticks(y); ax.set_yticklabels([names.get(m, m) for m in S.index]); ax.set_ylim(-0.7, len(S) - 0.3)
    ax.set_xlabel("demand of new AI data-centre capacity as a share of world supply in 2025")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.16), handletextpad=0.3, borderaxespad=0.0, ncol=1)
    save(fig, "fig2_screening")


def fig_history():
    H = pd.read_csv("data/model/cu_history_sim_vs_obs.csv"); c = H[H.set == "calibrated"]; s = H[H.set == "strong"]
    fig, axs = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True)
    spec = [("usage", "refined copper use, Mt", 1e-3), ("mine", "mine production, Mt", 1e-3), ("price", "real price,\nk USD(2024)/t", 1e-3), ("stocks", "year-end stocks, Mt", 1e-3)]
    for ax, (k, lab, f), L in zip(axs.ravel(), spec, "abcd"):
        ax.axvspan(2015.5, 2025.5, color="#f1f1f1", zorder=0)
        ax.plot(c.year, c[f"{k}_obs"] * f, color=INK, lw=1.0, marker="o", ms=2.2, label="observed")
        ax.plot(c.year, c[f"{k}_sim"] * f, color=C_AI, label="model, calibrated set")
        ax.plot(s.year, s[f"{k}_sim"] * f, color=C_ENV, lw=0.9, ls="--", label="model, literature long-run elasticities")
        ax.set_ylabel(lab); ax.margins(x=0.02); letter(ax, L)
    axs[0, 0].text(2020.5, axs[0, 0].get_ylim()[0] + 0.04 * np.diff(axs[0, 0].get_ylim())[0], "held out", fontsize=8, color=GREY, ha="center")
    axs[0, 1].set_xlim(1996.3, 2025.7)
    hh, ll = axs[0, 0].get_legend_handles_labels(); fig.legend(hh, ll, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handlelength=1.8)
    for ax in axs[1]:
        ax.set_xlabel("year")
    fig.tight_layout(w_pad=2.2, h_pad=1.6, rect=(0, 0.05, 1, 1)); save(fig, "figC1_history")


def fig_envelope():
    Pth = pd.read_csv("results/paths.csv"); E2 = pd.read_csv("results/E2_envelope_frontier.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.0]))
    hs = []
    for ax, case, ttl, L in zip(axs[:2], ("base", "liftoff"), ("Base Case demand", "Lift-Off demand"), "ab"):
        e = Pth[(Pth.kind == "envelope") & (Pth.case == case)]
        d = e[e.setting == "protect=0.0"]
        b3 = Pth[(Pth.kind == "B3") & (Pth.case == case) & (Pth.setting == "announced_strong")]
        h1, = ax.plot(b3.t, b3.C, color=C_AI, lw=2.4, alpha=0.85, label="served when the price allocates copper (all three supply worlds)")
        h0, = ax.plot(d.t, d.Cstar, color=INK, lw=0.9, ls=(0, (4, 2)), label="desired capacity")
        for pr, col, lw in ((0.98, "#e9ae7f", 1.1), (0.99, "#dc8a45", 1.1), (1.0, C_ENV, 1.6)):
            x = e[e.setting == f"protect={pr}"]; h2, = ax.plot(x.t, x.C, color=col, lw=lw, label="path of the feasibility bound, competing uses protected (share at right)")
            ax.text(2046.4, x.C.iloc[-1], f"{pr:g}", fontsize=7.5, color=col, va="center")
        r = Pth[(Pth.kind == "B1") & (Pth.case == case) & (Pth.setting == "ai_residual")]
        h3, = ax.plot(r.t, r.C, color=C_ENV, lw=0.9, ls=":", label="simulation, AI as residual user, no stockpiling")
        ax.set_title(ttl); ax.set_xlabel("year"); ax.set_xlim(2025, 2049); ax.set_ylim(0, 185); ax.set_xticks([2025, 2030, 2035, 2040, 2045]); letter(ax, L)
        hs = [h0, h1, h2, h3]
    axs[0].set_ylabel("AI IT capacity, GW")
    ax = axs[2]
    for case, col, lab in (("headwinds", GREY, "Headwinds"), ("base", C_AI, "Base Case"), ("liftoff", C_WARN, "Lift-Off")):
        x = E2[(E2.case == case) & (E2.bom == "central") & (E2.protect >= 0.9)]
        ax.plot(x.protect, 100 * x.gap_share, color=col, marker="o", ms=2.5); ax.text(1.003, 100 * x.gap_share.iloc[-1], lab, fontsize=7.5, color=col, va="center")
    x = E2[(E2.case == "base") & (E2.bom == "high") & (E2.protect >= 0.9)]; ax.plot(x.protect, 100 * x.gap_share, color=C_AI, lw=0.8, ls="--")
    ax.text(0.903, 66, "dashed: Base Case with\nthe high copper intensity", fontsize=7.5, color=C_AI, ha="left", va="center")
    ax.set_xlim(0.9, 1.03); ax.set_xticks([0.9, 0.95, 1.0]); ax.set_ylim(-2, 75); ax.set_xlabel("protected share of competing uses")
    ax.set_ylabel("unserved AI capacity,\n% of desired GW-years"); ax.set_title("Gap against protection"); letter(ax, "c")
    fig.legend(handles=hs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), handlelength=2.0, columnspacing=1.5)
    fig.tight_layout(w_pad=1.4, rect=(0, 0.12, 1, 1)); save(fig, "fig5_bound")


def fig_thresholds():
    E5 = pd.read_csv("results/E5_thresholds_envelope.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    cmap = mpl.colormaps["Oranges"]
    for ax, bom, L in zip(axs, ("low", "central", "high"), "abc"):
        M = E5[E5.bom == bom].pivot(index="protect", columns="growth_mult", values="gap_share")
        im = ax.imshow(100 * M.values, cmap=cmap, vmin=0, vmax=100, aspect="auto", origin="lower")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = 100 * M.values[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else INK)
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f"{g:g}" for g in M.columns]); ax.set_yticks(range(M.shape[0])); ax.set_yticklabels([f"{p:g}" for p in M.index])
        ax.set_title(f"{bom} copper intensity"); ax.tick_params(length=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        letter(ax, L)
    axs[0].set_ylabel("protected share of\ncompeting uses"); axs[1].set_xlabel("AI capacity growth after 2025 as a multiple of the Base Case")
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label("unserved AI capacity, % of desired GW-years", fontsize=8); cb.ax.tick_params(labelsize=7.5); cb.outline.set_visible(False)
    save(fig, "fig6_thresholds")


def fig_cohort_mitigation():
    Pth = pd.read_csv("results/paths.csv"); E9 = pd.read_csv("results/E9_mitigation.csv"); KN = pd.read_csv("results/key_numbers.csv", index_col=0)["value"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw=dict(width_ratios=[1, 1.15, 1.1]))
    ax = axs[0]; a = Pth[(Pth.kind == "ai_copper") & (Pth.case == "base")]
    for lab, col, txt, dy in (("flat", C_ENV, "full bill of materials\nper shipped MW", 0.0), ("cohort", C_AI, "cohort model", 0.0)):
        x = a[a.setting == lab]; yr = x.groupby(np.floor(x.t - 1e-9).astype(int)).ai_cu.mean() / 1e3
        ax.plot(yr.index, yr.values, color=col); ax.text(2045.4, yr.values[-1], txt, color=col, fontsize=7.5, va="center")
    ax.scatter([2030, 2035], [KN["amoah_cu_2030"] / 1e3, KN["amoah_cu_2035"] / 1e3], s=16, color=INK, zorder=3); ax.text(2035.6, KN["amoah_cu_2035"] / 1e3, "Amoah et al.", fontsize=7.5, va="center")
    ax.set_xlim(2025, 2056); ax.set_xticks([2025, 2035, 2045]); ax.set_ylim(0, 2.4); ax.set_ylabel("copper for AI capacity,\nMt per year"); ax.set_xlabel("year"); ax.set_title("Replacement needs no new site"); letter(ax, "a")
    ax = axs[1]; b = Pth[(Pth.kind == "B3") & (Pth.case == "base")]
    for w, col, txt in (("announced_weak", C_WARN, "announced projects only,\nweak response"), ("announced_strong", C_AI, "announced projects only,\nstrong response"), ("replenish_weak", C_ALT, "pipeline replenished,\nweak response")):
        x = b[b.setting == w]; yr = np.floor(x.t.values - 1e-9).astype(int); pa = pd.Series(x.price.values).groupby(yr).mean(); pm = pd.Series(x.price.values).groupby(yr).max()
        hit = pm[pm >= 9.9]
        if len(hit):                                   # the price reaches the ceiling of the model range: stop the line there
            pa = pa.loc[: hit.index[0] - 1]; ax.annotate("", xy=(pa.index[-1] + 1.2, pa.values[-1] * 1.9), xytext=(pa.index[-1], pa.values[-1]), arrowprops=dict(arrowstyle="->", color=col, lw=1.0))
            ax.text(pa.index[-1] + 1.6, pa.values[-1] * 1.45, txt + "\n(leaves the range)", color=col, fontsize=7.5, va="center", ha="left")
        else:
            ax.text(pa.index[-1] + 0.5, pa.values[-1], txt, color=col, fontsize=7.5, va="center", ha="left")
        ax.plot(pa.index, pa.values, color=col)
    ax.axhline(1, color=GREY, lw=0.6, ls=":"); ax.set_yscale("log"); ax.set_yticks([0.3, 0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.3", "0.5", "1", "2", "4", "8"]); ax.set_ylim(0.25, 11); ax.minorticks_off()
    ax.set_xlim(2025, 2062); ax.set_xticks([2025, 2035, 2045]); ax.set_ylabel("real copper price, 2025 = 1"); ax.set_xlabel("year"); ax.set_title("Price depends on supply world"); letter(ax, "b")
    ax = axs[2]; lev = ["reference", "site copper -23.5% (800 V DC -15%, aluminium for 10% of the rest)", "hardware kept one year longer", "secondary copper +20%", "all three"]
    lab = ["no measure", "23.5% less\nsite copper", "hardware kept\none year longer", "20% more\nsecondary copper", "all three"]
    h = 0.38; yy = np.arange(len(lev))[::-1]
    for k, (case, col, nm) in enumerate((("base", C_AI, "Base Case"), ("liftoff", C_WARN, "Lift-Off"))):
        v = [100 * float(E9[(E9.case == case) & (E9.lever == l)].env_gap_share.iloc[0]) for l in lev]
        ax.barh(yy + (0.5 - k) * h, np.maximum(v, 0.5), height=h, color=col, label=nm)
        for i, vv in zip(yy, v):
            ax.text(max(vv, 0.5) + 1.0, i + (0.5 - k) * h, f"{vv:.0f}" + (f"  {nm}" if i == yy.max() else ""), va="center", fontsize=7.5, color=col)
    ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=7.5); ax.set_xlim(0, 84); ax.set_xticks([0, 25, 50]); ax.set_xlabel("unserved AI capacity, % of desired\nGW-years (competing uses protected)")
    ax.set_title("Market-wide lever is larger"); letter(ax, "c")
    fig.tight_layout(w_pad=0.8); save(fig, "fig7_requirement_levers")


def fig_sensitivity():
    M = pd.read_csv("results/E10_morris.csv"); S = pd.read_csv("results/E10_sobol.csv")
    nice = {"cu_H": "copper in hardware", "cu_B": "copper in site", "cu_G": "copper in grid connection", "growth_mult": "AI growth", "life_yr": "hardware life", "retrofit": "retrofit share", "post_g": "growth after 2035",
            "LB_q": "site lead time", "mined_mult": "mined supply", "sec_growth": "secondary growth", "protect": "protected share", "replenish": "pipeline replenishment", "eps_K": "supply elasticity, long run",
            "eps_l": "demand elasticity, long run", "eps_s": "demand elasticity, short run", "eps_chi": "scrap price response", "price_b": "price-curve slope", "rho_max": "scrap ceiling", "demand_scen": "competing demand scenario"}
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.2)); axs = axs.ravel()
    for ax, on, ttl, L in zip(axs[:2], ("envelope gap share", "log copper price 2035"), ("Morris: gap in the bound", "Morris: log price 2035"), "ab"):
        d = M[M.output == on].sort_values("mu_star").tail(9); ax.hlines(range(len(d)), 0, d.mu_star, color=LIGHT, lw=2.5); ax.scatter(d.mu_star, range(len(d)), s=14, color=C_AI, zorder=3)
        ax.set_yticks(range(len(d))); ax.set_yticklabels([nice[p] for p in d.param], fontsize=7); ax.set_xlabel("mean absolute elementary effect"); ax.set_title(ttl); ax.set_xlim(left=0); letter(ax, L)
    for ax, on, ttl, L in zip(axs[2:], ("gap", "price"), ("Sobol: gap in the bound", "Sobol: log price 2035"), "cd"):
        d = S[S.output == on].sort_values("ST"); y = np.arange(len(d))
        ax.errorbar(d.ST, y, xerr=d.ST_conf, fmt="o", ms=3, color=C_AI, elinewidth=0.8, capsize=0); ax.scatter(np.clip(d.S1, 0, None), y, s=14, facecolors="none", edgecolors=C_ENV, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([nice[p] for p in d.param], fontsize=7); ax.set_xlabel("index (filled: total, open: first order)"); ax.set_title(ttl); ax.set_xlim(-0.03, 0.9); letter(ax, L)
    fig.tight_layout(w_pad=1.5, h_pad=1.5); save(fig, "figD1_sensitivity")


def fig_stress():
    E7 = pd.read_csv("results/E7_gallium_stress.csv"); E6 = pd.read_csv("results/E6_equipment.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0]; d = E7[E7.rule == "prorata"]
    for st, col, txt in (("default", C_AI, "refining capacity expands"), ("no capacity expansion", C_ENV, "no expansion"), ("other demand +8%/yr, no expansion", C_WARN, "no expansion,\nother demand +8%/yr")):
        x = d[d.setting == st]; ax.plot(x.ga_kg_per_MW, 100 * x.r2045, color=col, marker="o", ms=2.5); ax.text(6.2, 100 * x.r2045.iloc[-1], txt, color=col, fontsize=7.5, va="center")
    ax.set_xscale("log"); ax.set_xlim(0.002, 90); ax.set_xticks([0.01, 0.1, 1, 5]); ax.set_xticklabels(["0.01", "0.1", "1", "5"]); ax.set_ylim(75, 101.5)
    ax.set_xlabel("gallium per MW IT, kg"); ax.set_ylabel("served AI capacity in 2045,\n% of desired"); ax.set_title("Gallium: capacity, not AI volume, decides"); letter(ax, "a")
    ax = axs[1]; d = E6[E6.case == "liftoff"].copy(); d["loss"] = 100 * d.gap_GWyr / pd.read_csv("results/E2_envelope_frontier.csv").query("case == 'liftoff' and bom == 'central'").desired_GWyr.iloc[0]
    d = d.sort_values("loss"); y = np.arange(len(d)); ax.hlines(y, 0, d.loss, color=LIGHT, lw=2.5)
    noah = d.setting.str.contains("no ordering ahead").values
    ax.scatter(d.loss[~noah], y[~noah], s=14, color=C_AI, zorder=3, label="developers order ahead"); ax.scatter(d.loss[noah], y[noah], s=16, color=C_WARN, marker="D", zorder=3, label="no ordering ahead")
    short = {"cautious expansion, pressure 1.43, no ordering ahead": "cautious plants, high pressure, no ordering ahead", "core steel of data-centre units 4000 kg/MVA": "data-centre units 4,000 kg steel/MVA",
             "no GOES expansion, GOES utilisation 0.95": "no mill expansion, utilisation 0.95", "no GOES mill expansion": "no mill expansion", "default": "central assumptions"}
    nm = lambda s_: short.get(s_, "central assumptions" if s_ == "no ordering ahead" else short.get(s_.replace(", no ordering ahead", ""), s_.replace(", no ordering ahead", "")))      # the marker shows whether developers order ahead
    short["cautious expansion, pressure 1.43"] = "cautious plants, high order pressure"; short["cautious expansion, pressure 1.43, no ordering ahead"] = "cautious plants, high order pressure"
    ax.set_yticks(y); ax.set_yticklabels([nm(s_) for s_ in d.setting], fontsize=7); ax.set_xlabel("unserved AI capacity, % of desired GW-years (Lift-Off)"); ax.set_xlim(-0.15, max(4, d.loss.max() * 1.15))
    ax.set_title("Transformers: ordering ahead decides"); ax.text(0.7, y[~noah][:11].mean(), "developers order ahead", color=C_AI, va="center", fontsize=8); ax.text(d.loss[noah].min() + 0.35, y[noah].min(), "no ordering ahead", color=C_WARN, va="center", fontsize=8); letter(ax, "b")
    fig.tight_layout(w_pad=2.6); save(fig, "figD2_stress")


def fig_demand_cases():
    """Desired capacity of the demand cases, and the Base Case shipments split into replacement and net growth."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from aimat.inputs import load, ai_block
    D = load(); yrs = np.arange(2025, 2046); yq = (yrs - 2025 + 1) * 4 - 1
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.0, 1.15]))
    ax = axs[0]
    for case, nm, col, ls in (("liftoff", "Lift-Off", C_WARN, "-"), ("base", "Base Case", C_AI, "-"), ("headwinds", "Headwinds", GREY, "-"), ("stall", "growth stops in 2030", GREY, ":")):
        ai, _ = ai_block(D, case=case); C = ai["Cstar"][yq]
        ax.plot(yrs, C, color=col, ls=ls); ax.text(2045.4, C[-1] + {"headwinds": 4.0, "stall": -5.0}.get(case, 0.0), nm, color=col, va="center", fontsize=7.5)
    ax.set_xlim(2025, 2054); ax.set_xticks([2025, 2030, 2035, 2040, 2045]); ax.set_ylim(0, None); ax.set_ylabel("desired AI capacity, GW of IT power"); ax.set_xlabel("year")
    ax.set_title("Demand cases"); letter(ax, "a")
    ax = axs[1]; _, aux = ai_block(D, case="base")
    ship = aux["case_nh"][:84].reshape(-1, 4).sum(1); grow = np.minimum(aux["case_nb"][:84].reshape(-1, 4).sum(1), ship); repl = ship - grow
    ax.bar(yrs, repl, color=C_AI, width=0.8); ax.bar(yrs, grow, bottom=repl, color=C_ENV, width=0.8)
    ax.set_ylim(0, ship.max() * 1.27)
    ax.text(2024.5, ship.max() * 1.21, "net growth: new sites and grid connections", color=C_ENV, va="center", fontsize=7.5)
    ax.text(2024.5, ship.max() * 1.11, "replacement: hardware into existing sites", color=C_AI, va="center", fontsize=7.5)
    ax.set_xlim(2024.3, 2045.7); ax.set_xticks([2025, 2030, 2035, 2040, 2045]); ax.set_ylabel("hardware shipped, GW per year"); ax.set_xlabel("year")
    ax.set_title("Shipments in the Base Case"); letter(ax, "b")
    fig.tight_layout(w_pad=1.6); save(fig, "fig1_demand_cases")


def fig_copper_response():
    """The three relations of the copper cycle: price against coverage, and the response of demand and of mine capacity to a doubling of price."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from aimat.cohorts import delay_kernel
    F = pd.read_csv("data/model/cu_forward_sets.csv").pivot(index="param", columns="set", values="value"); H = pd.read_csv("data/model/cu_history.csv").set_index("period").loc[1997:2025]
    weak, strong = F["calibrated"], F["strong"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
    ax = axs[0]; z = np.linspace(0.15, 0.6, 100)
    ax.scatter(13 * 4 * H.stocks_eoy / H.usage, H.price_real2024 / H.price_real2024.loc[2025], s=9, color=GREY, zorder=2)
    ax.plot(13 * z, weak.price_A * z ** (-weak.price_b), color=C_ENV, zorder=3)
    ax.text(2.55, 1.55, "price curve", color=C_ENV, fontsize=7.5); ax.text(5.2, 0.85, "observed,\n1997–2025", color=GREY, fontsize=7.5)
    ax.set_xlabel("stocks, weeks of use"); ax.set_ylabel("real price, 2025 = 1"); ax.set_ylim(0, 2.2); ax.set_title("Price follows stocks"); letter(ax, "a")
    yrs = np.arange(0, 81) / 4.0
    ax = axs[1]
    for p_, nm, col in ((strong, "strong response", C_AI), (weak, "weak response", C_WARN)):
        Pd = 2.0 - (1.0 - 1.0 / p_.tau_d_q) ** np.arange(0, 81)
        y = 100 * (2.0 ** (-p_.eps_s) * Pd ** (-(p_.eps_l - p_.eps_s)) - 1.0)
        ax.plot(yrs, y, color=col); ax.text(20.3, y[-1], nm.replace(" ", "\n"), color=col, va="center", fontsize=7.5)
    ax.axhline(0, color=GREY, lw=0.5, ls=":"); ax.set_xlim(0, 27); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_ylim(-26, 2)
    ax.set_xlabel("years after the price doubles"); ax.set_ylabel("requests of competing uses, %"); ax.set_title("Demand gives way"); letter(ax, "b")
    ax = axs[2]; ker = np.zeros(400)
    for share, tau in ((weak.share_brown, weak.tau_brown_q), (1 - weak.share_brown, weak.tau_green_q)):
        k = delay_kernel(tau, "erlang", 3); ker[: len(k)] += share * k
    W = np.concatenate([[0.0], np.cumsum(ker)])[:81]
    for p_, nm, col in ((strong, "strong response", C_AI), (weak, "weak response", C_WARN)):
        y = 100 * (np.exp(p_.eps_K * np.log(2.0) * W) - 1.0)
        ax.plot(yrs, y, color=col); ax.text(20.3, y[-1], nm.replace(" ", "\n"), color=col, va="center", fontsize=7.5)
    ax.set_xlim(0, 27); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_ylim(0, None)
    ax.set_xlabel("years after the price doubles"); ax.set_ylabel("mine capacity, %"); ax.set_title("Mines follow with a delay"); letter(ax, "c")
    fig.tight_layout(w_pad=1.2); save(fig, "fig4_copper_response")


def fig_geology():
    """Copper mine output that declines faster than the project list, and what it does to AI capacity and to other users."""
    P = pd.read_csv("results/E13_geology_paths.csv"); E = pd.read_csv("results/E13_geology.csv"); Q = pd.read_csv("results/paths.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75)); fig.subplots_adjust(wspace=0.42)
    ax = axs[0]; q = Q[(Q.kind == "B3") & (Q.case == "base") & (Q.setting == "replenish_weak")]
    ra = q.groupby(np.repeat(np.arange(2025, 2046), 4)).mine.mean(); ax.plot(ra.index, ra.values / 1e3, color=C_ALT, ls="--")
    ax.text(2025.5, 34.5, "historical growth\ncontinues", color=C_ALT, ha="left", va="center", fontsize=7.5)
    for d, c, w in ((0.0, C_AI, 1.6), (0.01, C_ENV, 0.9), (0.02, C_ENV, 1.3), (0.03, C_ENV, 1.8)):
        p = P[(P.case == "base") & np.isclose(P.decline, d) & (P.response == "none")]; ax.plot(p.year, p.mine_Mt, color=c, lw=w)
        ax.text(2045.4, p.mine_Mt.iloc[-1], "list" if d == 0 else f"\u2212{100 * d:.0f}%", color=c, va="center", fontsize=7.5)
    ax.set_ylim(0, 37); ax.set_xlim(2024.5, 2048.5); ax.set_xticks([2025, 2035, 2045]); ax.set_ylabel("copper mine output (Mt per year)"); ax.set_title("Mine output"); letter(ax, "a")
    ax = axs[1]; M = E[(E.kind == "market") & (E.case == "base") & (E.eps_target == 0)]
    for r, ls, mk in (("weak", "-", "o"), ("none", "--", "s")):
        m = M[M.response == r]; ax.plot(100 * m.decline, 100 * m.r2045, color=C_AI, ls=ls, marker=mk, ms=3.5); ax.plot(100 * m.decline, 100 * m.others_2045, color=C_ENV, ls=ls, marker=mk, ms=3.5)
        ax.plot([], [], color=GREY, ls=ls, marker=mk, ms=3.5, label=f"{r} price response" if r == "weak" else "no price response")
    ax.text(0.05, 90.5, "AI capacity", color=C_AI, fontsize=8); ax.text(1.55, 71.5, "other users", color=C_ENV, fontsize=8)
    ax.set_ylim(0, 105); ax.set_xlim(-0.15, 3.15); ax.set_xlabel("extra decline (% per year)"); ax.set_ylabel("requests met in 2045 (%)"); ax.set_title("Price allocation"); ax.legend(loc="lower left"); letter(ax, "b")
    ax = axs[2]; B = E[(E.kind == "bound")]
    for pr, c, mk, y in ((1.0, "#6b1a38", "o", 0), (0.99, C_WARN, "s", 0), (0.95, "#c9577f", "^", 0), (0.9, GREY, "v", 0)):
        b = B[(B.case == "base") & (B.protect == pr)]; ax.plot(100 * b.decline, 100 * b.gap_share, color=c, marker=mk, ms=3.5)
        ax.text(3.12, 100 * b.gap_share.iloc[-1] + (1.5 if pr == 1.0 else -1.5 if pr == 0.99 else 0), f"{100 * pr:.0f}%", color=c, va="center", fontsize=8)
    ax.set_ylim(-2, 60); ax.set_xlim(-0.15, 3.6); ax.set_xlabel("extra decline (% per year)"); ax.set_ylabel("AI capacity not built (% of GW-years)"); ax.set_title("Other users protected"); letter(ax, "c")
    save(fig, "fig_geology")


if __name__ == "__main__":
    style()
    for f in (fig_demand_cases, fig_screening, fig_copper_response, fig_envelope, fig_thresholds, fig_cohort_mitigation, fig_history, fig_sensitivity, fig_stress):
        f(); print("saved", f.__name__)
    fig_geology()
