"""Figures for the paper. Reads results/paper/*.csv written by paper.py.

    python paper_figures.py      # writes figures/paper_fig1.png ... paper_fig4.png
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("PAPER_OUT", ROOT / "results" / "paper"))
NAVY, BLUE, GREY, LIGHT = "#051C2C", "#2251FF", "#8A94A0", "#C9D0D8"
CRISIS = ("2014-10", "2016-03")


def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})


def _shade_crisis(ax, idx):
    a, b = pd.Period(CRISIS[0], "M").to_timestamp(), pd.Period(CRISIS[1], "M").to_timestamp()
    ax.axvspan(a, b, color=LIGHT, alpha=0.45, lw=0, zorder=0)


def fig1():
    m = pd.read_csv(RES / "monthly_series.csv")
    t = pd.PeriodIndex(m.month, freq="M").to_timestamp()
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1], hspace=0.12))
    for ax in (a, b):
        _shade_crisis(ax, t)
    a.plot(t, m.pol, color=NAVY, lw=1.8, label="CBA refinancing rate")
    a.plot(t, m.tbill, color=GREY, lw=1.0, ls="--", label="T-bill yield")
    a.plot(t, m.loan_hh_l, color=BLUE, lw=1.4, label="Household loans, over 1 year")
    a.plot(t, m.dep_hh_s, color=BLUE, lw=1.4, ls=":", label="Household deposits, up to 1 year")
    a.set_ylabel("Interest rate (% a year)")
    a.set_title("Loan rates rose with the policy rate in 2021–22; deposit rates hardly moved after 2019")
    a.set_ylim(2, 26)
    a.legend(loc="upper left", ncol=2)
    a.text(pd.Timestamp("2014-11-15"), 2.6, "crisis window\n(excluded)", fontsize=7, va="bottom", color=NAVY)
    b.plot(t, m.gap_hh, color=BLUE, lw=1.4, label="Households")
    b.plot(t, m.gap_nfc, color=NAVY, lw=1.4, ls="--", label="Companies")
    b.set_ylabel("Loan minus deposit\nrate (pp)")
    b.set_ylim(-0.5, 12.5)
    b.legend(loc="upper right", ncol=2)
    b.margins(x=0.01)
    return fig, (a, b)


def _band(ax, h, est, lo, hi, color, ls, label, band=True):
    ax.plot(h, est, color=color, ls=ls, lw=1.5, marker="o", ms=2.5, label=label)
    if band:
        ax.fill_between(h, lo, hi, color=color, alpha=0.12, lw=0)


def fig2():
    pt = pd.read_csv(RES / "passthrough_lp_iv.csv")
    pt = pt[pt.h <= 12]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.2))
    for ax, series, title in ((a, [("tbill", GREY, "--", "T-bill yield"), ("dep_hh_s", BLUE, "-", "Household deposits"),
                                     ("dep_nfc_s", NAVY, ":", "Company deposits")], "Deposits fall back; T-bills near 0.8"),
                              (b, [("loan_hh_l", BLUE, "-", "Household loans"), ("loan_nfc_l", NAVY, ":", "Company loans"),
                                   ("mort", GREY, "--", "Mortgages")], "Loan rates climb slowly")):
        for y, c, ls, lab in series:
            s = pt[pt.y == y]
            _band(ax, s.h, s.est, s.lo, s.hi, c, ls, lab)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.axhline(1, color=GREY, lw=0.6, ls=(0, (1, 2)))
        ax.set_xlabel("Months after the policy change")
        ax.set_title(title)
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.legend(loc="lower left" if ax is a else "upper left")
    a.set_ylabel("Pass-through (pp per 1 pp\nof policy rate)")
    a.set_ylim(-1.0, 1.6)
    return fig, (a, b)


def fig3():
    g = pd.read_csv(RES / "gap_hike_cut.csv")
    g = g[g.pair == "hh"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw=dict(wspace=0.2))
    for ax, kind, title in ((a, "hike", "After a 1 pp hike the gap widens"), (b, "cut", "After a 1 pp cut loan rates do not fall")):
        for meas, c, ls, lab in (("policy", NAVY, "-", "Policy rate"), ("loan", BLUE, "-", "Loan rate"),
                                 ("deposit", BLUE, ":", "Deposit rate"), ("gap", GREY, "--", "Gap")):
            s = g[g.measure == meas]
            _band(ax, s.h, s[kind], s[kind + "_lo"], s[kind + "_hi"], c, ls, lab, band=(meas == "gap"))
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xlabel("Months after the policy change")
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_title(title)
    a.set_ylabel("Change since the month before\nthe policy move (pp)")
    b.legend(loc="lower left", ncol=2)
    return fig, (a, b)


def fig4():
    s = pd.read_csv(RES / "passthrough_subsamples.csv")
    s = s[s.h == 6]
    order = [("tbill", "T-bill yield"), ("dep_hh_s", "Household deposits"), ("dep_nfc_s", "Company deposits"),
             ("loan_hh_l", "Household loans"), ("loan_nfc_l", "Company loans"), ("mort", "Mortgages")]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    y = np.arange(len(order))[::-1]
    for k, (smp, c, mk, off) in enumerate((("2010-2018", GREY, "s", 0.15), ("2019-2026", BLUE, "o", -0.15))):
        r = s[s["sample"] == smp].set_index("y").loc[[o[0] for o in order]]
        ax.errorbar(r.est, y + off, xerr=[r.est - r.lo, r.hi - r.est], fmt=mk, color=c, ms=4, lw=1.2, capsize=0,
                    label=smp.replace("-", "–") + (" (excluding Oct 2014–Mar 2016)" if smp == "2010-2018" else ""))
    ax.axvline(0, color=GREY, lw=0.6)
    ax.axvline(1, color=GREY, lw=0.6, ls=(0, (1, 2)))
    ax.set_yticks(y)
    ax.set_yticklabels([o[1] for o in order])
    ax.set_xlabel("Pass-through after 6 months (pp per 1 pp of policy rate), 90% interval")
    ax.set_title("Since 2019 T-bills follow the policy rate almost fully; household deposits do not move")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax.margins(y=0.08)
    return fig, ax


if __name__ == "__main__":
    _style()
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for i, f in enumerate((fig1, fig2, fig3, fig4), 1):
        fig, axes = f()
        if i < 4:
            for ax, letter in zip(axes, "ab"):
                ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
        fig.savefig(out / f"paper_fig{i}.png")
        plt.close(fig)
