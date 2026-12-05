"""Estimates for the paper
"Interest rate pass-through and the loan-deposit margin: evidence from Armenia, 2010-2026".

The tests are pre-specified in PROTOCOL.md. Run from the code/ folder:
    python paper.py
Results are written to results/paper/ (or to the folder in the PAPER_OUT environment variable).
"""
import os
import sys
import json
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from linearmodels.iv import IV2SLS
from statsmodels.tsa.ardl import ardl_select_order, ARDL, UECM

import prep

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("PAPER_OUT", ROOT / "results" / "paper"))
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ data
df, decisions = prep.load()
df["dler"] = 100 * np.log(df["er"]).diff()          # monthly % change in AMD per USD (+ = dram depreciation)
PAIRS = {"hh": ("loan_hh_l", "dep_hh_s", "Households"),
         "nfc": ("loan_nfc_l", "dep_nfc_s", "Companies"),
         "all": ("loan_all_l", "dep_all_s", "All new business")}
for k, (l, d, _) in PAIRS.items():
    df["gap_" + k] = df[l] - df[d]
df["d_tb_hh"] = df["tbill"] - df["dep_hh_s"]          # H1
df["d_nfc_hh"] = df["dep_nfc_s"] - df["dep_hh_s"]     # H5a
df["gap_hh_nfc"] = df["gap_hh"] - df["gap_nfc"]       # H5b

SAMPLE = ("2010-01", "2026-10")
CRISIS = ("2014-10", "2016-03")
EARLY = ("2010-01", "2018-12")
RECENT = ("2019-01", "2026-10")
SESOI = 0.20
Z90 = stats.norm.ppf(0.95)
MAIN = dict(sample=SAMPLE, exclude=[CRISIS], fx=True, lags=6, p="pol")


def spec(**kw):
    s = dict(MAIN)
    s.update(kw)
    return s


# ------------------------------------------------------------------ local projections
def design(ys, h, sp, ctrl, asym=False):
    """Cumulative-change outcomes y(t+h)-y(t-1) and regressors for horizon h."""
    p, L = sp["p"], sp["lags"]
    dp = df[p].diff()
    X = pd.DataFrame(index=df.index)
    if asym:
        X["dp_pos"] = dp.clip(lower=0)
        X["dp_neg"] = dp.clip(upper=0)
    else:
        X["dp"] = dp
    for k in range(1, L + 1):
        X[f"c_dp{k}"] = dp.shift(k)
        for s in ctrl:
            X[f"c_d_{s}_{k}"] = df[s].diff().shift(k)
        if sp["fx"]:
            X[f"c_fx{k}"] = df["dler"].shift(k)
    X["c_infl"] = df["infl"].shift(1)
    X["c_dinfl"] = df["infl"].diff().shift(1)
    Y = pd.DataFrame({"y_" + y: df[y].shift(-h) - df[y].shift(1) for y in ys})
    Y["cum_p"] = df[p].shift(-h) - df[p].shift(1)
    Z = pd.concat([Y, X], axis=1).loc[sp["sample"][0]:sp["sample"][1]]
    for a, b in sp["exclude"]:
        Z = Z.drop(Z.loc[a:b].index)
    return Z.dropna(), list(X.columns)


def lp_iv(y, h, sp=MAIN, ctrl=None):
    """Pass-through after h months per 1 pp of realised policy change (LP-IV, Ramey-Zubairy cumulative form)."""
    Z, xc = design([y], h, sp, ctrl or [y])
    C = sm.add_constant(Z[[c for c in xc if c.startswith("c_")]])
    iv = IV2SLS(Z["y_" + y], C, Z["cum_p"], Z["dp"]).fit(cov_type="kernel", kernel="bartlett", bandwidth=h + 1)
    fs = sm.OLS(Z["cum_p"], pd.concat([C, Z["dp"]], axis=1)).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
    b, se = float(iv.params["cum_p"]), float(iv.std_errors["cum_p"])
    return dict(y=y, h=h, est=b, se=se, lo=b - Z90 * se, hi=b + Z90 * se,
                p_two=float(2 * stats.norm.sf(abs(b / se))), p_up=float(stats.norm.sf(b / se)),
                fs_F=float(fs.tvalues["dp"] ** 2), n=int(iv.nobs))


def lp_asym(ys, h, sp=MAIN, ctrl=None):
    """Reduced-form responses to a 1 pp hike and a 1 pp cut in month t (same regressors for every outcome)."""
    Z, xc = design(ys, h, sp, ctrl or ys, asym=True)
    C = sm.add_constant(Z[xc])
    rows = []
    for y in ["y_" + s for s in ys] + ["cum_p"]:
        f = sm.OLS(Z[y], C).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        bp, bn = float(f.params["dp_pos"]), float(f.params["dp_neg"])
        sp_, sn = float(f.bse["dp_pos"]), float(f.bse["dp_neg"])
        V = f.cov_params()
        net = bp - bn                                    # hike response + cut response; 0 if symmetric
        net_se = float(np.sqrt(V.loc["dp_pos", "dp_pos"] + V.loc["dp_neg", "dp_neg"] - 2 * V.loc["dp_pos", "dp_neg"]))
        rows.append(dict(y=y[2:] if y.startswith("y_") else "policy", h=h, n=int(f.nobs),
                         hike=bp, hike_se=sp_, hike_lo=bp - Z90 * sp_, hike_hi=bp + Z90 * sp_,
                         p_hike_up=float(stats.norm.sf(bp / sp_)), p_hike_two=float(2 * stats.norm.sf(abs(bp / sp_))),
                         cut=-bn, cut_se=sn, cut_lo=-bn - Z90 * sn, cut_hi=-bn + Z90 * sn,
                         p_cut_two=float(2 * stats.norm.sf(abs(bn / sn))),
                         net=net, net_se=net_se, p_net_up=float(stats.norm.sf(net / net_se))))
    return rows


# ------------------------------------------------------------------ break test (Andrews 1993)
def qlr_null(trim=0.15, reps=20000, grid=2000, seed=1):
    """Simulated asymptotic null distribution of sup-Wald for one restriction."""
    rng = np.random.default_rng(seed)
    t = np.arange(1, grid + 1) / grid
    keep = (t >= trim) & (t <= 1 - trim)
    out = np.empty(reps)
    for i in range(0, reps, 1000):
        W = np.cumsum(rng.standard_normal((1000, grid)), axis=1) / np.sqrt(grid)
        B = W - t * W[:, -1:]
        out[i:i + 1000] = (B[:, keep] ** 2 / (t[keep] * (1 - t[keep]))).max(axis=1)
    return out


QLR_NULL = qlr_null()


def qlr(y, h, sp=MAIN, ctrl=None, trim=0.15):
    Z, xc = design([y], h, sp, ctrl or [y])
    base = sm.add_constant(Z[xc])
    T = len(Z)
    path = []
    for i in range(int(np.floor(trim * T)), int(np.ceil((1 - trim) * T))):
        D = (np.arange(T) >= i).astype(float)
        X = base.copy()
        X["D"] = D
        X["dpD"] = Z["dp"].values * D
        f = sm.OLS(Z["y_" + y], X).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        path.append(dict(y=y, h=h, date=str(Z.index[i]), wald=float((f.params["dpD"] / f.bse["dpD"]) ** 2),
                         pre=float(f.params["dp"]), post=float(f.params["dp"] + f.params["dpD"]),
                         change=float(f.params["dpD"]), change_se=float(f.bse["dpD"])))
    path = pd.DataFrame(path)
    top = path.loc[path.wald.idxmax()].to_dict()
    top["p"] = float((QLR_NULL >= top["wald"]).mean())
    top["n"] = T
    return top, path


QLR_CRIT = {a: float(np.quantile(QLR_NULL, 1 - a)) for a in (0.10, 0.05, 0.01)}


# ------------------------------------------------------------------ ARDL / error correction
def ardl_lr(y, sample=("2016-04", "2026-10"), p="pol", maxlag=6):
    d = df.loc[sample[0]:sample[1], [y, p]].dropna().copy()
    d.index = d.index.to_timestamp()
    sel = ardl_select_order(d[y], maxlag, d[[p]], maxlag, ic="bic", trend="c")
    ly = max(max(sel.model.ar_lags) if sel.model.ar_lags else 0, 1)
    dl = sel.model.dl_lags.get(p) if sel.model.dl_lags else None
    lx = max(dl) if dl else 0
    res = ARDL(d[y], ly, d[[p]], {p: lx}, trend="c").fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    a = np.array([res.params[f"{y}.L{i}"] for i in range(1, ly + 1)])
    b = np.array([res.params[f"{p}.L{i}"] for i in range(0, lx + 1)])
    names = [f"{y}.L{i}" for i in range(1, ly + 1)] + [f"{p}.L{i}" for i in range(0, lx + 1)]
    V = res.cov_params().loc[names, names].values
    sa, sb = a.sum(), b.sum()
    theta = sb / (1 - sa)
    g = np.r_[np.full(len(a), sb / (1 - sa) ** 2), np.full(len(b), 1 / (1 - sa))]
    resp = np.zeros(121)
    for t in range(121):
        resp[t] = sum(a[j] * resp[t - j - 1] for j in range(len(a)) if t - j - 1 >= 0) + sum(b[i] for i in range(len(b)) if t - i >= 0)
    share = resp / theta
    u = UECM(d[y], ly, d[[p]], {p: max(lx, 1)}, trend="c").fit()
    bt = u.bounds_test(case=3)
    return dict(y=y, model=f"ARDL({ly},{lx})", impact=float(b[0]), long_run=float(theta),
                long_run_se=float(np.sqrt(g @ V @ g)), ec_speed=float(sa - 1),
                months_to_50=next((t for t in range(121) if share[t] >= 0.5), None),
                months_to_90=next((t for t in range(121) if share[t] >= 0.9), None),
                bounds_F=float(bt.statistic), bounds_p=float(bt.pvalue["upper"]), n=int(res.nobs))


# ------------------------------------------------------------------ cycles
EPISODES = [("Tightening 2010-11", "2010-01", "2011-03"), ("Easing 2011-14", "2011-09", "2014-08"),
            ("Crisis tightening 2014-15", "2014-12", "2015-02"), ("Easing 2015-17", "2015-08", "2017-02"),
            ("Easing 2019-20", "2019-01", "2020-09"), ("Tightening 2020-22", "2020-12", "2022-12"),
            ("Easing 2023-25", "2023-06", "2025-12")]


def cycles(series):
    rows = []
    for i, (name, a, b) in enumerate(EPISODES):
        a, b = pd.Period(a, "M"), pd.Period(b, "M")
        nxt = pd.Period(EPISODES[i + 1][1], "M") if i + 1 < len(EPISODES) else pd.Period("2026-11", "M")
        pre, post = slice(a - 3, a - 1), slice(b + 1, min(b + 3, nxt - 1))
        r = dict(cycle=name, first=str(a), last=str(b), policy=df.loc[post, "pol"].mean() - df.loc[pre, "pol"].mean())
        for s in series:
            r[s] = df.loc[post, s].mean() - df.loc[pre, s].mean()
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ helpers
def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def verdict(est, lo, hi, p_adj, kind):
    if kind == "placebo":
        if lo > -SESOI and hi < SESOI:
            return "no meaningful effect"
        return "effect" if p_adj < 0.05 else "inconclusive"
    if p_adj < 0.05 and est > 0:
        return "supported" if est >= SESOI else "supported, small"
    if hi < 0:
        return "refuted"
    return "inconclusive"


if __name__ == "__main__":
    res = {}

    # Table 1: descriptive statistics
    show = ["pol", "tbill", "dep_hh_s", "dep_nfc_s", "loan_hh_l", "loan_nfc_l", "mort", "gap_hh", "gap_nfc",
            "dep_usd_s", "loan_usd_s", "infl", "er"]
    s = df.loc[SAMPLE[0]:SAMPLE[1], show]
    desc = pd.DataFrame({"mean": s.mean(), "sd": s.std(), "min": s.min(), "max": s.max(), "n": s.count()})
    desc.to_csv(OUT / "table1_descriptive.csv")
    dec = decisions.copy()
    dec["date"] = pd.to_datetime(dec.start_date, format="%d.%m.%Y")
    dec = dec.sort_values("date")
    dec["chg"] = dec.refi.diff()
    dec = dec[(dec.date >= "2010-01-01") & (dec.date <= "2026-10-31") & (dec.chg != 0)]
    res["policy_changes"] = dict(total=int(len(dec)), hikes=int((dec.chg > 0).sum()), cuts=int((dec.chg < 0).sum()),
                                 min_rate=float(df.loc[SAMPLE[0]:SAMPLE[1], "pol"].min()),
                                 max_rate=float(df.loc[SAMPLE[0]:SAMPLE[1], "pol"].max()))
    df.loc[SAMPLE[0]:SAMPLE[1], ["pol", "tbill", "dep_hh_s", "dep_nfc_s", "loan_hh_l", "loan_nfc_l", "gap_hh", "gap_nfc", "er"]] \
        .round(3).to_csv(OUT / "monthly_series.csv", index_label="month")

    # Pass-through paths (main specification)
    PT = ["tbill", "dep_hh_s", "dep_nfc_s", "dep_all_s", "loan_hh_l", "loan_nfc_l", "loan_all_l", "mort", "dep_usd_s", "loan_usd_s"]
    pt = pd.DataFrame([lp_iv(y, h) for y in PT for h in range(25)])
    pt.to_csv(OUT / "passthrough_lp_iv.csv", index=False)
    pt_nofx = pd.DataFrame([lp_iv(y, h, spec(fx=False)) for y in PT for h in (0, 3, 6, 12, 24)])
    pt_nofx.to_csv(OUT / "passthrough_lp_iv_nofx.csv", index=False)
    sub = []
    for y in ["tbill", "dep_hh_s", "dep_nfc_s", "loan_hh_l", "loan_nfc_l", "mort"]:
        for nm, sp in [("2010-2018", spec(sample=EARLY)), ("2019-2026", spec(sample=RECENT, exclude=[]))]:
            for h in (3, 6, 12):
                r = lp_iv(y, h, sp)
                sub.append(dict(y=y, sample=nm, h=h, est=r["est"], lo=r["lo"], hi=r["hi"], F=r["fs_F"]))
    pd.DataFrame(sub).to_csv(OUT / "passthrough_subsamples.csv", index=False)

    # Long run and speed
    ard = pd.DataFrame([ardl_lr(y) for y in ["tbill", "dep_hh_s", "dep_nfc_s", "loan_hh_l", "loan_nfc_l", "mort"]])
    ard.to_csv(OUT / "ardl_2016_2026.csv", index=False)

    # Hikes, cuts and the loan-deposit gap (main specification), h = 0..24
    gap = []
    for k, (l, d, lab) in PAIRS.items():
        for h in range(25):
            for r in lp_asym([l, d, "gap_" + k], h, ctrl=[l, d]):
                r["pair"] = k
                r["measure"] = {l: "loan", d: "deposit", "gap_" + k: "gap", "policy": "policy"}[r["y"]]
                gap.append(r)
    gap = pd.DataFrame(gap)
    gap.to_csv(OUT / "gap_hike_cut.csv", index=False)

    # Robustness grid for the gap (h = 6, 12)
    GRID = {"main": MAIN, "no_fx": spec(fx=False), "with_crisis": spec(exclude=[]),
            "without_2022": spec(exclude=[CRISIS, ("2022-01", "2022-12")]), "eop_policy": spec(p="pol_eop"),
            "lags_3": spec(lags=3), "lags_12": spec(lags=12),
            "2010_2018": spec(sample=EARLY), "2019_2026": spec(sample=RECENT, exclude=[])}
    rob = []
    for name, sp in GRID.items():
        for k in ("hh", "nfc"):
            l, d, _ = PAIRS[k]
            for h in (6, 12):
                for r in lp_asym([l, d, "gap_" + k], h, sp, ctrl=[l, d]):
                    r.update(spec_name=name, pair=k)
                    rob.append(r)
    rob = pd.DataFrame(rob)
    rob.to_csv(OUT / "gap_robustness.csv", index=False)

    # Break tests
    BT = [("dep_hh_s", 6, None), ("dep_nfc_s", 6, None), ("tbill", 6, None), ("loan_hh_l", 12, None),
          ("gap_hh", 12, ["loan_hh_l", "dep_hh_s"]), ("gap_nfc", 12, ["loan_nfc_l", "dep_nfc_s"])]
    tops, paths = [], []
    for y, h, c in BT:
        t, pth = qlr(y, h, ctrl=c)
        tops.append(t)
        paths.append(pth)
    pd.DataFrame(tops).to_csv(OUT / "break_tests.csv", index=False)
    pd.concat(paths).to_csv(OUT / "break_paths.csv", index=False)
    res["qlr_critical_values"] = QLR_CRIT

    # Cycles
    cyc = cycles(["tbill", "dep_hh_s", "loan_hh_l", "gap_hh", "dep_nfc_s", "loan_nfc_l", "gap_nfc"])
    cyc.to_csv(OUT / "cycles.csv", index=False)

    # Verdict table
    def asym_at(y_list, ctrl, h, sp, measure_y):
        return next(r for r in lp_asym(y_list, h, sp, ctrl) if r["y"] == measure_y)

    def hyp(hid, family, kind, sp):
        if hid == "H1":
            r = lp_iv("d_tb_hh", 12, sp, ctrl=["tbill", "dep_hh_s"]); return r["est"], r["se"], r["p_up"]
        if hid in ("H2a", "H2b"):
            k = "hh" if hid == "H2a" else "nfc"; l, d, _ = PAIRS[k]
            r = asym_at([l, d, "gap_" + k], [l, d], 12, sp, "gap_" + k); return r["hike"], r["hike_se"], r["p_hike_up"]
        if hid in ("H3a", "H3b"):
            k = "hh" if hid == "H3a" else "nfc"; l, d, _ = PAIRS[k]
            r = asym_at([l, d], [l, d], 12, sp, l); return r["net"], r["net_se"], r["p_net_up"]
        if hid == "H5a":
            r = lp_iv("d_nfc_hh", 12, sp, ctrl=["dep_nfc_s", "dep_hh_s"]); return r["est"], r["se"], r["p_up"]
        if hid == "H5b":
            r = asym_at(["gap_hh_nfc"], ["gap_hh", "gap_nfc"], 12, sp, "gap_hh_nfc"); return r["hike"], r["hike_se"], r["p_hike_up"]
        if hid in ("P1", "P2"):
            r = lp_iv("dep_usd_s" if hid == "P1" else "loan_usd_s", 12, sp); return r["est"], r["se"], r["p_two"]

    HYP = [("H1", "Pricing"), ("H2a", "Pricing"), ("H2b", "Pricing"), ("H3a", "Pricing"), ("H3b", "Pricing"),
           ("H5a", "Mechanism"), ("H5b", "Mechanism"), ("P1", "Placebo"), ("P2", "Placebo")]
    vt = []
    for hid, fam in HYP:
        est, se, p = hyp(hid, fam, None, MAIN)
        e1, s1, _ = hyp(hid, fam, None, spec(sample=EARLY))
        e2, s2, _ = hyp(hid, fam, None, spec(sample=RECENT, exclude=[]))
        vt.append(dict(id=hid, family=fam, est=est, se=se, lo=est - Z90 * se, hi=est + Z90 * se, p=p, mde=2.8 * se,
                       early=e1, early_lo=e1 - Z90 * s1, early_hi=e1 + Z90 * s1,
                       recent=e2, recent_lo=e2 - Z90 * s2, recent_hi=e2 + Z90 * s2))
    bt = pd.DataFrame(tops).set_index("y")
    for hid, y in (("H4a", "dep_hh_s"), ("H4b", "gap_hh")):
        r = bt.loc[y]
        vt.append(dict(id=hid, family="Stability", est=r.change, se=r.change_se, lo=r.change - Z90 * r.change_se,
                       hi=r.change + Z90 * r.change_se, p=r.p, mde=2.8 * r.change_se, break_date=r.date,
                       pre=r.pre, post=r.post, wald=r.wald))
    vt = pd.DataFrame(vt)
    vt["p_holm"] = np.nan
    for fam, g in vt.groupby("family"):
        vt.loc[g.index, "p_holm"] = holm(g.p.values)
    verd = []
    for _, r in vt.iterrows():
        if r.family == "Placebo":
            verd.append(verdict(r.est, r.lo, r.hi, r.p_holm, "placebo"))
        elif r.id == "H4a":
            verd.append("supported" if (r.p_holm < 0.05 and r.est < 0 and abs(r.est) >= SESOI) else
                        ("supported, small" if (r.p_holm < 0.05 and r.est < 0) else "inconclusive"))
        elif r.id == "H4b":
            verd.append("supported" if r.p_holm < 0.05 else "inconclusive")
        else:
            verd.append(verdict(r.est, r.lo, r.hi, r.p_holm, "signed"))
    vt["verdict"] = verd

    def rep(r, which):
        if pd.isna(r.get(which)):
            return "n/a"
        lo, hi = r[which + "_lo"], r[which + "_hi"]
        if r.family == "Placebo":
            return "yes" if (lo > -SESOI and hi < SESOI) else "no"
        return "yes" if (r[which] > 0 and lo > 0) else "no"
    vt["replicates_2010_2018"] = [rep(r, "early") for _, r in vt.iterrows()]
    vt["replicates_2019_2026"] = [rep(r, "recent") for _, r in vt.iterrows()]
    vt.to_csv(OUT / "verdicts.csv", index=False)

    res["sesoi"] = SESOI
    res["n_main"] = int(design(["dep_hh_s"], 12, MAIN, ["dep_hh_s"])[0].shape[0])
    (OUT / "results.json").write_text(json.dumps(res, indent=2))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(res, indent=1))
    print(desc.round(2))
    print(pt[pt.h.isin([0, 3, 6, 12, 24])].pivot(index="y", columns="h", values="est").round(2))
    print(pt[pt.h.isin([0, 3, 6, 12, 24])].pivot(index="y", columns="h", values="se").round(2))
    print("first-stage F range", pt.fs_F.min().round(1), pt.fs_F.max().round(1))
    print(pt_nofx.pivot(index="y", columns="h", values="est").round(2))
    print(ard.round(2).to_string())
    g = gap[gap.h.isin([0, 3, 6, 12, 18, 24])]
    print(g.pivot_table(index=["pair", "h"], columns="measure", values=["hike", "cut"]).round(2))
    print(g[g.measure == "gap"][["pair", "h", "hike", "hike_lo", "hike_hi", "p_hike_up", "cut", "cut_lo", "cut_hi", "n"]].round(3).to_string())
    print(rob[rob.y.str.startswith("gap")][["spec_name", "pair", "h", "hike", "hike_lo", "hike_hi", "cut", "n"]].round(2).to_string())
    print(pd.DataFrame(tops).round(3).to_string())
    print(cyc.round(2).to_string())
    print(vt.drop(columns=[c for c in vt.columns if c.endswith(("_lo", "_hi"))]).round(3).to_string())
