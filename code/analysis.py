"""Pass-through of the CBA policy rate to bank deposit and lending rates, Armenia 2010-2026.

Methods
 1. Episode table: change in bank rates over each policy cycle vs change in the policy rate.
 2. Local projections (Jorda 2005), estimated as LP-IV (cumulative multiplier, Ramey-Zubairy 2018):
      y(t+h) - y(t-1) = a_h + PT_h * [p(t+h) - p(t-1)] + controls + e,
    with p(t+h)-p(t-1) instrumented by the policy change dp(t). PT_h = pass-through after h months
    per 1 pp of realised policy change. Controls: 6 lags of dp and dy, lagged inflation and its change.
    Newey-West (Bartlett) standard errors, bandwidth h+1.
 3. ARDL / error-correction model (Pesaran-Shin-Smith bounds test), lags chosen by BIC (max 6):
    long-run pass-through, speed of adjustment, half-life and mean adjustment lag from dynamic multipliers.
 4. Asymmetry: hikes vs cuts (reduced-form LP with dp+ and dp-).
 5. Stability: sub-samples 2010-2018 vs 2019-2026, rolling 8-year windows.
 6. Placebos: USD/FX rates should not follow the AMD policy rate.
"""
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.ardl import ardl_select_order, ARDL, UECM
from linearmodels.iv import IV2SLS
from pathlib import Path

import prep

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)

df, decisions = prep.load()
SAMPLE = ("2010-01", "2026-10")
H = 24
L = 6

MAIN = ["tbill", "dep_hh_s", "dep_hh_l", "dep_nfc_s", "dep_nfc_l", "dep_all_s", "dep_all_l",
        "loan_nfc_s", "loan_nfc_l", "loan_hh_s", "loan_hh_l", "mort", "cons", "loan_all_s", "loan_all_l"]
PLACEBO = ["dep_usd_s", "loan_usd_s", "dep_hh_s_fx", "loan_nfc_l_fx"]
ALL = MAIN + PLACEBO


# ---------------------------------------------------------------- local projections
def lp_frame(y, h, p="pol", data=None):
    data = df if data is None else data
    d = pd.DataFrame(index=data.index)
    d["lhs"] = data[y].shift(-h) - data[y].shift(1)
    d["cum_p"] = data[p].shift(-h) - data[p].shift(1)
    dp = data[p].diff()
    d["dp"] = dp
    d["dp_pos"] = dp.clip(lower=0)
    d["dp_neg"] = dp.clip(upper=0)
    for k in range(1, L + 1):
        d[f"c_dp{k}"] = dp.shift(k)
        d[f"c_dy{k}"] = data[y].diff().shift(k)
    d["c_infl"] = data["infl"].shift(1)
    d["c_dinfl"] = data["infl"].diff().shift(1)
    return d


def lp_iv(y, sample=SAMPLE, p="pol", exclude=None, horizons=range(H + 1)):
    rows = []
    for h in horizons:
        d = lp_frame(y, h, p).loc[sample[0]:sample[1]]
        if exclude is not None:
            d = d.drop(d.loc[exclude[0]:exclude[1]].index)
        d = d.dropna()
        ctrl = sm.add_constant(d[[c for c in d.columns if c.startswith("c_")]])
        iv = IV2SLS(d.lhs, ctrl, d.cum_p, d.dp).fit(cov_type="kernel", kernel="bartlett", bandwidth=h + 1)
        rf = sm.OLS(d.lhs, pd.concat([ctrl, d.dp], axis=1)).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        fs = sm.OLS(d.cum_p, pd.concat([ctrl, d.dp], axis=1)).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        rows.append(dict(h=h, pt=iv.params["cum_p"], se=iv.std_errors["cum_p"],
                         rf=rf.params["dp"], rf_se=rf.bse["dp"], pol=fs.params["dp"], pol_se=fs.bse["dp"],
                         fs_F=fs.tvalues["dp"] ** 2, n=int(iv.nobs)))
    return pd.DataFrame(rows)


def lp_asym(y, sample=SAMPLE, horizons=(0, 3, 6, 12, 18, 24), exclude=None):
    rows = []
    for h in horizons:
        d = lp_frame(y, h).loc[sample[0]:sample[1]]
        if exclude is not None:
            d = d.drop(d.loc[exclude[0]:exclude[1]].index)
        d = d.dropna()
        ctrl = sm.add_constant(d[[c for c in d.columns if c.startswith("c_")]])
        X = pd.concat([ctrl, d[["dp_pos", "dp_neg"]]], axis=1)
        r = sm.OLS(d.lhs, X).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        rp = sm.OLS(d.cum_p, X).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        w = r.wald_test("dp_pos = dp_neg", scalar=True)
        rows.append(dict(h=h, hike=r.params["dp_pos"], hike_se=r.bse["dp_pos"],
                         cut=r.params["dp_neg"], cut_se=r.bse["dp_neg"], p_equal=float(w.pvalue),
                         pol_hike=rp.params["dp_pos"], pol_cut=rp.params["dp_neg"],
                         pt_hike=r.params["dp_pos"] / rp.params["dp_pos"],
                         pt_cut=r.params["dp_neg"] / rp.params["dp_neg"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ARDL / ECM
def ardl_lr(y, sample=SAMPLE, p="pol", maxlag=6, fixed=None):
    d = df.loc[sample[0]:sample[1], [y, p]].dropna().copy()
    d.index = d.index.to_timestamp()
    if fixed is None:
        sel = ardl_select_order(d[y], maxlag, d[[p]], maxlag, ic="bic", trend="c")
        lags_y = max(sel.model.ar_lags) if sel.model.ar_lags else 0
        dl = sel.model.dl_lags.get(p) if sel.model.dl_lags else None
        lags_x = max(dl) if dl else 0
    else:
        lags_y, lags_x = fixed
    lags_y = max(lags_y, 1)
    mod = ARDL(d[y], lags_y, d[[p]], {p: lags_x}, trend="c")
    res = mod.fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    a = np.array([res.params[f"{y}.L{i}"] for i in range(1, lags_y + 1)])
    b = np.array([res.params[f"{p}.L{i}"] for i in range(0, lags_x + 1)])
    names = [f"{y}.L{i}" for i in range(1, lags_y + 1)] + [f"{p}.L{i}" for i in range(0, lags_x + 1)]
    V = res.cov_params().loc[names, names].values
    sa, sb = a.sum(), b.sum()
    theta = sb / (1 - sa)
    grad = np.r_[np.full(len(a), sb / (1 - sa) ** 2), np.full(len(b), 1 / (1 - sa))]
    theta_se = float(np.sqrt(grad @ V @ grad))
    # dynamic multipliers for a permanent 1 pp step in p at t=0
    T = 121
    resp = np.zeros(T)
    for t in range(T):
        resp[t] = sum(a[j] * resp[t - j - 1] for j in range(len(a)) if t - j - 1 >= 0) + \
                  sum(b[i] for i in range(len(b)) if t - i >= 0)
    share = resp / theta if theta != 0 else np.full(T, np.nan)
    half = next((t for t in range(T) if share[t] >= 0.5), None)
    ninety = next((t for t in range(T) if share[t] >= 0.9), None)
    mal = float(np.sum(1 - share)) if theta > 0 else np.nan
    alpha = sa - 1  # error-correction speed
    hl_gap = float(np.log(0.5) / np.log(1 + alpha)) if -1 < alpha < 0 else np.nan
    # bounds test (case 3: unrestricted constant, no trend)
    try:
        u = UECM(d[y], lags_y, d[[p]], {p: max(lags_x, 1)}, trend="c").fit()
        bt = u.bounds_test(case=3)
        pv = bt.pvalue
        bF, bp_I1 = float(bt.statistic), float(pv["upper"] if hasattr(pv, "__getitem__") else pv)
    except Exception:
        bF, bp_I1 = np.nan, np.nan
    return dict(series=y, lags=f"ARDL({lags_y},{lags_x})", impact=float(b[0]), theta=float(theta),
                theta_se=theta_se, alpha=float(alpha), half_life_gap=hl_gap, months_to_50=half,
                months_to_90=ninety, mal=mal, bounds_F=bF, bounds_p_upper=bp_I1, n=int(res.nobs),
                resp=resp[:37].tolist())


# ---------------------------------------------------------------- episodes
EPISODES = [  # (name, first month of moves, last month of moves)
    ("Tightening 2010-11", "2010-01", "2011-03"),
    ("Easing 2011-14", "2011-09", "2014-08"),
    ("Crisis tightening 2014-15", "2014-12", "2015-02"),
    ("Easing 2015-17", "2015-08", "2017-02"),
    ("Easing 2019-20", "2019-01", "2020-09"),
    ("Tightening 2020-22", "2020-12", "2022-12"),
    ("Easing 2023-25", "2023-06", "2025-12"),
]


def episodes(series):
    rows = []
    for i, (name, a, b) in enumerate(EPISODES):
        a, b = pd.Period(a, "M"), pd.Period(b, "M")
        nxt = pd.Period(EPISODES[i + 1][1], "M") if i + 1 < len(EPISODES) else pd.Period("2026-09", "M")
        pre = slice(a - 3, a - 1)
        post = slice(b + 1, min(b + 3, nxt - 1))
        dpol = df.loc[post, "pol"].mean() - df.loc[pre, "pol"].mean()
        r = dict(episode=name, start=str(a), end=str(b), d_pol=dpol)
        for s in series:
            dy = df.loc[post, s].mean() - df.loc[pre, s].mean()
            r[s] = dy
            r[s + "_ratio"] = dy / dpol
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- run
CRISIS = ("2014-10", "2016-03")   # Dec 2014 rouble/dram shock and its unwinding
POST = ("2016-04", "2026-10")
RECENT = ("2019-01", "2026-10")

if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    ALLS = MAIN + PLACEBO
    # 1. LP-IV: full sample, excluding crisis, recent
    lp_full = pd.concat({s: lp_iv(s).set_index("h") for s in ALLS}, names=["series", "h"])
    lp_xc = pd.concat({s: lp_iv(s, exclude=CRISIS).set_index("h") for s in ALLS}, names=["series", "h"])
    lp_rec = pd.concat({s: lp_iv(s, sample=RECENT, horizons=range(0, 19)).set_index("h") for s in ALLS}, names=["series", "h"])
    lp_early = pd.concat({s: lp_iv(s, sample=("2010-01", "2018-12"), horizons=range(0, 19)).set_index("h") for s in ALLS}, names=["series", "h"])
    lp_eop = pd.concat({s: lp_iv(s, p="pol_eop", horizons=[0, 3, 6, 12, 24]).set_index("h") for s in ALLS}, names=["series", "h"])
    for nm, t in [("lp_full", lp_full), ("lp_excrisis", lp_xc), ("lp_2019_2026", lp_rec), ("lp_2010_2018", lp_early), ("lp_eop", lp_eop)]:
        t.to_csv(OUT / f"{nm}.csv")

    # 2. ARDL: full sample and post-crisis
    ard_full = pd.DataFrame([ardl_lr(s) for s in ALLS]).set_index("series")
    ard_post = pd.DataFrame([ardl_lr(s, sample=POST) for s in ALLS]).set_index("series")
    ard_full.drop(columns="resp").to_csv(OUT / "ardl_full.csv")
    ard_post.drop(columns="resp").to_csv(OUT / "ardl_post2016.csv")
    pd.DataFrame({s: ard_full.loc[s, "resp"] for s in ALLS}).to_csv(OUT / "ardl_dm_full.csv", index_label="month")
    pd.DataFrame({s: ard_post.loc[s, "resp"] for s in ALLS}).to_csv(OUT / "ardl_dm_post2016.csv", index_label="month")

    # 3. Episodes
    ep = episodes(ALLS)
    ep.to_csv(OUT / "episodes.csv", index=False)

    # 4. Asymmetry: full and excluding crisis
    asym = pd.concat({s: lp_asym(s).set_index("h") for s in ALLS}, names=["series", "h"])
    asym_xc = pd.concat({s: lp_asym(s, exclude=CRISIS).set_index("h") for s in ALLS}, names=["series", "h"])
    asym.to_csv(OUT / "asymmetry_full.csv"); asym_xc.to_csv(OUT / "asymmetry_excrisis.csv")

    # 5. Rolling 8-year windows, 6- and 12-month pass-through
    ends = pd.period_range("2017-12", "2026-10", freq="M")[::3]
    roll = []
    for s in ["tbill", "dep_hh_s", "dep_hh_l", "dep_all_s", "loan_nfc_s", "loan_nfc_l", "loan_hh_l", "mort", "cons", "loan_all_l"]:
        for e in ends:
            r = lp_iv(s, sample=(str(e - 95), str(e)), horizons=[6, 12]).set_index("h")
            roll.append(dict(series=s, end=str(e), pt6=r.loc[6, "pt"], se6=r.loc[6, "se"], pt12=r.loc[12, "pt"], se12=r.loc[12, "se"]))
    roll = pd.DataFrame(roll); roll.to_csv(OUT / "rolling.csv", index=False)

    H_SHOW = [0, 1, 3, 6, 12, 18, 24]
    print("== LP-IV full =="); print(lp_full.loc[(slice(None), H_SHOW), "pt"].unstack().round(2))
    print(lp_full.loc[(slice(None), [3, 6, 12, 24]), "se"].unstack().round(2))
    print("== LP-IV ex-crisis =="); print(lp_xc.loc[(slice(None), H_SHOW), "pt"].unstack().round(2))
    print(lp_xc.loc[(slice(None), [3, 6, 12, 24]), "se"].unstack().round(2))
    print("== LP-IV 2019-2026 =="); print(lp_rec.loc[(slice(None), [0, 3, 6, 12, 18]), ["pt", "se", "fs_F"]].unstack().round(2))
    print("== LP-IV 2010-2018 =="); print(lp_early.loc[(slice(None), [0, 3, 6, 12, 18]), ["pt", "se", "fs_F"]].unstack().round(2))
    print("== LP-IV eop =="); print(lp_eop.pt.unstack().round(2))
    print("== first stage F full =="); print(lp_full.loc[("dep_hh_s", slice(None)), "fs_F"].round(1).values)
    print("== first stage F excrisis =="); print(lp_xc.loc[("dep_hh_s", slice(None)), "fs_F"].round(1).values)
    print("== policy response to 1pp move (full) =="); print(lp_full.loc["dep_hh_s", "pol"].round(2).values)
    cols = ["lags", "impact", "theta", "theta_se", "alpha", "half_life_gap", "months_to_50", "months_to_90", "mal", "bounds_F", "bounds_p_upper", "n"]
    print("== ARDL full =="); print(ard_full[cols].round(2))
    print("== ARDL post-2016 =="); print(ard_post[cols].round(2))
    print("== Episodes =="); print(ep.drop(columns=[c for c in ep.columns if c.endswith("_ratio")]).round(2).T)
    print(ep[["episode"] + [c for c in ep.columns if c.endswith("_ratio")]].round(2).T)
    print("== Asym ex-crisis =="); print(asym_xc.loc[(slice(None), [3, 6, 12, 18]), ["hike", "hike_se", "cut", "cut_se", "p_equal", "pt_hike", "pt_cut"]].round(2))
