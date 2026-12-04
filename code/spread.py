"""Loan-deposit gap and the hypothesis test.

Hypothesis: after a CBA hike, banks raise loan rates but do not raise deposit rates,
or even lower them, so the gap between loan and deposit rates widens.

Gap pairs (dram rates on new business, CBA data):
  hh  : household loans over 1 year  minus household deposits up to 1 year   (9_fin_market)
  nfc : company loans over 1 year    minus company deposits up to 1 year     (9_fin_market)
  all : all loans over 1 year        minus all term deposits up to 1 year    (11 and 12)

Test: reduced-form local projection with hikes and cuts entered separately,
  y(t+h) - y(t-1) = a + b+ * hike(t) + b- * cut(t) + controls,
for y = loan rate, deposit rate and gap, all three with the same controls (6 lags of the
policy, loan and deposit changes, lagged inflation and its change), so gap = loan - deposit. b+ is the response to a 1 pp hike in month t,
including the further hikes that usually follow. Newey-West errors, 90% bands.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import analysis as A

HERE = A.Path(__file__).resolve().parent
DASH = HERE.parent / "results"
df = A.df
PAIRS = {
    "hh": ("loan_hh_l", "dep_hh_s", "Households"),
    "nfc": ("loan_nfc_l", "dep_nfc_s", "Companies"),
    "all": ("loan_all_l", "dep_all_s", "All banks' new business"),
}
for p, (l, d, _) in PAIRS.items():
    df["gap_" + p] = df[l] - df[d]

SAMPLES = {"excrisis": (A.SAMPLE, A.CRISIS), "full": (A.SAMPLE, None), "recent": (A.RECENT, None)}
H = range(0, 13)


def lp_pair(l, d, sample, exclude, horizons):
    """Same regressors for loan, deposit and gap, so that gap response = loan response - deposit response."""
    out = []
    dp = df["pol"].diff()
    for h in horizons:
        X = pd.DataFrame(index=df.index)
        X["dp_pos"] = dp.clip(lower=0)
        X["dp_neg"] = dp.clip(upper=0)
        for k in range(1, A.L + 1):
            X[f"c_dp{k}"] = dp.shift(k)
            X[f"c_dl{k}"] = df[l].diff().shift(k)
            X[f"c_dd{k}"] = df[d].diff().shift(k)
        X["c_infl"] = df["infl"].shift(1)
        X["c_dinfl"] = df["infl"].diff().shift(1)
        Y = pd.DataFrame({
            "loan": df[l].shift(-h) - df[l].shift(1),
            "deposit": df[d].shift(-h) - df[d].shift(1),
            "policy": df["pol"].shift(-h) - df["pol"].shift(1),
        })
        Y["gap"] = Y.loan - Y.deposit
        Z = pd.concat([Y, X], axis=1).loc[sample[0]:sample[1]]
        if exclude is not None:
            Z = Z.drop(Z.loc[exclude[0]:exclude[1]].index)
        Z = Z.dropna()
        Xc = A.sm.add_constant(Z[X.columns])
        fits = {m: A.sm.OLS(Z[m], Xc).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1}) for m in ["loan", "deposit", "gap", "policy"]}
        for m in ["loan", "deposit", "gap"]:
            f = fits[m]
            bp, sp, bn, sn = f.params["dp_pos"], f.bse["dp_pos"], f.params["dp_neg"], f.bse["dp_neg"]
            out.append(dict(measure=m, h=h, n=int(f.nobs),
                            hike=bp, hike_se=sp, hike_lo=bp - 1.645 * sp, hike_hi=bp + 1.645 * sp,
                            p_hike=2 * (1 - stats.norm.cdf(abs(bp / sp))),
                            p_hike_up=1 - stats.norm.cdf(bp / sp), p_hike_down=stats.norm.cdf(bp / sp),
                            cut=-bn, cut_se=sn, cut_lo=-bn - 1.645 * sn, cut_hi=-bn + 1.645 * sn,
                            p_cut=2 * (1 - stats.norm.cdf(abs(bn / sn))),
                            p_equal=float(f.wald_test("dp_pos = dp_neg", scalar=True).pvalue),
                            policy_after_hike=fits["policy"].params["dp_pos"],
                            policy_after_cut=-fits["policy"].params["dp_neg"]))
    return out


test_rows = []
for p, (l, d, lab) in PAIRS.items():
    for s, (smp, exc) in SAMPLES.items():
        for r in lp_pair(l, d, smp, exc, H):
            test_rows.append(dict(pair=p, pair_label=lab, sample=s, **r))
tests = pd.DataFrame(test_rows)

# monthly gap data
mon = []
for p, (l, d, lab) in PAIRS.items():
    sub = df.loc["2010-01":"2026-10", ["pol", l, d, "gap_" + p]]
    for idx, r in sub.iterrows():
        mon.append(dict(month=str(idx), pair=p, pair_label=lab, policy=r.pol, loan=r[l], deposit=r[d], gap=r["gap_" + p]))
mon = pd.DataFrame(mon)

# cycles
cyc_rows = []
ep = A.episodes(["gap_" + p for p in PAIRS] + [v[0] for v in PAIRS.values()] + [v[1] for v in PAIRS.values()])
for _, e in ep.iterrows():
    kind = "tightening" if e.d_pol > 0 else "easing"
    for p, (l, d, lab) in PAIRS.items():
        cyc_rows.append(dict(episode=e.episode, kind=kind, start=e.start, end=e.end, pair=p, pair_label=lab,
                             policy=e.d_pol, loan=e[l], deposit=e[d], gap=e["gap_" + p]))
cyc = pd.DataFrame(cyc_rows)

CODE = [{"label": n, "value": (HERE / n).read_text(), "type": "code", "lang": "python"}
        for n in ("prep.py", "analysis.py", "spread.py")]
INPUT = {"label": "Input", "value": "Official CBA files 8_policy_rates_eng.xlsx, 9_fin_market_eng.xlsx, 11_Deposit_rates_eng.xlsx, "
         "12_Lending_rates_eng.xlsx, core_inflation_CBA_eng.xlsx (cba.am, read 4 Dec 2026)"}


def clean(v, nd=2):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), nd)
    if isinstance(v, np.integer):
        return int(v)
    return v


def dump(name, frame, nd=2):
    rows = [{k: clean(v, nd) for k, v in r.items()} for r in frame.to_dict("records")]
    pd.DataFrame(rows).to_csv(DASH / f"{name}.csv", index=False)
    print(name, len(rows))


if __name__ == "__main__":
    dump("gap_monthly", mon)
    dump("gap_tests", tests)
    dump("gap_cycles", cyc)
    pd.set_option("display.width", 220)
    show = tests[tests.h.isin([0, 3, 6, 12])]
    for s in ["excrisis", "recent", "full"]:
        print("\n==", s)
        print(show[show["sample"] == s].pivot_table(index=["pair", "h"], columns="measure",
              values=["hike", "p_hike", "cut", "p_cut"]).round(2))
    print(show[(show["sample"] == "excrisis") & (show.pair == "hh")][["measure", "h", "policy_after_hike", "policy_after_cut", "p_hike_up", "p_hike_down", "p_equal", "n"]].round(3))
    print(cyc.round(2).to_string())
