"""Build the monthly analysis dataset from the official CBA files.

Sources (Central Bank of Armenia, old.cba.am statistics pages, downloaded 4 Dec 2026):
  8_policy_rates_eng.xlsx      refinancing (policy) rate decisions
  11_Deposit_rates_eng.xlsx    weighted average rates on new deposits, by maturity, AMD/USD
  12_Lending_rates_eng.xlsx    weighted average rates on new loans, by maturity, AMD/USD
  9_fin_market_eng.xlsx        financial market interest rates by sector (Dec 2009 on)
  core_inflation_CBA_eng.xlsx  CPI and core inflation
"""
import pandas as pd
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data"


def policy_monthly():
    p = pd.read_csv(D / "policy_rate_decisions.csv")
    p["date"] = pd.to_datetime(p.start_date, format="%d.%m.%Y")
    s = p.set_index("date").refi.sort_index()
    assert s.index.is_unique
    days = pd.date_range(s.index.min(), "2026-12-31", freq="D")
    daily = s.reindex(days, method="ffill")
    avg = daily.resample("MS").mean()
    eop = daily.resample("MS").last()
    out = pd.DataFrame({"pol": avg, "pol_eop": eop})
    out.index = out.index.to_period("M")
    return out, p


def load():
    pol, decisions = policy_monthly()
    dep = pd.read_csv(D / "deposit_rates.csv")
    lend = pd.read_csv(D / "lending_rates.csv")
    fm = pd.read_csv(D / "financial_market_rates.csv")
    inf = pd.read_csv(D / "inflation.csv")
    for x in (dep, lend, fm, inf):
        x.index = pd.PeriodIndex(x.pop("ym"), freq="M")
    df = pd.DataFrame(index=pd.period_range("2008-01", "2026-10", freq="M"))
    df = df.join(pol)
    # all-bank averages from files 11 and 12
    df["dep_all_s"] = dep.avgAMD_upto1y
    df["dep_all_l"] = dep.AMD_over1y
    df["dep_usd_s"] = dep.avgUSD_upto1y
    df["dep_usd_l"] = dep.USD_over1y
    df["loan_all_s"] = lend.avgAMD_upto1y
    df["loan_all_l"] = lend.AMD_over1y
    df["loan_usd_s"] = lend.avgUSD_upto1y
    df["loan_usd_l"] = lend.USD_over1y
    # sector detail from file 9
    ren = {
        "dep_s_hh_amd": "dep_hh_s", "dep_l_hh_amd": "dep_hh_l",
        "dep_s_nfc_amd": "dep_nfc_s", "dep_l_nfc_amd": "dep_nfc_l",
        "loan_s_nfc_amd": "loan_nfc_s", "loan_l_nfc_amd": "loan_nfc_l",
        "loan_s_hh_amd": "loan_hh_s", "loan_l_hh_amd": "loan_hh_l",
        "mort_amd": "mort", "cons_amd": "cons",
        "dep_s_hh_fx": "dep_hh_s_fx", "loan_l_nfc_fx": "loan_nfc_l_fx",
        "gov_short": "tbill_raw", "gov_mid": "gov_mid",
    }
    for a, b in ren.items():
        df[b] = fm[a]
    # T-bill yield: primary auctions, a few months have no auction -> fill gaps of up to 2 months linearly
    df["tbill"] = df.tbill_raw.astype(float).interpolate(limit=2, limit_area="inside")
    df["infl"] = inf.cpi_yoy_idx - 100
    df["core"] = inf.core_yoy_idx - 100
    # AMD per USD, monthly average (IMF IFS, via World Bank GEM; Aug-Oct 2026 from the IMF ER dataflow)
    er = pd.read_csv(D / "exchange_rate_amd_usd.csv")
    er.index = pd.PeriodIndex(er.pop("ym"), freq="M")
    df["er"] = er.amd_per_usd
    # US federal funds rate, monthly average (FRED series FEDFUNDS)
    ff = pd.read_csv(D / "fed_funds_rate.csv")
    ff.index = pd.PeriodIndex(ff.pop("ym"), freq="M")
    df["fedfunds"] = ff.fedfunds
    # all-bank AMD deposit rates by maturity bucket (file 11)
    df["dep_amd_91_180"] = dep.AMD_91_180d
    df["dep_amd_181_365"] = dep.AMD_181d_1y
    return df, decisions


LABELS = {
    "pol": "CBA refinancing rate",
    "tbill": "Government T-bill yield (primary market)",
    "dep_hh_s": "Household deposits, up to 1 year",
    "dep_hh_l": "Household deposits, over 1 year",
    "dep_nfc_s": "Company deposits, up to 1 year",
    "dep_nfc_l": "Company deposits, over 1 year",
    "dep_all_s": "All term deposits, up to 1 year",
    "dep_all_l": "All term deposits, over 1 year",
    "loan_nfc_s": "Company loans, up to 1 year",
    "loan_nfc_l": "Company loans, over 1 year",
    "loan_hh_s": "Household loans, up to 1 year",
    "loan_hh_l": "Household loans, over 1 year",
    "mort": "Mortgage loans",
    "cons": "Consumer loans",
    "loan_all_s": "All loans, up to 1 year",
    "loan_all_l": "All loans, over 1 year",
    "dep_usd_s": "USD deposits, up to 1 year (placebo)",
    "loan_usd_s": "USD loans, up to 1 year (placebo)",
    "dep_hh_s_fx": "FX household deposits, up to 1 year (placebo)",
    "loan_nfc_l_fx": "FX company loans, over 1 year (placebo)",
}

if __name__ == "__main__":
    df, dec = load()
    df.to_csv(D / "analysis_dataset_monthly.csv")
    print(df.loc["2009-12":].describe().T[["count", "mean", "min", "max"]].round(2))
