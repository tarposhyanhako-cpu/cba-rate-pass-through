# How Armenian banks pass on CBA rate changes, 2010–2026

This repository measures how much and how fast Armenian banks change their dram (AMD) deposit and loan rates after the Central Bank of Armenia (CBA) changes its refinancing rate. It uses only official CBA monthly data from January 2010 to October 2026, a period with 67 policy rate changes (27 hikes and 40 cuts).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tarposhyanhako-cpu/cba-rate-pass-through/blob/main/paper.ipynb)

## Paper

*Interest rate pass-through and the loan–deposit margin: evidence from Armenia, 2010–2026* (working paper, December 2026).

- `PROTOCOL.md` lists the hypotheses, the smallest effect of interest and the decision rules, written before the final estimates.
- `code/paper.py` produces every estimate in the paper (results in `results/paper/`); `code/paper_figures.py` draws Figures 1 to 4 (`figures/paper_fig*.png`).
- `paper.ipynb` runs everything in Google Colab: click the badge above, then Runtime → Run all.

The paper's estimates control for the exchange rate and use pre-specified tests, so some numbers differ from the first, exploratory results listed under Main results below.

![Household loan rates, deposit rates and the gap between them](figures/gap_households.png)

## Main results

All values are percentage points (pp) of bank rate per 1 pp of policy rate, for 2010–2026 without the 2014–16 rouble crisis months, unless stated otherwise.

- Market rates follow the CBA almost fully. T-bill yields move 0.84 pp per 1 pp within 3 months.
- Deposit rates move little, and mostly in the first month. Household deposits up to 1 year move 0.61 pp in the month of the change, 0.35 pp after 3 months and 0.16 pp after 12 months.
- Loan rates move slowly. Household loans over 1 year reach 50% of their long-run move after 11 months and 90% after 39 months (error-correction model, April 2016 to October 2026).
- Banks pass hikes on to borrowers but not cuts. Within 12 months mortgage rates rise 0.38 pp per 1 pp of hikes, while after cuts the estimate is -0.40 pp (test of equal response, p = 0.00).
- The loan–deposit gap widens after hikes. Twelve months after a 1 pp hike, and the further hikes that usually follow it, household loan rates are 2.86 pp higher and the gap between household loan and deposit rates is 2.66 pp wider (p = 0.00).
- Pass-through to deposits has almost disappeared since 2019. The 12-month value fell from 1.17 in 2010–2018 to 0.02 in 2019–2026, while T-bill yields still move 0.99 pp.

![Response after a 1 pp CBA hike](figures/gap_after_hike.png)

## Data

All data come from the statistics pages of the Central Bank of Armenia (cba.am), read on 4 December 2026:

| File | Content |
|---|---|
| `8_policy_rates_eng.xlsx` | Refinancing rate decisions |
| `9_fin_market_eng.xlsx` | Rates on new loans and deposits by sector (households, companies), T-bill yields |
| `11_Deposit_rates_eng.xlsx` | Rates on new deposits by maturity, AMD and USD |
| `12_Lending_rates_eng.xlsx` | Rates on new loans by maturity, AMD and USD |
| `core_inflation_CBA_eng.xlsx` | CPI and core inflation |
| `exchange_rate_amd_usd.csv` | Dram per US dollar, monthly average: IMF International Financial Statistics via World Bank GEM (series DPANUSSPB) to July 2026, IMF exchange rate dataset for August to October 2026 |

The `data/` folder holds the series used here, as CSV. Bank rates are weighted averages of new business in each month. The policy rate is averaged over the days of each month.

## Method

1. **Cycle comparison.** For each of 7 policy cycles, the change of each rate from the 3 months before the first move to up to 3 months after the last move, divided by the change of the policy rate.
2. **Local projections (LP-IV).** For each month h from 0 to 12, the change of the bank rate from month t-1 to t+h is regressed on the change of the policy rate over the same months, instrumented by the policy change in month t (Jordà 2005, Ramey and Zubairy 2018). Controls are 6 lags of both monthly changes, lagged inflation and its change. Newey-West standard errors, 90% bands.
3. **Error-correction model (ARDL).** Lags chosen by BIC up to 6, Pesaran-Shin-Smith bounds test, long-run pass-through, months to 50% and 90% of the long-run move, and the mean adjustment lag.
4. **Hikes and cuts.** The policy change is split into a positive and a negative part, both in the same local projection.
5. **Loan–deposit gap.** The loan rate, deposit rate and their gap are regressed on hikes and cuts with the same controls, so the gap response equals the loan response minus the deposit response.
6. **Checks.** Results with and without the 2014–16 crisis, 2010–2018 against 2019–2026, end-of-month policy rate, and USD rates as a placebo (they do not respond).

## Limits

Bank rates are averages over new loans and deposits, so a change in the mix of borrowers or maturities moves them even when banks do not change prices. The CBA and banks react to the same news, such as inflation and pressure on the dram, so the estimates are associations after controls, not clean causal effects. The exploratory results do not control for the exchange rate; the paper's estimates (`results/paper/`) do.

## How to run

```
pip install -r requirements.txt
cd code
python analysis.py   # pass-through, lags, cycles, hikes vs cuts
python spread.py     # loan-deposit gap test
python figures.py    # charts in figures/
python paper.py      # all estimates of the paper, results/paper/
python paper_figures.py  # Figures 1-4 of the paper
```

Results are written to `results/` as CSV.

## Repository layout

```
data/      official CBA series (CSV)
code/      prep.py, analysis.py, spread.py, figures.py, paper.py, paper_figures.py
results/   all estimates (CSV)
figures/   charts
```

Author: Hakob Tarposhyan.
