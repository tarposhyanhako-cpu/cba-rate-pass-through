# Pre-specified tests for the paper

Written on 5 December 2026, before the estimates in `results/paper/` were run.
The baseline pass-through, hike/cut and loan–deposit gap estimates in `results/` were first seen in the exploratory analysis of 4 December 2026. The tests below re-test them with new controls and add tests that were not run before (exchange-rate controls, a structural-break test, the mechanism test and the placebo equivalence test).

## Question

How much and how fast do Armenian banks pass changes in the CBA refinancing rate to dram loan and deposit rates, and does the gap between loan and deposit rates widen after policy hikes?

## Data and sample

Monthly CBA series, January 2010 to October 2026. Main sample excludes the October 2014 to March 2016 crisis window. Exchange rate: AMD per USD, monthly average (IMF International Financial Statistics, via World Bank GEM and the IMF ER dataflow).

## Models

- **Pass-through (LP-IV):** y(t+h) − y(t−1) on p(t+h) − p(t−1), instrumented by dp(t). Controls: 6 lags of dp and dy, lagged inflation and its change, 6 lags of the monthly % change in AMD/USD. Newey–West (Bartlett) errors, bandwidth h+1.
- **Hikes and cuts (reduced-form LP):** y(t+h) − y(t−1) on dp⁺(t) and dp⁻(t), same controls (6 lags of loan and deposit changes for gap pairs). Gap = loan − deposit, so the gap response equals the loan response minus the deposit response.
- **Break test:** sup-Wald (Andrews 1993) test for a change in the response coefficient to dp(t), 15% trimming, HAC errors; p-values from the simulated asymptotic distribution.
- **Long run and speed:** ARDL/error-correction model, April 2016 to October 2026.

## Hypotheses (h = 12 months unless stated)

| Id | Family | Claim | Predicted sign | Test term |
|---|---|---|---|---|
| H1 | Pricing | Household deposit rates pass through less than T-bill yields | T-bill minus deposit > 0 | LP-IV on the difference |
| H2a | Pricing | Household loan–deposit gap widens after a hike | > 0 | dp⁺ on gap_hh |
| H2b | Pricing | Company loan–deposit gap widens after a hike | > 0 | dp⁺ on gap_nfc |
| H3a | Pricing | Household loan rates respond more to hikes than to cuts | b⁺ − b⁻ > 0 | dp⁺ = dp⁻ |
| H3b | Pricing | Company loan rates respond more to hikes than to cuts | b⁺ − b⁻ > 0 | dp⁺ = dp⁻ |
| H4a | Stability | Household deposit pass-through has a break, lower after it | break, lower after | sup-Wald, h = 6 |
| H4b | Stability | Household gap response has a break | break | sup-Wald, h = 12 |
| H5a | Mechanism | Household deposit rates pass through less than company deposit rates | company minus household > 0 | LP-IV on the difference |
| H5b | Mechanism | The gap widens more for households than for companies after a hike | gap_hh − gap_nfc > 0 | dp⁺ on the difference |
| P1 | Placebo | USD deposit rates do not respond to the dram policy rate | no meaningful effect | LP-IV |
| P2 | Placebo | USD loan rates do not respond to the dram policy rate | no meaningful effect | LP-IV |

## Rules

- **Smallest effect of interest (SESOI):** 0.20 percentage points (pp) of bank rate per 1 pp of policy rate.
- **α:** 0.05; one-sided p for signed predictions, two-sided for placebos. Holm correction within each family.
- **Verdicts:** supported (predicted sign, Holm p < 0.05, estimate ≥ SESOI); supported, small (predicted sign, Holm p < 0.05, estimate < SESOI); refuted (CI excludes zero in the opposite direction); no meaningful effect (90% CI inside ±SESOI); inconclusive (otherwise).
- **Replication:** each hypothesis is re-estimated on 2010–2018 and on 2019–2026. A result replicates in a half if the sign matches and the 90% CI excludes zero.
- **Power:** minimum detectable effect = 2.8 × standard error.
- **Robustness grid (H2a, H2b at h = 6 and 12):** without exchange-rate controls; full sample with the crisis; without 2022; end-of-month policy rate; 3 and 12 lags.

## What the design cannot identify

The CBA sets its rate in response to inflation and exchange-rate pressure that also move bank rates. Controls for lagged inflation, lagged rates and the exchange rate reduce this problem but do not remove it. The estimates are conditional responses after controls, not clean causal effects of monetary policy shocks. Identifying causal effects would need high-frequency policy surprises (market rate changes in a narrow window around each decision), which are not available for Armenia. Bank rates are averages of new business, so a change in the mix of borrowers or maturities can move them even when banks do not change prices; bank-level data would be needed to separate the two.
