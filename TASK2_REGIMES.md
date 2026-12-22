# Task 2, step 1: three ways to detect the regime

Code: `regime_detection.py` (press Run, no arguments, about 10 seconds). Output in `regime_output/`.
This step only labels the days. The logistic classifier and the sigmoid router come next.

## The rules

| Method | Signal at the close of day t | What it measures |
|---|---|---|
| VIX level | closing VIX | how much volatility the market expects over the next 30 days |
| Vol-of-vol | std over 21 days of the daily change in average IV (v_t of Task 1) | how unstable implied volatility is |
| Realised volatility | std over 21 days of SPY log returns, annualised | how much SPY really moved |

Same rule for all three: **day t is turbulent if the signal is above the 80th percentile of its own previous 756 trading days** (about 36 months, the Hull-White training window).

- A percentile puts three signals with different units on the same footing.
- The threshold moves every day and never uses day t or later. The script scrambles the future after three dates and checks that past regimes do not change.
- The error of day t is made on the move from t to t+1, so the regime is known before the error.
- 80% is our choice and is not optimised on the errors. `sensitivity.csv` repeats the comparison from 70% to 90%.

## Results (hedging error, 1,733 days, January 2013 to December 2019)

| | VIX level | Vol-of-vol | Realised volatility |
|---|---|---|---|
| Turbulent days | 18% | 22% | 20% |
| Calls: RMSE calm / turbulent (bp of S) | 7.1 / 13.4 | 7.4 / 12.3 | 7.3 / 12.7 |
| Puts: RMSE calm / turbulent (bp of S) | 6.7 / 12.7 | 7.1 / 11.6 | 7.0 / 12.1 |
| Ratio turbulent / calm, calls and puts (90% interval) | 1.90 (1.53 to 2.27) | 1.66 (1.34 to 1.99) | 1.73 (1.41 to 2.06) |
| Worst 10% of days flagged, calls / puts | 48% / 47% | 42% / 43% | 44% / 43% |
| Separate turbulent spells | 42 | 21 | 11 |

Share of days flagged in known episodes:

| | VIX level | Vol-of-vol | Realised volatility |
|---|---|---|---|
| Aug 2015 (21 Aug to 30 Sep) | 100% | 100% | 100% |
| Early 2016 (4 Jan to 29 Feb) | 100% | 90% | 100% |
| Brexit (24 Jun to 8 Jul 2016) | 30% | 100% | 90% |
| Feb 2018 (5 Feb to 2 Mar) | 89% | 100% | 100% |
| Q4 2018 (10 Oct to 31 Dec) | 95% | 91% | 96% |
| 2017, calm | 0% | 0% | 0% |

## Reading

1. **All three separate high from low errors.** The VIX has the largest turbulent / calm ratio, at every percentile from 70% to 90%. Its edge over realised volatility is small.
2. **The VIX reacts at once but flickers** (42 spells). The other two use a 21-day window: they start later, stay on longer and switch less. The largest error of the sample (options quoted on 2 February 2018) is flagged only by the VIX; the one before the Brexit result (23 June 2016) only by vol-of-vol.
3. **A higher error does not mean Hull-White works worse.** In turbulent days everything moves more. Compared with plain Black-Scholes, the model's gain is higher in turbulent days for calls (all three rules) and about the same or slightly lower for puts:

| Gain, calm / turbulent | VIX level | Vol-of-vol | Realised volatility |
|---|---|---|---|
| Calls | 4% / 12% | 7% / 10% | 8% / 9% |
| Puts | 14% / 14% | 15% / 13% | 15% / 13% |

## Limits

- A relative threshold remembers the past: 2013 is almost never turbulent because its window contains the 2011 crisis.
- More than half of the worst 10% of days fall in the calm regime under every rule (at the 80th percentile): isolated shocks cannot be seen the day before.
- The vendor data has no IV change beyond ±0.4 in log, so the most extreme errors may be missing.
