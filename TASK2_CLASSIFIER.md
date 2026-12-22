# Task 2: predict the regime of the next day and build the router ρ

Code: `regime_classifier.py` (forecast, about 3 minutes), then `regime_blend.py` (blend, about 1 minute). Press Run, no arguments. Output in `classifier_output/`.

**Protocol, always the same:** train on a rolling window of 36 months, test on the next month, 84 times (January 2013 to December 2019, 1,752 days).

## What the brief asks and what we did

| Brief | Done | Where |
|---|---|---|
| Define regimes with vol-of-vol or VIX thresholds | Turbulent = signal above the 80th percentile of the previous 756 days | `regime_detection.py` |
| Train a logistic regression or binary classifier | At the close of t0, predict if t1 is turbulent. Logistic regression and small network | `regime_classifier.py` |
| Sigmoid router ρ(v; τ, s) | τ and s learned by logistic regression, in every window | `regime_classifier.py`, chart 5 |
| Blend M_Q and M_T | (1 − ρ)·M_Q + ρ·M_T, with two Hull-White regressions | `regime_blend.py`, chart 6 |

## 1. At t0, will t1 be turbulent?

| | | AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Vol-of-vol regime** | Network | 0.99 | 95% | 94% | 0.94 |
| | Logistic regression | 0.99 | 94% | 91% | 0.93 |
| | Router ρ(v; τ, s) | 0.99 | 94% | 95% | 0.94 |
| | Tomorrow = today | 0.96 | 94% | 94% | 0.94 |
| **VIX regime** | Network | 0.98 | 87% | 84% | 0.86 |
| | Logistic regression | 0.98 | 85% | 84% | 0.84 |
| | Router ρ(v; τ, s) | 0.98 | 88% | 84% | 0.86 |
| | Tomorrow = today | 0.92 | 87% | 87% | 0.87 |

The forecast is good, but on all days together it is no better than "tomorrow = today" in F1, because regimes last for weeks. "Always calm" has a recall of 0. The useful question is the next one.

## 2. Does it see the changes, both the start and the end?

"Tomorrow = today" misses every change by construction. Here each model gives a warning when a change is likely.

| | | Starts caught | Warnings that were right | Ends caught | Warnings that were right |
|---|---|---|---|---|---|
| **Vol-of-vol** (21 starts, 21 ends) | Network | 13 | 17% | 8 | 38% |
| | Logistic regression | 16 | 10% | **17** | 31% |
| | Router ρ(v; τ, s) | 18 | 8% | 16 | 16% |
| **VIX** (42 starts, 42 ends) | Network | 30 | 18% | 25 | 42% |
| | Logistic regression | 36 | 14% | **31** | 36% |
| | Router ρ(v; τ, s) | 36 | 15% | 30 | 34% |

- **The end is now predicted.** The first version missed all 42 ends of the VIX regime. The logistic regression now catches 31 of them, and 17 of 21 for vol-of-vol.
- **What changed:** starts, ends, days that stay calm and days that stay turbulent have the same total weight in training. Before, only calm and turbulent days were balanced, so the model always bet on turbulence continuing.
- **Why the end of the vol-of-vol regime can be seen:** v is computed on 21 daily changes, and at t0 we already know 20 of the 21 that enter v at t1. When a big shock is about to leave the window, v will drop. With this input the AUC on the ends rises from 0.86 (router) to 0.92 (network); 90% interval of the difference 0.00 to 0.11.
- **The price is false alarms.** Changes are rare, so most warnings of a start are wrong (8% to 18% are right). Warnings of an end are right in about one case out of three.
- **Network or logistic regression?** They rank the days equally well. The network gives fewer warnings, the logistic regression catches more changes.

## 3. The router ρ(v; τ, s)

A logistic regression on v alone *is* the sigmoid of the brief: its coefficient is s and −intercept / s is τ. There is nothing else to build.

- **τ:** the median is 0.0045 (0.45 vol points), very close to the 0.005 of the brief. In 2013 it was up to 0.006, because of the 2011 crisis.
- **s:** the median is about 4,800 when v is a decimal number (48 per vol point).
- **The default s = 10 of the brief's code does not work with v in decimals.** v is between 0.001 and 0.013, so ρ stays between 0.49 and 0.52 every day: the two estimators are always mixed half and half. The solution is to learn s, or to standardise v first.
- **With more inputs:** sigmoid(s·(v − τ) + linear(x)), the form of `VolatilityRegimeRouter`, is the logistic regression on all inputs in the tables above.
- **ρ is a probability:** when ρ(VIX) says 70%, about 70% of the days are turbulent.

## 4. The blend

M_Q and M_T are two Hull-White regressions. In training each day counts 1 − ρ for M_Q and ρ for M_T. The blend works as intended: it uses M_Q on calm days and moves to M_T when ρ rises.

- **With the VIX router the two estimators differ:** for at-the-money calls, IV reacts more strongly to SPY in M_T than in M_Q in 88% of the windows.
- **With the vol-of-vol router they are almost the same on average.**
- **Hedging error, for information only:** 8.68 bp of S for the vol-of-vol blend and 8.66 for the VIX blend, against 8.66 for one Hull-White regression. With two such similar estimators, routing changes little. The same ρ can route the networks of Task 3, where the two estimators can differ more.

## 5. The linked gate

`regime_gate.py` (under 1 minute, output in `gate_output/`) uses the trained classifier as ρ: on calm days the probability of the 5-day alarm (`TASK2_EARLY_WARNING.md`), on turbulent days the probability that turbulence continues. Before a vol-of-vol start the average ρ is 0.26, against 0.14 for ρ(v; τ, s). With the same 53 warnings, the linked gate announces 10 of the 14 new vol-of-vol phases, against 5 for ρ(v; τ, s); on the 7 relapses (turbulence stopped 1 to 4 days before) it announces 4 against 7. AUC 0.90 against 0.81, 90% interval of the gain 0.03 to 0.15. For the VIX regime there is no gain. The hedging error does not improve, but M_T is still a Hull-White regression, not a turbulent model: calls 8.92 bp and puts 8.45, against 8.89 and 8.45 for one Hull-White regression. Full explanation in `latex/TASK1_TASK2_report.pdf`.

## Choices to know

- **Training label.** The 756-day rule has no value before December 2012, but the first window is 2010 to 2012. In training the threshold is the 80th percentile of the 36-month window itself. The test uses the original rule.
- **Inputs, all known at t0:** SPY log return, daily averages of |Δ|, Δ² and DTE, VIX, vol-of-vol, realised volatility, regime at t0, and the gap between the signal carried to t1 and the threshold of t1.
- **The effect of "regime at t0" is negative** in chart 4. This comes from the equal weights and should not be read as a market effect.
- **Two outputs.** The probability is used for ρ and for table 1. The raw score, with a cut at 0.5, is used for the warnings.
- **No look-ahead:** the script scrambles everything after the first test day and checks that weights and prediction do not change.

## Limits

- There are only 21 starts and 21 ends for vol-of-vol, and 42 and 42 for the VIX. One or two events more would move the percentages.
- 2013 and 2017 have almost no turbulent days, so the evidence comes from 2014 to 2016 and 2018 to 2019.
- The definition of the regime is close to the inputs: tomorrow's signal is close to today's. This is why the AUC is so high.
- We improved the treatment of the ends after seeing that the first version missed them on this same test period. Results on new data could be a little worse.

## Files

Charts: `1_probability`, `2_starts_and_ends`, `3_calibration`, `4_weights`, `5_router`, `6_blend`.
Tables: `regime_scores.csv`, `change_scores.csv`, `intervals.csv` (90% block bootstrap), `sensitivity.csv`, `weights.csv` (also τ and s per month), `daily.csv` (ρ per day: `prob_router_vov`), `blend_errors.csv`, `blend_coefficients.csv`, `blend_daily.csv`. Realised volatility is in the tables as a third label.
