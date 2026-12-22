# Task 2, step 2: trained regime router

Code: `regime_router.py` (press Run, no arguments, about one minute). Output in `router_output/`.

## Result

**The trained router does not beat plain Hull-White out of sample.** It beats Black-Scholes, but so does Hull-White alone, and by more.

| RMSE, bp of S (84 test months) | Black-Scholes | Hull-White | Trained router |
|---|---|---|---|
| Calls | 9.28 | **8.89** | 9.19 |
| Puts | 9.10 | **8.45** | 8.52 |
| Calls, without 24 Dec 2018 | 9.13 | 8.65 | **8.55** |
| Puts, without 24 Dec 2018 | 9.04 | 8.36 | **8.30** |

One day decides the ranking. Without it the router cuts the squared error by 1.8% against Hull-White, but that is not statistically significant either (t = 1.1; with all days t = −0.7), and about nine tenths of it comes from February 2018 alone. We found that day by looking at the results, so the first two rows are the ones to quote.

## The model

- Score: z = w₁·vol-of-vol + w₂·VIX + w₃·realised volatility. Signals are standardised with the median and std of the training window.
- Router: ρ = 1 / (1 + exp(−s(z − τ))). Zero means quiet, one means turbulent.
- Forecast of y = (Δf − Δ_BS·ΔS)/S: (1 − ρ)·M_Q + ρ·M_T. M_Q and M_T are two Hull-White regressions, each with its own a, b, c, separately for calls and puts.
- w₁, w₂, w₃, s, τ and all the a, b, c are learned together. The router weights are called w to avoid confusion with the a, b, c of Hull-White.

## Working assumptions

1. **End-to-end training.** The weights minimise the squared hedging error. No "turbulent day" label is used in training, because a label needs a hand-made definition and the goal is a better hedge.
2. **One router for calls and puts:** the regime belongs to the market.
3. **s and the size of the weights cannot be separated,** so the weights are reported with length 1 and s carries the size. The chart shows s × weight.
4. **"Turbulent" is a name.** Swapping the two estimators and all signs gives the same forecasts. We call turbulent the side where plain Hull-White errs more in training.
5. **Two penalties against overfitting,** chosen each month on the last 12 months of the training window.

Protocol of Task 1: 36 training months, next month as test, 84 times, no look-ahead. Hull-White is refitted on the same days. The script checks that scrambling future data does not change the fit, and that training recovers the weights of a simulated router.

## What it learned, in simple words

1. **Often, nothing.** In 23 months out of 84, ρ hardly moves in training (by less than 0.1): the model mixes the two estimators in a fixed proportion, which is the same as one Hull-White. This is most of 2013, February to July 2015 and most of April to December 2017.
2. **The weights are not stable.** In 2016 it relied on high realised volatility and vol-of-vol. In 2018 and most of 2019 it relied on *high VIX with low realised volatility*, that is, fear rising before the market has really moved. The realised volatility weight changes sign between the two periods, so there is no single rule to read off.
3. **In the turbulent estimator, IV usually reacts more to SPY.** For at-the-money options the reaction is more negative in M_T than in M_Q in about two thirds of the months where the router is active.
4. **What went wrong on 24 December 2018.** About half of the information behind M_T came from one month, February 2018. On 24 December the VIX was 36 and ρ rose to 0.69. SPY then gained 5% and IV fell much less than M_T expected. The squared error on calls was 2.6 times that of Hull-White.

In training the router looks 2.0% better than Hull-White on average; in the test it is 4.3% worse. That gap is overfitting to a few extreme days.

## Does ρ predict tomorrow's regime?

No. "Tomorrow = today" is much better.

| Definition of "turbulent tomorrow" | | AUC | Precision | Recall |
|---|---|---|---|---|
| VIX rule of step 1 | Router | 0.57 | 30% | 40% |
| | Tomorrow = today | 0.92 | 86% | 86% |
| At least two of the three rules | Router | 0.53 | 31% | 37% |
| | Tomorrow = today | 0.97 | 95% | 95% |
| Hull-White error in its top 20% | Router | 0.53 | 25% | 29% |
| | Tomorrow = today | 0.61 | 38% | 38% |

- Precision and recall call a day turbulent when ρ > 0.5. An AUC of 0.5 is a coin toss.
- The router was never trained to predict these labels, so a low score is partly expected. It learned when to change the hedge, not when the market is turbulent.
- "Tomorrow = today" is strong because regimes rarely switch. By construction it misses every day on which the regime changes (84 days with the VIX rule); the router gets 49% of those right, no better than chance.
- ρ comes from 84 separate trainings, so its level is not fully comparable between months. This also lowers the AUC.

## Does the result depend on the penalties?

`penalty_sensitivity.csv` repeats the test with each of the nine penalty pairs fixed. With all days, the router loses to Hull-White in all nine (from −0.5% to −8.9% in squared error). Without 24 December 2018 it ranges from −3.4% to +1.8%. A stronger penalty on the distance between M_Q and M_T does better in each case, which again points to overfitting. These numbers were not used to choose the model.

## Limits

- 36 months contain only one or two turbulent episodes, so M_T is learned from very few truly different days.
- Squared error gives extreme days a very large weight, in training and in the test.
- The vendor data has no IV change beyond ±0.4 in log, so some extreme moves are probably missing.

## Files

`1_rho_and_error.png`, `2_weights.png`, `3_rmse.png`; `parameters.csv` (weights and a, b, c per month), `daily.csv` (ρ and errors per day), `hedging_error.csv` (also by year), `classifier.csv`, `penalty_sensitivity.csv`.
