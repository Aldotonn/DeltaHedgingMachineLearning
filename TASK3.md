# Task 3: a gated network for the changes in implied volatility

Code: `iv_innovation_network.py` (press Run, no arguments; about 2 hours on 4 cores, 40 minutes with `--no-sensitivity`). Output in `iv_network_output/`.

**Follow-up:** `TASK3_VARIANTS.md` tries 11 variants of this network. Their average does beat Hull-White by a small amount.

## Result

**With the six features of Task 1, the gated network does not reliably beat Hull-White.** It lowers the squared error by 1.6% over the 84 test months, but the difference is not significant (t = 0.8). The gate does its job of protection: the same network without the gate is 6.1% worse than Hull-White.

| Out of sample, 1,752 days | Calls: RMSE | error saved | t | Puts: RMSE | error saved | t |
|---|---|---|---|---|---|---|
| **Hull-White** | 0.763 | | | 0.691 | | |
| ML direct, no gate | 0.775 | −3.1% | −1.4 | 0.722 | −9.3% | −2.2 |
| **ML direct, gated** (assignment) | 0.747 | +4.0% | 1.3 | 0.694 | −1.0% | −0.5 |
| ML response, no gate | 0.777 | −3.6% | −1.0 | 0.711 | −5.9% | −1.6 |
| ML response, gated | 0.834 | −19.5% | −1.2 | 0.733 | −12.6% | −1.9 |
| Switch: ML response only if turbulent | 0.779 | −4.3% | −1.2 | 0.711 | −6.0% | −1.7 |

RMSE is in vol points. "Error saved" is the squared error saved against Hull-White. t is a Diebold-Mariano test on daily losses with Newey-West errors: above 2, the model is better than Hull-White.

- **A few days decide the totals.** On calls, 5 February 2018 alone gives +3.3 of the +4.0 points. Without the 10 days that move the comparison most (in either direction), the gated direct network saves 1.4% on calls (t = 2.4) and 2.0% on puts (t = 2.7).
- **So there is a small gain on ordinary days, and no evidence that it survives the extreme ones.** Many models and samples were tested here, so a t slightly above 2 is weak evidence.

## The set-up

- **Target:** Δσ = σ(t) − σ(t−1), one option at a time, in vol points.
- **Structural part:** Hull-White, (dS/S)/√T · (a + bδ + cδ²), fitted by OLS on the training window.
- **Residual:** ζ = Δσ − structural part. "Error saved against Hull-White" and "R² of ζ" are the same number.
- **Forecast:** structural + G · (ML − structural), with G between 0 and 1. It always lies between the two.
- **Network:** two ELU layers of 32 units, one ML head, one sigmoid gate head, as in the assignment. Average of 3 random starts.
- **Loss:** Huber, weighted by vega.
- **Protocol of Task 1:** 36 training months, next month as test, 84 times, calls and puts separate. The number of epochs is chosen on the last 6 training months. The script scrambles future data and checks that the gate and the ML output do not change.

**Two versions of the ML head.** Hull-White is told the SPY move of day t, while the features stop at t−1.
1. *Direct* (the assignment's snippet): the ML head does not know the SPY move.
2. *Response*: the ML output is multiplied by (dS/S)/√T, so it learns how strongly IV reacts to SPY. It has the same information as Hull-White, and the reaction is what the hedge of Task 4 needs.

This also means that none of these numbers is a pure forecast of tomorrow's IV: the structural part uses the SPY move of the same day.

## 1. How much of ζ can be predicted?

Very little. Ridge and lasso on ζ, out of sample:

| | Calls: R² | t | Puts: R² | t |
|---|---|---|---|---|
| Ridge, six features | 1.7% | 1.9 | 0.4% | 0.9 |
| Lasso, six features | 1.3% | 1.5 | 0.2% | 0.5 |
| Ridge, six features × SPY move | 0.6% | 0.2 | −4.6% | −1.0 |
| Lasso, six features × SPY move | −0.1% | −0.1 | −4.7% | −1.1 |
| Ridge, six features + two quote features | 4.0% | 2.8 | 3.3% | 3.4 |
| Lasso, six features + two quote features | 3.9% | 2.8 | 3.3% | 3.3 |

The two quote features are the option's own IV change of the day before, and the distance of its IV from a smooth surface fitted to the same day. Both are known at t−1. They predict mostly because the gap between call and put IV comes back after it opens. This is noise in the quotes, not a forecast of the market: see `TASK3_VARIANTS.md`, section 3.

## 2. When does the gate open?

**More in calm markets than in turbulent ones**, for the version of the assignment. This is the opposite of the initial idea.

| Average gate (0 = Hull-White, 1 = ML) | Calls: calm | Calls: turbulent | Puts: calm | Puts: turbulent |
|---|---|---|---|---|
| ML direct | 0.46 | 0.30 | 0.18 | 0.15 |
| ML response | 0.52 | 0.43 | 0.41 | 0.53 |

**Why:** on calm days Hull-White overreacts. The IV move really seen is only 0.51 times its forecast for calls and 0.73 for puts; on turbulent days it is 1.14 and 0.92. Its coefficients come mostly from the days with big moves. Opening the gate towards a small ML forecast turns Hull-White down.

`decomposition.csv` separates the two effects. On calm days the gated direct network saves 2.3% (t = 3.5). Turning Hull-White down with the same gate and an ML forecast of zero already saves 1.6% (t = 2.9). So most of the calm-day gain is a correction of Hull-White, not a prediction by the network.

On turbulent days there is no reliable gain (+1.0%, t = 0.3).

## 3. Does the regime signal help the gate?

**No.** The gate receives the VIX rule of Task 2 (1 = turbulent at t−1). Replacing it with a logistic probability of a turbulent tomorrow, or removing it, gives the same result:

| Gated direct network, calls and puts | Error saved | t |
|---|---|---|
| Regime rule (main) | 1.6% | 0.8 |
| Regime probability from a logistic regression | 1.7% | 0.9 |
| No regime signal | 1.7% | 0.9 |
| No vega weights in the loss | −0.5% | −0.2 |
| With the two quote features | 4.3% | 2.7 |

The network already sees the VIX and the vol-of-vol, so the regime tells it nothing new. The hard switch (Hull-White when calm, ML response when turbulent) is worse than Hull-White, because the ML is weakest exactly on turbulent days.

With the two quote features the gated network does beat Hull-White significantly. A ridge regression with the same features does about as well (3.7%, t = 4.0), so the gain comes from the features, not from the network. This was a variant and not the main model.

## 4. Why does the response version fail?

It learns a stronger reaction to SPY from a few turbulent days and then applies it on days that go differently. On 24 December 2018 SPY rose 5% with the VIX at 36. The IV of calls fell 2.2 points on average; the gated response network forecast −14.8. That single day costs 16.9 of its 19.5 points of loss on calls. The gate does not prevent it: it keeps the forecast between Hull-White and the ML, and here the ML itself is extreme.

## Limits

- 36 months contain one or two turbulent episodes, so there is little to learn about them.
- The target is a noisy vendor IV, and squared error gives extreme days a very large weight.
- Network size, learning rate and penalties were fixed beforehand and not tuned, except for one speed change (batch size and maximum epochs) made before any full run.
- IV errors are not hedging errors. Whether any of this improves the hedge is Task 4.

## Using another regime model

Add a function to `REGIMES` in the script. It receives the training and test rows and returns one number between 0 and 1 per day. The network of `regime_classifier.py` can be plugged in this way once it is in this branch; given the table above, no change in the result is expected.

## Files

`1_predictability_of_zeta.png`, `2_comparison.png`, `3_cumulative.png`, `4_gate.png`, `5_regimes.png`; `comparison.csv` (all metrics; also calm, turbulent and by year), `zeta_predictability.csv`, `gate_vs_no_gate.csv`, `gate_by_group.csv`, `decomposition.csv`, `sensitivity.csv`, `parameters.csv` (a, b, c, epochs and penalties per month). `predictions.parquet` is written locally and not committed; `--tables-only` reuses it.
