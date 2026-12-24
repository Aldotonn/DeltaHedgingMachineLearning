# Task 3: forecasting the change in implied volatility

Code: `gated_network.py` (the networks) and `iv_forecast.py` (press Run, no arguments, about 95 minutes on 4 cores; `--seeds 1` takes about 30). Then `task34_report.py` draws the charts. Output in `iv_forecast_output/`. Everything below is out of sample: 84 test months, January 2013 to December 2019, calls and puts separate.

## Result

**Tomorrow's change in implied volatility can be partly forecast, and our networks come near the paper's gains. They do not beat a regularised linear regression.**

Forecast of Δσ from information known the day before, gain against the structural (Hull-White) model:

| Calls | Gain_mean | Gain_HW | Losing months | Average losing month |
|---|---|---|---|---|
| One coefficient on the contract's previous change | 6.2% | 4.9% | 21% | -5.9% |
| Ridge | 6.7% | 5.4% | 14% | -6.1% |
| **Huber ridge** | **7.0%** | 5.2% | 15% | -5.3% |
| The brief's snippet | 6.4% | **5.5%** | 19% | -6.3% |
| Single network, K=1 | 6.4% | 5.1% | 21% | **-5.2%** |
| Shared trunk, quiet / turbulent (Soft-MoE), K=1 | 6.5% | 5.1% | 20% | -5.8% |
| Gated residual, K=1 | 5.4% | 4.0% | 18% | -5.5% |

| Puts | Gain_mean | Gain_HW | Losing months | Average losing month |
|---|---|---|---|---|
| One coefficient on the contract's previous change | 4.6% | 7.1% | 33% | -6.6% |
| **Ridge** | **5.5%** | **7.5%** | 24% | -4.6% |
| Huber ridge | 5.4% | 7.0% | 24% | -3.7% |
| The brief's snippet | 4.7% | 6.4% | 21% | -5.9% |
| Single network, K=1 | 4.3% | 6.4% | 24% | -5.3% |
| Shared trunk, quiet / turbulent (Soft-MoE), K=1 | 4.4% | 6.4% | 20% | -6.4% |
| Gated residual, K=1 | 4.3% | 5.5% | **19%** | **-3.6%** |

K is the number of batches per pass over the data, as in the paper: K=1 is one full batch. All variants, the comparison with "volatility does not change", R_D (eq. 8.48) and t-statistics are in `scores.csv`.

## Against the paper (calls, gain over the structural model)

| | Paper: Gain_mean / Gain_HW / losing months | Ours |
|---|---|---|
| Single network, K=1 | 6.80% / 6.10% / 10% | 6.42% / 5.05% / 21% |
| Soft-MoE, K=1 | 7.63% / 7.87% / 11% | 6.49% / 5.05% / 20% |
| Soft-MoE, K=5 | 8.14% / 9.26% / 13% | 6.27% / 4.88% / 25% |
| Soft-MoE + vol-of-vol router, K=1 | 7.52% / 7.49% / 10% | 5.64% / 4.00% / 21% |

The size of the gain is similar for the single network. We do not reproduce the extra gain of the Soft-MoE, and we have about twice as many losing months. The paper does not give every setting (learning rate, patience, loss weights, feature windows), so the difference may come from those.

## Two questions that must stay apart

| | What is known | Structural model | Gain_mean / Gain_HW of the structure against "no change" |
|---|---|---|---|
| **Forecast** (`ex_ante`) | everything up to the close of t-1 | Hull-White on the last known SPY return | calls -1.1% / -0.5%, puts 0.3% / -0.2% |
| **Residual** (`conditional`) | also the move of SPY from t-1 to t | A_d(t-1) · ΔS(t), as in the brief | calls -0.6% / 6.3%, puts 5.8% / 8.7% |

- The brief's residual ζ(t) = Δσ(t) - A_d(t-1)·ΔS(t) needs the move of day t. It says what is left once that move is explained. **It is not a forecast of Δσ**, and its gains must not be compared with the first table.
- Predicting ζ cuts the squared error left by Hull-White. Gain_mean / Gain_HW: gated residual 5.8% / 5.3% for calls and 4.3% / 4.1% for puts; ridge 6.8% / 6.2% and 5.5% / 5.7%.

## What we learned

1. **Most of the gain comes from one feature.** An option whose IV jumped tends to come back the next day. One coefficient on `IV_DELTA_LAST` already gives most of the gain.
2. **It is not only bid-ask noise.** If it were, it would vanish where quotes are tight. For calls the Huber ridge gains 6.3% on the third of options with the tightest quotes and 3.3% on the widest. For puts it is the opposite, 4.5% and 7.7%, so noise may play a part there (`gain_by_spread.csv`, against no change).
3. **Networks and regression are level.** Huber ridge against the Soft-MoE: +0.2% in pooled error for calls (t = 0.2), +0.7% for puts (t = 1.0). Against the gated residual it is ahead: +1.3% (t = 1.5) and +1.6% (t = 2.3).
4. **Two regimes add nothing to one network:** 0.0% for calls and puts. Letting vol-of-vol alone choose the regime is worse, by 1.1% (t = 2.6) and 1.0% (t = 2.1).
5. **The gate is insurance, not a source of gain.** We trained the network behind the gate as a forecast of its own, so we can remove the gate and compare:

| Gated residual, K=1 | Gain_mean | Gain_HW | Losing months | Average losing month |
|---|---|---|---|---|
| Calls, with the gate | 5.4% | 4.0% | 18% | -5.5% |
| Calls, gate removed | 5.2% | 4.0% | 24% | -8.3% |
| Puts, with the gate | 4.3% | 5.5% | 19% | -3.6% |
| Puts, gate removed | 4.0% | 5.7% | 26% | -6.1% |

   Bad months become smaller and rarer, good months shrink too, and the total stays the same (`gate_effect.png`). This is what Theorem 5.1 and Corollary 1 of the paper say.

6. **The bounded gate hardly moves.** With a = -0.1 and b = 1.4 (eq. 6.43) it can only take values between 0.475 and 0.802. In practice 90% of its values in a month lie, on average, between 0.64 and 0.72. A plain 0-1 gate moves more (0.50 to 0.79) and gives the same error (t below 1). So the gate mainly acts as a fixed reduction of the network's correction by about a third.

## The models

- **Target:** Δσ(t) = σ(t) - σ(t-1), column `IV_DELTA`.
- **Features:** the nine of the paper (eq. 6.39), from `extended_features.py`.
- **Networks:** 5 layers of 32, ELU, Kaiming uniform start, linear heads. The brief's snippet has 2 layers and a plain gate, exactly as given.
- **Gated residual:** forecast = Δσ_struct + G · (Δσ_ML - Δσ_struct). The code checks on every test forecast that it lies between the two (Theorem 3.1).
- **Loss:** Huber, limit of one standard deviation, each row weighted by 1 / vol-of-vol (within a factor of 4 of the median day).
- **Regressions:** ridge, and ridge with the same weighted Huber loss. Five penalties, chosen inside the training window.
- **Protocol:** 36 training months, next month as test. The last 20% of the training days stop the training and choose the penalties. Rows whose outcome is known only after a boundary are dropped. Each network is the average of 3 random starts.
- **Look-ahead check:** scrambling every outcome of a test month leaves its forecasts unchanged.

## Choices to defend

- **Inputs are clipped to the range seen in training.** We added this after seeing a network extrapolate badly in August 2015 in a Task 4 trial, so it was not decided blind. It makes no real difference here: without it, calls give 5.4% / 4.1% and puts 4.4% / 5.9%.
- **Weights 1 / vol-of-vol** are our reading of "weighted Huber". The paper gives no formula.
- **The networks do not see the last 20% of the window** as training data, as in the paper. The regressions are refitted on the whole window, which helps them a little.
- **t-statistics** use daily sums of squared error, because options quoted on the same day move together. With this many models compared, a t near 2 is weak evidence.
- One date is missing: 4 December 2018, because the market was closed on the next date in the data.
