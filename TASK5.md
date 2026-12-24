# Task 5: joint network for hedging and implied vol

Code: `task5_joint_network.py` (training, 10 to 15 minutes on 4 cores), then `task5_evaluation.py` (a few seconds). Output in `task5_output/`. Everything below is out of sample: 84 test months, January 2013 to December 2019, 281,174 options.

## Result

**The joint network keeps most of the Hull-White gain and loses in fewer months, but it does not beat Hull-White on total squared error. Most of its advantage comes from simply using a smaller correction.**

Gain over the Black-Scholes delta, calls and puts together:

| | Gain_mean | Gain_HW | Losing months | Average losing month |
|---|---|---|---|---|
| Hull-White (gate = 1) | 2.1% | **10.5%** | 42% | -23.0% |
| Half of the Hull-White correction (gate = 0.5) | **6.6%** | 9.0% | **29%** | **-9.9%** |
| One constant gate, chosen in training | 4.1% | 7.9% | 33% | -18.1% |
| **Joint network** (the brief's) | 5.9% | 10.0% | 30% | -16.4% |
| Coupled network (our extension) | 4.4% | 7.3% | 40% | -16.9% |

| | Calls: Gain_mean / Gain_HW | Puts: Gain_mean / Gain_HW |
|---|---|---|
| Hull-White | -0.8% / 7.2% | 3.6% / 13.4% |
| Half correction | 5.2% / 7.1% | 7.5% / 10.7% |
| Joint network | 4.2% / 7.4% | 6.9% / 12.3% |
| Coupled network | 2.5% / 1.2% | 4.9% / 12.5% |

- Joint against Hull-White, total squared error: -0.6%, t = -0.6. No significant difference.
- Joint against the half correction: +1.1%, t = 1.3. Not significant either.
- Joint against the constant gate: +2.3%, t = 1.9 (2.2 without 7 February 2018, the day that counts most). This is the only sign that a gate that changes with the market is worth something.

## The network

- **Trunk:** nine features at the close of t (`extended_features.py`), two ReLU layers of 32.
- **Vol head:** change in IV from t to t+1. **Gate head:** a number g between 0 and 1.
- **Hedge:** delta = Δ_BS + g · (Δ_MV − Δ_BS), with Δ_MV = Δ_BS + vega · A_d (Hull-White). The hedge can never leave the interval between the two deltas; the script checks it.
- **Loss:** MSE of the hedging error + λ · Huber of the change in IV, each divided by the size of its target. λ = 1, fixed beforehand.
- **Protocol:** Task 1 (36 months, purged border, calls and puts apart). The first 29 months fit the weights, the last 7 decide when to stop. Average of 3 random starts.

**Coupled network (our extension).** In the brief the vol head touches the hedge only through the trunk. Here it gives the reaction of IV to the move of SPY, and that reaction builds the hedge: delta = Δ_HW + g · (Δ_net − Δ_HW).

## Calm and turbulent months

Turbulent: at least half of the days are turbulent under the VIX rule of Task 2. This gives 13 months out of 84, which hold 48% of the Black-Scholes squared error.

| Gain_mean / Gain_HW | Calm (71) | Turbulent (13) |
|---|---|---|
| Hull-White | 0.1% / 6.8% | **13.2% / 14.6%** |
| Half correction | **5.7%** / 7.8% | 11.5% / 10.4% |
| Joint network | 4.7% / **8.5%** | 12.2% / 11.7% |
| Coupled network | 3.5% / 6.4% | 8.9% / 8.3% |

1. **Calm months:** Hull-White corrects too much. Reducing the correction is what helps.
2. **Turbulent months:** the full correction is the best. The gate learns the right direction (average 0.73 for calls and 0.79 for puts, against 0.67 and 0.68 in calm months) but does not go far enough.
3. `regime_rules.csv` repeats this with the three signals of Task 2 and other limits. Hull-White has the higher pooled gain in turbulent months in all nine cases.

## Is Gain_HW > Gain_mean?

**Yes over all months, for every model with calls and puts together. Not always inside a regime.**

- **Why it holds:** Gain_HW weighs each month by its squared error. The models do better in the months with large errors, and lose badly only in small-error months (`4_gain_by_month_size.png`). The five largest months hold 34% of the error.
- **Where it fails:** in turbulent months the joint network has 12.2% / 11.7%. For calls alone, the coupled network has 2.5% / 1.2% over all months.
- So the inequality describes where the gains fall. It is not a sign of a better model: plain Hull-White has the widest gap and the lowest Gain_mean.

## Tail risk

| bp of S, calls and puts together | Black-Scholes | Hull-White | Half | Joint | Coupled |
|---|---|---|---|---|---|
| Mean of the largest 1% of errors | 47.0 | **42.9** | 44.5 | 43.9 | 44.9 |
| RMSE on the worst 5% of days | 30.6 | **27.4** | 28.6 | 28.1 | 29.0 |
| Short option book, mean loss on the worst 5% of days | 21.2 | **18.1** | 19.0 | 18.6 | 18.9 |
| Worst month, gain over Black-Scholes | | -93% | **-31%** | -52% | -65% |

Two meanings of tail risk give two answers:
- **Large errors in bp:** all models beat Black-Scholes, and Hull-White is the best. The gate gives up part of the protection, because big errors come on days when the full correction is right.
- **Bad months relative to Black-Scholes:** the joint network halves the worst month of Hull-White. These are quiet months, so the amounts are small.

## Does training the two tasks together help?

| | Joint | Single task |
|---|---|---|
| Hedge, Gain_mean / Gain_HW | 5.9% / 10.0% | 5.7% / 10.0% (λ = 0) |
| Change in IV, Gain_mean / Gain_HW | 6.1% / 6.7% | 6.4% / 7.8% (vol only) |

- **Hedge: no effect** (t = 0.0). With λ = 0.1 and λ = 10 the hedge Gain_HW stays at 10.0% and 10.1%.
- **Vol forecast: slightly worse** than a network trained only on it.

**Does the gate help?** In the coupled network, yes: without it Gain_HW falls from 7.3% to 4.6% (t = 2.0).

## The vol head

Gain over "IV does not change", calls and puts together. Never compare the two groups: the second one knows the SPY move of the same day.

| | Gain_mean | Gain_HW |
|---|---|---|
| *Uses X only (a true forecast)* | | |
| Last IV change times a constant | 5.6% | 6.3% |
| Joint network | 6.1% | 6.7% |
| Vol only network | 6.4% | 7.8% |
| *Uses X and the SPY move* | | |
| Hull-White | 3.6% | 7.1% |
| Coupled network | 3.1% | 0.2% |

Most of what can be forecast is one effect: a contract whose IV jumped comes back the next day. One coefficient already gets 6.3%. Part of it may be quote noise.

## Why the coupled network fails

It extrapolates. Most of its loss against Hull-White for calls comes from a few days, mainly in late August 2015, on 5 February 2018 and on 24 December 2018 (`2_error_saved.png`). Its result also changes with the random start: for calls the total squared error varies by 16% between seeds, against 0.5% for the joint network.

Without 24 December 2018 the ranking of the first table holds: Gain_HW is 11.5% for Hull-White, 11.0% joint, 10.1% coupled and 9.6% for the half correction.

## Limits to mention

- **An untrained gate is already near 0.5,** and that alone gives a good Gain_mean. This is why the half correction must always be shown next to the network.
- 13 turbulent months, from seven separate episodes, are few. Differences inside that group are not conclusive.
- The half correction was added before looking at any test month, after noticing on the first training window that an untrained gate starts near 0.5. The value was not tuned.
- We trained twice: first with the six features of Task 1, then with the nine used here. The conclusions were the same (joint 5.4% / 10.3%, Hull-White 1.3% / 11.1%, half 6.5% / 9.6%, on a larger sample).
- In the brief's snippet `forward` is printed outside the class. Here it is a method.

## Files

`1_gains.png`, `2_error_saved.png`, `3_gate.png`, `4_gain_by_month_size.png`; `gains.csv` (every model, side, regime and benchmark), `pairwise.csv` (differences with t statistics), `tail.csv`, `vol_forecast.csv`, `gate.csv`, `regime_rules.csv`, `seeds.csv`, `training_log.csv`. `predictions.parquet` (42 MB) is not in git: the training script writes it again.
