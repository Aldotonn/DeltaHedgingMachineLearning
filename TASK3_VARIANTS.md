# Task 3, step 2: can a variant of the network beat Hull-White?

Code: `iv_network_variants.py` (about 1 hour 40 minutes on 4 cores; `--tables-only` redoes tables and charts). Output in `iv_variants_output/`.
It needs the Task 2 scripts of pull request 9 (`regime_classifier.py`, `regime_early_warning.py`, `regime_gate.py`).

**Protocol, always the same:** train on a rolling window of 36 months, test on the next month, 84 times, calls and puts separate, no look-ahead, medians and standard deviations from the training window only.

## Result

**Yes, by a small and significant amount.** The average forecast of the 11 variants has 3.1% less squared error than Hull-White (t = 5.6), and it is better in 74 months out of 84. In RMSE this is 0.714 vol points instead of 0.725.

| Calls and puts | RMSE | Squared error saved | t | Corrected p | Without the 10 most influential days |
|---|---|---|---|---|---|
| Hull-White | 0.725 | | | | |
| Assignment network, retrained | 0.721 | 1.1% | 1.6 | 0.37 | 2.3% |
| **Average of all variants** | 0.714 | 3.1% | 5.6 | < 0.01 | 3.3% |
| Selected in training | 0.729 | −0.9% | −0.4 | 1.00 | 0.7% |
| All inputs + alarm + dropout | 0.707 | 5.1% | 4.6 | < 0.01 | 4.4% |
| Control: average without quote features | 0.718 | 1.9% | 3.6 | < 0.01 | 2.2% |
| Control: ridge regression, no network | 0.710 | 4.1% | 4.0 | < 0.01 | 2.8% |

t is a Diebold-Mariano test on daily losses. The corrected p-value takes into account that 15 forecasts were compared: it is the chance that the best of 15 useless forecasts looks this good.

- **Calls and puts:** the average saves 4.2% on calls (corrected p < 0.01) and 2.0% on puts (corrected p = 0.13, so not significant alone).
- **Both halves of the test agree:** 2.3% in 2013-2016 and 3.6% in 2017-2019.
- **Both regimes:** 3.8% on calm days, 2.6% on turbulent days.

## 1. The 11 variants

Each changes one thing in the network of the assignment. "Error saved" is against Hull-White.

| Variant | Calls | Puts |
|---|---|---|
| Assignment network | 1.9% | 0.2% |
| Wider (64 units) | 2.6% | 0.2% |
| Deeper (3 layers) | 1.5% | −0.3% |
| Dropout 20% | 1.7% | 0.7% |
| Strong weight decay | 1.7% | −0.7% |
| 5-day alarm of Task 2 in the gate | 1.9% | 0.2% |
| + skew, curvature and maturity slope | 1.9% | −3.9% |
| + quote features | 2.1% | 4.3% |
| Gate only (ML = 0) | 1.1% | 0.4% |
| ML also reacts to dS | 2.3% | −5.1% |
| All inputs + alarm + dropout | 5.0% | 5.2% |

- **Size and regularisation change almost nothing.** The limit is the information in the inputs, not the network.
- **The 5-day alarm changes nothing** (difference from the assignment network: 0.04%). In the gate chart the two lines almost overlap. The gate already sees the VIX and the vol-of-vol.
- **Skew, curvature and slope alone do not help,** and they lose on puts in turbulent days.
- **The inputs that matter are the two quote features:** the option's own IV change of the day before, and its distance from the smooth surface of the day.

## 2. How the choice was made

Picking the best line of the table would reward luck. Two rules were fixed before the run, and neither uses the test months:
1. **Average:** the mean of all variants, no choice. It works, because the variants make different mistakes on extreme days and these partly cancel.
2. **Selected:** for each month, the variant with the lowest error in the last 6 months of the training window. It fails: six months say too little about which variant will be good next. In February 2018 it chose the skew variant, one of the worst that month.

"All inputs + alarm + dropout" has the largest gain, but choosing it now is hindsight.

## 3. Where does the gain come from?

Calls and puts on the same SPY should move together. In this data the daily average IV changes of calls and of puts have a correlation of −0.06. So we split the daily move in two parts:

| | Common move (calls and puts together) | Gap between calls and puts |
|---|---|---|
| Share of Hull-White's daily error | 41% | 59% |
| Autocorrelation from one day to the next | −0.06 | −0.47 |
| Saved by the assignment network | 4.0% (t = 2.5) | −0.4% (t = −0.4) |
| Saved by the average without quote features | 5.0% (t = 3.7) | 0.6% (t = 0.7) |
| Saved by the average of all variants | 4.9% (t = 3.6) | 2.8% (t = 3.2) |
| Saved by all inputs + alarm + dropout | 2.4% (t = 1.2) | 10.6% (t = 4.6) |
| Saved by ridge | 1.6% (t = 1.0) | 9.0% (t = 4.0) |

- **The gap is mostly noise in the data.** An autocorrelation close to −0.5 is what pure measurement noise gives: an error today is undone tomorrow. A likely cause is that option and SPY prices are not taken at the same moment, which pushes call and put IV in opposite directions.
- **The quote features predict that this noise goes away.** It is a real reduction of the error, but probably not useful for hedging. A ridge regression does nearly as well.
- **The gated networks do improve the common move, by about 5%.** This is the part that matters, and ridge does not achieve it. Part of it is the gate turning Hull-White down when it overreacts: the variant with ML = 0 already saves 3.4%.

## 4. The gate and the regime

As before, the gate opens more on calm days (0.44 for calls and 0.24 for puts, average of all variants) than on turbulent ones (0.33 and 0.20).

## How much to trust this

- **Same test years as the first network.** We already knew from step 1 that the quote features help on these years. This is why the average without them is shown: it still gains 1.9%.
- **The two controls and section 3 were added after seeing the results,** to understand them. The 11 variants and the two rules were fixed before.
- **The assignment network moved from 1.6% to 1.1%** only because of other random starts, a different training order and an earlier stop. On calls it went from 4.0% to 1.9%. Differences of one or two points between variants mean little.
- **The gain is small:** about 1.5% in RMSE. Whether it reduces the hedging error is Task 4.

## A next step

Use one IV per strike and maturity, the average of the call and the put, as the target. This removes most of the noise in the gap and leaves the move that a hedge needs.

## Files

Charts: `1_variants.png`, `2_monthly_rmse.png`, `3_gate_and_regime.png`, `4_cumulative.png`.
Tables: `variants.csv` (all metrics; also by regime and by period), `common_and_spread.csv`, `against_assignment_network.csv`, `gate_by_regime.csv`, `monthly_rmse.csv`, `windows.csv` (validation loss, epochs and variant selected per window). The forecasts in `windows/` stay on the computer and are not committed.
