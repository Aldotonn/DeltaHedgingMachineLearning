# Task 1: answer point by point

Code: `task1_preprocessing.py` (press Run, no arguments, about 20 seconds). It writes `task1_output/filter_report.csv` and `task1_output/splits.csv`.

Data: SPY options, 922,180 rows, 2,491 quote dates, January 2010 to December 2019 (120 months).

## 1. Filters

| Step | Rows removed | Rows left |
|---|---|---|
| Raw panel | | 922,180 |
| DTE > 14 | 58,381 | 863,799 |
| 0.05 ≤ \|Δ_BS\| ≤ 0.95 | 0 | 863,799 |
| Crossed quotes (bid > ask) | 442 | 863,357 |
| Days when the US market was closed | 402 | 862,955 |
| Vol-of-vol warm-up (first 10 dates) | 1,383 | 861,572 |

- **DTE > 14:** close to expiry, gamma is very high and vega is almost zero, so implied volatility is unstable and dominated by quote noise.
- **Delta range:** the condition is in the code but removes nothing, because the dataset already arrives with |Δ| between 0.15 and 0.85. Δ_BS is the vendor column `DELTA`.
- **Two filters added to the brief:** crossed quotes are pure quote noise. On 29 and 30 October 2012 (hurricane Sandy) and 5 December 2018 (day of mourning) the market was closed, so those quotes are stale.

## 2. Feature tensor X(t-1)

Each row is one option at the close of day t-1. The target is Δσ(t) = σ(t) − σ(t-1), the column `IV_DELTA`.

| Feature | Column | Definition |
|---|---|---|
| Log return | `SPY_LOG_RET` | SPY log return from t-2 to t-1, signed |
| Delta | `ABS_DELTA` | \|Δ_BS\| |
| Squared delta | `DELTA_SQ` | Δ_BS² |
| Days to maturity | `DTE` | calendar days |
| VIX | `VIX` | closing level on t-1 |
| Vol-of-vol | `VOL_OF_VOL` | v = standard deviation, over the last 21 trading days, of the daily change in the panel's average implied volatility |

- **Direction-invariant:** |Δ| and Δ² put calls and puts on the same scale. Calls and puts are still split and modelled separately, as in Hull-White, so the sign is not lost. The return keeps its sign because volatility reacts differently to rises and falls.
- **Definition of v:** neither the brief nor the Bloch-Jafarov papers give a formula, so this is our choice. Its median is about 0.003 to 0.004, the same scale as the 0.005 threshold in the brief's Task 2 snippet; v is above 0.005 on 16% of days.
- **Standardisation:** (X − median) / standard deviation, both computed on the training window only (Bloch-Jafarov, eq. 6.40).
- **Collinearity:** |Δ| and Δ² have correlation 0.98. This matters for linear models, which will need regularisation (ridge).

## 3. Rolling window

- Train on 36 months, test on the next month, move forward one month, repeat. 120 − 36 = **84 test months**, January 2013 to December 2019.
- First split: train January 2010 to December 2012, test January 2013. Last split: train December 2016 to November 2019, test December 2019.

| | Splits | Training rows per window | Test rows in total |
|---|---|---|---|
| Calls | 84 | 75,734 to 174,761 | 328,525 |
| Puts | 84 | 78,656 to 191,350 | 378,375 |

## 4. How look-ahead bias is avoided

1. **No random split.** Every training date comes before every test date.
2. **Purged boundary.** The target of the last training day is only known on the first day of the test month, so that day is removed from training. The snippet in the brief does not do this.
3. **Train-only statistics.** Median and standard deviation never see the test month.
4. **Lagged target.** `IV_DELTA` looks one day ahead, so v uses it shifted by one day, and it never enters X on its own row.
5. **Automatic check.** The script scrambles all data after three cutoff dates and verifies that the features up to each cutoff do not change. Removing the shift in point 4 makes the check fail, as it should.

## Limits to mention

- **Pre-filtered data.** The vendor file contains no row with |`IV_LOG_RET`| ≥ 0.4. That is the next day's change, so extreme moves were probably removed using future information. We cannot undo this. Errors may look smaller than in reality, mostly on turbulent days.
- **Bug in the brief's snippet:** `chronological_split` yields `train_net`, which does not exist. It should be `train_set`.
- **Sample size differs from `hw_baseline.py`.** The hedging regression needs the option's price on both days (419,376 test rows). Here the target is already in the file, so all 706,900 test rows can be used.
