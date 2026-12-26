# Additions to Tasks 1 and 2

These files add what the professor asked for in class or in his paper and the first version of Tasks 1 and 2 did not cover. Nothing in the existing files was changed.

| File | What it adds | Output |
|---|---|---|
| `extended_features.py` | Three features and an 84-month split for them | `extended_output/` |
| `scoring.py` | One scoring function for every table | |
| `structural_models.py` | Ridge, smoothed and Huber versions of Hull-White | `structural_output/` |
| `regime_classifier_logistic.py` | A trained turbulent-day classifier and the vol-of-vol-only router | `classifier_logistic_output/` |

Each script runs without arguments (press Run).

## 1. Features

| Column | Definition | Correlation with the target, calls / puts |
|---|---|---|
| `IV_DELTA_LAST` | IV change of the same contract from t-2 to t-1 | -0.23 / -0.26 |
| `DOWNSIDE_VOL` | root mean square of the negative SPY log returns, 21 days | -0.07 / -0.07 |
| `ROLLING_SKEW` | skewness of the SPY log returns, 21 days | 0.03 / 0.01 |

- They come from Bloch-Jafarov, eq. 6.39. The paper gives no formula or window for the last two, so the 21 days are our choice, equal to the vol-of-vol window.
- `IV_DELTA_LAST` is the strongest of the nine features. Its sign is negative: a contract whose IV jumped tends to come back the next day. Part of this may be quote noise.
- It needs a quote on the previous date. This leaves **235,382 calls and 266,133 puts**. The paper reports 239,744 and 270,300.
- Use `rolling_split`, not `chronological_split`: the new features remove January 2010, and counting 36 months of data would then skip January 2013 and leave 83 tests.
- Checks: the change matches the quoted IVs, and scrambling the future does not alter past features.

## 2. Regularised Hull-White

Three problems that must stay in separate tables:

- **Forecast:** predict the IV change with the stock return already known the day before.
- **Reaction:** explain the IV change given the stock move of the same day.
- **Hedge:** use the estimated a, b, c to correct the Black-Scholes delta before the move.

All three use the same 332,265 rows (contracts also quoted the next day), of which the 84 test months are scored.

### Hedge, gain against Black-Scholes

| | Gain_mean | Gain_HW | Losing months | Average losing month |
|---|---|---|---|---|
| Calls, OLS | -0.8% | 7.2% | 48% | -25.3% |
| Calls, ridge | 2.8% | 6.7% | 39% | -18.3% |
| Calls, ridge + smoothing | 3.2% | **7.5%** | 40% | -17.4% |
| Calls, Huber + vol-of-vol | **3.2%** | 4.3% | **33%** | **-7.5%** |
| Puts, OLS | 3.6% | **13.4%** | 40% | -23.6% |
| Puts, ridge | 3.3% | 10.3% | 39% | -20.2% |
| Puts, ridge + smoothing | **4.2%** | 11.9% | 39% | -19.4% |
| Puts, Huber + vol-of-vol | 3.1% | 7.1% | **33%** | **-15.9%** |

1. **Regularising reduces the damage in bad months.** The Huber version loses in a third of the months, and for calls its average loss is less than a third of the OLS one.
2. **It costs pooled gain.** Gain_HW is dominated by a few wild months, where the unpenalised model corrects the delta more.
3. **Ridge with smoothing is the best compromise.** For calls it beats OLS on all four measures; for puts it gives up 1.5 points of Gain_HW.

### IV change, gain against "volatility does not change"

| | Forecast: Gain_mean / Gain_HW | Reaction: Gain_mean / Gain_HW |
|---|---|---|
| Calls, OLS | -0.7% / 0.3% | -1.6% / 3.8% |
| Calls, Huber + vol-of-vol | -0.1% / 0.2% | 0.9% / 3.0% |
| Puts, OLS | 0.4% / -0.1% | 6.6% / 10.0% |
| Puts, Huber + vol-of-vol | 0.3% / -0.2% | 5.2% / 7.2% |

- **As a forecast Hull-White is worth nothing**, regularised or not. The paper reports -0.84% / 0.30% for calls with OLS, very close to our -0.7% / 0.3%. This suggests, but does not prove, that its structural baseline uses the previous day's return.
- **As a reaction to the same-day move it works**, better for puts than for calls.

## 3. Classifier of turbulent days

Label of day t: is the signal of day t+1 above the 80th percentile of the 36-month training window? Logistic regression on nine daily signals, 1,752 test days.

| Label | Predictor | AUC | Precision | Recall | Days called wrong |
|---|---|---|---|---|---|
| Vol-of-vol | Logistic regression | 0.985 | 94% | 85% | 78 |
| | Tomorrow = today | 0.966 | 95% | 95% | **40** |
| | Today's level | **0.995** | 95% | 95% | 40 |
| VIX | Logistic regression | 0.982 | 90% | 78% | 96 |
| | Tomorrow = today | 0.921 | 87% | 87% | **83** |
| | Today's level | **0.986** | 87% | 87% | 83 |

1. **The classifier is accurate, but adds nothing to today's level of the signal.** Regimes last, and vol-of-vol is a 21-day average, so today's value already contains almost all of tomorrow's.
2. **Quoting an AUC of 0.98 alone would be misleading.** The rival with no training must be next to it.
3. **Switches from calm to turbulent** (21 for vol-of-vol, 41 for the VIX): the classifier ranks these days with AUC 0.94 and 0.93; today's level does the same (0.94 and 0.95). Being close to the threshold is what matters.

The label differs from `TASK2_REGIMES.md` (percentile of the training window instead of the previous 756 days), so that all 84 months can be tested.

## 4. Router on vol-of-vol only

rho(v; tau, s) of the brief blends a quiet and a turbulent Hull-White hedge. tau and s are chosen on the last 20% of each training window.

| Router against one Hull-White with the same ridge penalty | Gain_mean | Gain_HW | t |
|---|---|---|---|
| Calls | 0.7% | -0.6% | -0.8 |
| Puts | -0.3% | -0.2% | -0.4 |

- **No significant difference**, with or without 24 December 2018. This agrees with `TASK2_ROUTER.md`: two linear regimes do not improve the hedge. Unlike the three-signal router, this one does not lose much either.
- **The values in the brief's snippet do not route.** With threshold 0.005 and sharpness 10, rho stays between 0.490 and 0.520 on our data, because v is about 0.002 to 0.008. The sharpness must be per standard deviation of v.

## Choices to defend

- Smoothing weight 0.5, Huber limit 1.35 and a turbulent penalty 10 times the quiet one were fixed beforehand, not tuned on the test. 1.35 is from the paper; the other two are ours.
- Only the ridge penalty, tau, s and the distance between the two regimes are tuned, always inside the training window.
- The differences between regularised versions have not been tested for significance.
- Correlations in section 1 use the whole sample and only describe the data. No choice was based on them.
