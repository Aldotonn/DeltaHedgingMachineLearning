# Task 2, early warning: fewer false alarms at the start of turbulence

Code: `regime_early_warning.py` (run `regime_classifier.py` first; about 2 minutes). Output in `early_warning_output/`.
Protocol as always: 36 training months, next month as test, 84 times.

## Result

**For the vol-of-vol regime, days with a false warning fall from 121 (logistic regression) or 47 (network) to 23, and we still see 14 of the 21 starts.** For the VIX regime there is only a trade-off: fewer false alarms, but fewer starts seen.

A warning is right if turbulence starts within the next 5 trading days. All rows use this same test, also the old models.

| Vol-of-vol regime, 21 starts | Days with a warning | Right | Starts announced |
|---|---|---|---|
| Before: logistic regression | 164 | 26% | 16 |
| Before: network | 78 | 40% | 16 |
| **New, probability above 30%** | **53** | **57%** | **14** |
| New, probability above 50% | 20 | 65% | 6 |

| VIX regime, 42 starts | Days with a warning | Right | Starts announced |
|---|---|---|---|
| Before: logistic regression | 255 | 31% | 40 |
| Before: network | 163 | 39% | 35 |
| New, signal only, above 30% | 134 | 43% | 37 |
| New, signal only, above 50% | 13 | 69% | 11 |

"Before" are the warnings of `regime_classifier.py`. They were trained to say "tomorrow"; with that stricter test only 10% to 18% were right. So part of the improvement comes from asking a fairer question, and these tables already remove that part.

## What we changed

1. **The question.** From "does it start tomorrow?" to "does it start within 5 trading days?".
2. **The cut.** The old models gave rare changes a large weight, which produces many warnings. The new one gives a real probability, and we warn only when it is high enough. The cut is a choice: higher means fewer false alarms and more missed starts.
3. **The inputs.** Five signals from our own data: slope of implied volatility in maturity, skew, VIX over realised volatility, 5-day change of the VIX, 5-day return of SPY.

## Do the new inputs help?

| AUC, signal only → with market inputs | 2013-2019 | 2013-2016 | 2017-2019 |
|---|---|---|---|
| Vol-of-vol | 0.85 → 0.90 | 0.89 → 0.91 | 0.77 → 0.88 |
| VIX | 0.86 → 0.84 | 0.86 → 0.85 | 0.87 → 0.84 |

- **Vol-of-vol: yes.** The 90% interval of the gain is 0.01 to 0.10. The most useful input is the maturity slope: when short maturities become expensive compared with long ones, a start is more likely.
- **VIX: no.** The VIX already contains this information, and the extra inputs only add noise.

## Compared with HAR

HAR (Corsi, 2009) forecasts volatility with a linear regression on the volatility of the last 1, 5 and 22 days. We fit it in every 36-month window to forecast the next 5 days, then turn the forecast into a probability with the same logistic regression and the same 30% cut.

| Probability above 30% | Vol-of-vol: warnings | Right | Starts (of 21) | AUC | VIX: warnings | Right | Starts (of 42) | AUC |
|---|---|---|---|---|---|---|---|---|
| HAR on SPY volatility | 19 | 47% | 5 | 0.83 | 50 | 52% | 19 | 0.76 |
| HAR on the signal of the label | 25 | 56% | 9 | 0.87 | 139 | 41% | 34 | 0.85 |
| Signal only | 4 | 100% | 1 | 0.85 | 134 | 43% | 37 | 0.86 |
| Signal and market inputs | 53 | 57% | 14 | 0.90 | 169 | 33% | 32 | 0.84 |

- **HAR gives few false alarms because it warns rarely.** It misses most starts of the vol-of-vol regime.
- **With the same number of warnings (53, vol-of-vol)** 42% are right for HAR on SPY, 49% for HAR on the signal, 57% for the model with market inputs.
- **For the VIX regime** HAR on the VIX is about as good as the VIX alone: the 5 and 22-day averages add nothing.
- **Limit of this test:** HAR is designed for intraday realised volatility. We only have daily returns, which are noisier, so a HAR on intraday data could do better.

## What still cannot be seen

Some shocks come out of a calm market. For February 2018 the highest probability in the days before was only 16% for vol-of-vol. No cut that avoids false alarms would have announced it.

## How much to trust these numbers

- **Few events:** 21 starts for vol-of-vol. One or two more would move the percentages.
- **The choices were made on the same years.** We tried 1 and 5 days, two definitions of start and four sets of inputs, then compared them. The inputs were chosen by the 2013-2016 results; the cuts of 30% and 50% are round numbers, shown side by side.
- **On 2017-2019 the result is weaker:** with the 30% cut, 42% of the vol-of-vol warnings are right (18% and 32% before) and 6 starts of 7 are announced. This is the more realistic expectation.
- The script checks that scrambling future data does not change past probabilities.

## What the literature says

| Source | What we take from it |
|---|---|
| [Lyu and Lee (2026)](https://arxiv.org/pdf/2610.06690), volatility-regime forecasts | No classifier beats a simple HAR model, and onsets stay hard to detect. So we keep a simple model |
| [Holopainen and Sarlin (2015)](https://arxiv.org/pdf/1501.04682), early-warning models | Predict a window before the event, and set the cut by the cost of a false alarm |
| [BIS (2018)](https://www.bis.org/publications/evaluating-ewis-roc-curves-noise-to-signal-ratios-and-critical-thresholds), early-warning indicators | Choose the cut with the fewest false alarms among those that see at least two thirds of the events. Our 30% cut on vol-of-vol sees 14 of 21, exactly two thirds |
| [Zhao et al. (2025)](https://kexin-deng.github.io/data/VolatilitySpikepaper.pdf), VIX spikes, a student report | Signals from derivatives work better than macro data. On spikes their best GARCH has 64% precision and 39% recall |
| [Bai and Cai (2024)](https://ideas.repec.org/a/taf/quantf/v24y2024i12p1857-1873.html), VIX with machine learning (abstract only) | The daily VIX is partly predictable, spikes remain hard. Weekly jobless claims help |
| [Johnson (2017)](https://ideas.repec.org/a/cup/jfinqa/v52y2017i06p2461-2490_00.html), VIX term structure (abstract only) | The slope reflects the price of variance risk more than future VIX changes, which fits the lack of gain on the VIX regime |
| [Bekaert and Hoerova (2014)](https://business.columbia.edu/sites/default/files-efs/citation_file_upload/The%20VIX%2C%20the%20variance%20premium%20and%20stock%20market%20volatility.pdf) | VIX, realised volatility at several horizons and negative returns forecast variance |
| [Shu, Yu and Mulvey (2024)](https://arxiv.org/html/2402.05272v3), statistical jump model | A penalty on each switch removes short, spurious regimes. Not tested here |

## Next step

15 of the 42 VIX starts last only one or two days. A label that ignores very short spells, as in the statistical jump model, would remove starts that are probably noise. Data we do not have, such as weekly jobless claims, could also be added.

## Files

`1_warnings.png`, `2_trade_off.png`; `warnings.csv` (all cuts and periods), `starts.csv` (every start and the probability before it), `ranking.csv` (AUC with intervals), `weights.csv`, `daily.csv`.
