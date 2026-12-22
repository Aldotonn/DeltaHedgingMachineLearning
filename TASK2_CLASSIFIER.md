# Task 2, step 3: a network that predicts tomorrow's volatility regime

Code: `regime_classifier.py` (press Run, no arguments, about 4 minutes). Output in `classifier_output/`.
The only goal is to predict the regime. Hedging errors are not used, in training or in the evaluation.

## Result

**The network predicts the regime well, but it does so by reading how close today's signal is to the threshold.** It adds nothing beyond that distance, and a logistic regression does as well.

Main label (VIX rule), 1,752 test days, 18% turbulent:

| | AUC | Precision | Recall | F1 | Brier score | Starts of turbulence caught (of 42) |
|---|---|---|---|---|---|---|
| Network | 0.983 | 79% | 94% | 0.86 | 0.038 | 24 |
| Logistic regression | 0.984 | 77% | 94% | 0.85 | 0.036 | 24 |
| Tomorrow = today | 0.918 | 86% | 86% | 0.86 | 0.045 | 0 |
| Always calm | 0.500 | none | 0% | 0 | 0.177 | 0 |
| Distance today (signal / threshold) | 0.986 | as tomorrow = today | | | | 24 with as many alerts |

- **Against "tomorrow = today":** the F1 is the same (difference −0.01, 90% interval −0.03 to 0.01). The network finds more turbulent days and gives more false alarms. Its probabilities are better (lower Brier score, interval of the difference −0.011 to −0.003).
- **Where it helps:** on days that are calm today, "tomorrow = today" never sees a change coming. The network raises 61 alerts on those 1,442 days and catches 24 of the 42 starts; the other 37 alerts are false. So about 4 alerts in 10 are right.
- **The strict baseline:** ranking the days by today's VIX divided by its threshold gives an AUC of 0.986. The network is slightly below (interval −0.005 to −0.001). With 61 alerts, this simple ranking also catches 24 starts.
- **It does not see the end of turbulence:** with the 0.5 cut it misses all 42 days on which the market returns to calm.

## The label

Day t is turbulent if its signal is above the 80th percentile of the previous 756 trading days, as in `regime_detection.py`. One model per label:

| Label | Network AUC | Network F1 | Tomorrow = today, AUC | Tomorrow = today, F1 | Starts caught, network |
|---|---|---|---|---|---|
| **VIX (main)** | 0.983 | 0.86 | 0.918 | 0.86 | 24 of 42 |
| Vol-of-vol | 0.990 | 0.90 | 0.965 | 0.94 | 12 of 21 |
| Realised volatility | 0.996 | 0.93 | 0.980 | 0.97 | 7 of 11 |
| Combined (at least two of three) | 0.991 | 0.90 | 0.968 | 0.95 | 10 of 18 |

**Why the VIX is the main label.** Vol-of-vol and realised volatility are computed over 21 days, so tomorrow's value shares 20 of its 21 days with today's. Their higher AUC is mostly this overlap. The VIX has no such window, and its regime changes more often, which gives more changes to test on. On the other three labels, "tomorrow = today" has a clearly better F1 than the network.

**Is the label the same thing as an input?** Not the same, but close: the input is the VIX of day t-1, the label uses the VIX of day t, and the VIX moves slowly. This explains most of the high AUC. When the signal behind the label is removed from the inputs, the network's AUC becomes 0.93 (VIX), 0.93 (vol-of-vol), 0.97 (realised volatility) and 0.78 (combined, where all three signals are removed).

**One adaptation in training.** The rule needs three years of history, so no label exists before December 2012, while the first training window is 2010 to 2012. In training, a day is turbulent if its signal is above the 80th percentile of the 36-month training window itself. This percentile is known when the network is trained, and it is close to the threshold used in the test month. The test always uses the original rule. For 2016 to 2019, where both are possible, training on the original labels gives a similar AUC (0.981 instead of 0.983 for the VIX).

## The models

- **Inputs, known at the close of day t-1:** SPY log return, |Δ|, Δ², DTE, VIX, vol-of-vol, realised volatility. The regime belongs to the day and not to the single option, so |Δ|, Δ² and DTE are averages over the options quoted that day.
- **Network:** one hidden layer of 8 tanh units and a sigmoid output, averaged over 5 random starts.
- **Logistic regression:** this is exactly the router ρ(v; τ, s) = 1 / (1 + exp(−s(v − τ))), where v is a weighted sum of the inputs. `weights.csv` has s and τ for each month.
- **Class weights:** calm and turbulent days count the same in training. This inflates the probability of turbulence, so the code keeps two numbers: the raw output, which calls a day turbulent above 0.5, and a corrected probability, used in the charts and in the Brier score.
- **Protocol of Task 1:** 36 training months, next month as test, 84 times. Median and standard deviation come from the training window. The script scrambles all future data and checks that weights and predictions do not change.

## What it learned, in simple words

1. **For the VIX label it looks almost only at the VIX.** One standard deviation more of VIX adds about 3.7 to the log-odds of a turbulent tomorrow, and the effect is positive in all 84 trainings.
2. **The SPY return and DTE count almost nothing.**
3. **|Δ| and Δ² have opposite effects that mostly cancel out.** They are nearly the same number, so their weights should not be interpreted. Without the option averages the AUC is the same or slightly higher (0.985 for the VIX).
4. **Each label relies on its own signal:** vol-of-vol for vol-of-vol, realised volatility for realised volatility, all three for the combined label.

## Calibration

Near 0% and near 100% the probabilities are reliable, and most days are there. In between they are less precise: with the VIX label, days given about 30% were turbulent 47% of the time. Those groups have only 20 to 150 days each.

## Limits

- There are few changes of regime: 42 starts for the VIX and only 11 for realised volatility. The numbers on starts are uncertain.
- Turbulent days are concentrated in 2014 to 2016 and 2018 to 2019. With the VIX rule, 2013 and 2017 have none.
- One day ahead is an easy horizon, because regimes last. A longer one, such as 5 or 21 days, would be a harder and more useful test of the network.
- The network size and penalties were fixed before looking at the results. Other choices in `sensitivity.csv` change the AUC by 0.005 at most.

## Files

`1_probability.png` (prediction and true regime over time), `2_roc.png`, `3_calibration.png`, `4_weights.png`; `scores.csv` (all metrics), `scores_probability_cut.csv` (cut at 50% of the corrected probability), `intervals.csv` (90% block-bootstrap intervals), `sensitivity.csv`, `weights.csv`, `daily.csv`.
