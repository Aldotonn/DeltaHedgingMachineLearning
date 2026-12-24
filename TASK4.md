# Task 4: a better delta hedge

Code: `enhanced_hedge.py` (press Run, no arguments, about 25 minutes on 4 cores, after `iv_forecast.py`). Then `task34_report.py` draws the charts. Output in `enhanced_hedge_output/`. Out of sample: 84 test months, 281,174 options also quoted the next day.

## Result

**The gated network has the lowest total hedging error for puts and equals Hull-White for calls, but its lead over Hull-White is not statistically significant. A single day, 7 February 2018, gives two thirds of the lead for puts.**

Gain over the Black-Scholes delta:

| Calls | Gain_mean | Gain_HW | Losing months | Average losing month |
|---|---|---|---|---|
| Hull-White | -0.8% | 7.2% | 48% | -25.3% |
| Half of the Hull-White correction | **5.2%** | 7.1% | **37%** | **-10.1%** |
| Hull-White, ridge + smoothing | 3.2% | **7.5%** | 40% | -17.4% |
| Gated network | 2.6% | 7.2% | 42% | -20.1% |

| Puts | Gain_mean | Gain_HW | Losing months | Average losing month |
|---|---|---|---|---|
| Hull-White | 3.6% | 13.4% | 40% | -23.6% |
| Half of the Hull-White correction | **7.5%** | 10.7% | **29%** | **-9.6%** |
| Hull-White, ridge + smoothing | 4.2% | 11.9% | 39% | -19.4% |
| Gated network | 5.8% | **15.4%** | 38% | -19.7% |

| Calls and puts together | Gain_mean | Gain_HW | Losing months |
|---|---|---|---|
| Hull-White | 2.1% | 10.5% | 42% |
| Half of the Hull-White correction | **6.6%** | 9.0% | **29%** |
| Gated network | 4.8% | **11.7%** | 39% |

- Gated network against Hull-White, total squared error: calls +0.1% (t = 0.1), puts +2.3% (t = 1.2), together +1.2% (t = 1.2).
- Against half of Hull-White: calls +0.2% (t = 0.1), puts +5.2% (t = 1.7), together +2.9% (t = 1.3).
- **No hedge wins on every measure.** The network is best on total error, the fixed half is best on months lost.

## The formula in the brief does not work as written

The brief says to put the forecast Δσ̂ in the place of A_d in δ = Δ_BS + vega · A_d.

- **Units.** A_d is a change of volatility *per dollar* of stock move. Δσ̂ is a change of volatility. They cannot replace each other. The proof: the formula gives a different hedge if prices are quoted in dollars or as a fraction of S.
- **Dividing Δσ̂ by ΔS** repairs the units but uses the move of the day being hedged, which nobody knows when the hedge is set. That is look-ahead bias.

We tested both, with the forecasts of Task 3:

| Gain_HW over Black-Scholes | Calls | Puts |
|---|---|---|
| Brief's formula, prices in dollars | -20.7% | -49.8% |
| Brief's formula, prices divided by S | 0.0% | 0.0% |
| Δσ̂ divided by the realised ΔS (not tradable) | -3.7% | -2.0% |

Even with look-ahead the last one loses. A forecast of Δσ says where volatility goes on its own. The hedge needs to know **how volatility reacts to the stock**.

## What we did instead

The network learns the reaction itself:

    Δσ(t) = A(X(t-1)) · ΔS(t),    A(X) = A_d + G(X) · (A_ML(X) - A_d),    δ = Δ_BS + vega · A(X)

- Everything in δ is known at the close of t-1.
- G · (A_ML - A_d) is the gated residual of Task 3, written per unit of stock move. The hedge always lies between the Hull-White delta and the network's delta.
- Network, features, loss and protocol are those of `TASK3.md`: 5 layers of 32, bounded gate, 3 random starts averaged.

## What we learned

1. **Train on the hedging error, not on volatility.** The same network trained to explain Δσ is much worse: 0.3% instead of 7.2% for calls, 8.0% instead of 15.4% for puts (Gain_HW). A small error in volatility on a high-vega option is a large hedging error, and the volatility loss does not know that.
2. **State dependence needs the network.** Letting A_d depend linearly on the nine features does not help (6.0% and 13.2%).
3. **February 2018 decides the result for puts** (`cumulative_vs_hw.png`). Until the end of 2017 the network and Hull-White are nearly level. 7 February 2018 alone gives 66% of the lead, and 2 February another 15%. Without 7 February the lead is 0.8%.
4. **24 December 2018,** the day that sank the Task 2 router, does not change the ranking of the two for puts. For calls the network goes from +0.1% to -0.1% against Hull-White without it.
5. **The gate is nearly constant,** about 0.67 on average and mostly between 0.63 and 0.70. For calls it helps (7.2% against 6.3% without it), for puts it changes nothing. A plain 0-1 gate gives 6.0% and 15.4%. K=5 is worse: 5.8% and 14.1%.
6. **Shrinking is a strong rival.** Half of Hull-White, with no training at all, loses the fewest months. This agrees with `TASK5.md`.

## Choices to defend

- **The main model is the bounded gate with K=1,** the paper's own setting. It is not the best of the table for puts, where the 0-1 gate is ahead by less than 0.1 points.
- **Inputs are clipped to the training range.** We added this after a trial on August 2015, a test month, so it was not decided blind. Without it the results are the same: 7.2% and 15.3%.
- **Half of Hull-White** was suggested by the Task 5 results on the same test months, so it is a rival to report, not a model to claim.
- **Costs are ignored.** The hedge is rebalanced once a day at closing prices.
- The vendor data has no IV change beyond ±0.4 in log, so the most extreme days may be missing.
