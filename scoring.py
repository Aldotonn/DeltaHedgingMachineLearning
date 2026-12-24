"""
One scoring function for every table of the project.

For each test month m: gain_m = 1 - SSE_model(m) / SSE_benchmark(m).
    Gain_mean      average of gain_m (every month counts the same)
    Gain_HW        1 - sum SSE_model / sum SSE_benchmark (wild months count more)
    positive_rate  share of months with gain_m > 0
    negative_rate  share of months with gain_m < 0
    negative_avg   average gain_m over the negative months
"""
import numpy as np
import pandas as pd


def monthly_sse(month, error):
    """Sum of squared errors per month."""
    return pd.Series(np.square(np.asarray(error, float))).groupby(np.asarray(month)).sum()


def score(sse_model, sse_benchmark):
    """Two series indexed by test month -> the five numbers above."""
    gain = 1 - sse_model / sse_benchmark
    negative = gain[gain < 0]
    return pd.Series({'Gain_mean': gain.mean(), 'Gain_HW': 1 - sse_model.sum() / sse_benchmark.sum(),
                      'positive_rate': (gain > 0).mean(), 'negative_rate': (gain < 0).mean(),
                      'negative_avg': negative.mean() if len(negative) else 0.0, 'months': len(gain)})


def score_table(sse, benchmark):
    """sse: DataFrame, one row per test month and one column per model."""
    return pd.DataFrame({m: score(sse[m], sse[benchmark]) for m in sse if m != benchmark}).T
