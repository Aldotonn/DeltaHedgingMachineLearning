"""
Task 1 additions: the three features of Bloch-Jafarov (eq. 6.39) that the brief's list leaves out.

Same timing convention as task1_preprocessing.py: a row quoted at the close of day t-1 holds
features known at that close, and the target IV_DELTA = IV(t) - IV(t-1).

    IV_DELTA_LAST   IV change of the same contract from t-2 to t-1
    DOWNSIDE_VOL    square root of the mean of min(r, 0)^2 over the last 21 SPY log returns
    ROLLING_SKEW    skewness of the last 21 SPY log returns

IV_DELTA_LAST needs a quote for the contract on the previous quote date, so rows without one are
dropped. That defines the common sample every table should use.

    from extended_features import load_extended_panel, rolling_split, FEATURES_EXT, make_tensors_ext
    panel = load_extended_panel()
    for month, train, test in rolling_split(panel[panel.cp == 'C']): ...

Use rolling_split, not chronological_split of Task 1: the extra features remove January 2010, so
counting 36 months of data would skip the test month January 2013 and leave 83 tests.

Usage: python extended_features.py [path_to_parquet] [--out DIR]
Runs the look-ahead check and writes sample_report.csv and feature_summary.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from task1_preprocessing import DATA, FEATURES, HERE, TARGET, TEST_MONTHS, TRAIN_MONTHS, build_panel

RETURN_DAYS, RETURN_MIN_DAYS = 21, 10
MAX_GAP_DAYS = 7                                # longer gaps are holes in the vendor data, not weekends
NEW_FEATURES = ['IV_DELTA_LAST', 'DOWNSIDE_VOL', 'ROLLING_SKEW']
FEATURES_EXT = FEATURES + NEW_FEATURES
FIRST_TEST = pd.Period('2013-01', 'M')


def previous_iv_change(raw):
    """IV_DELTA of the previous quote date, re-dated to the close at which it becomes known."""
    d = raw[['QUOTE_DATE', 'option_id', TARGET]].copy()
    d['QUOTE_DATE'] = pd.to_datetime(d.QUOTE_DATE)
    d['option_id'] = d.option_id.astype(str)
    dates = pd.DatetimeIndex(d.QUOTE_DATE.unique()).sort_values()
    following = pd.Series(dates[1:], index=dates[:-1])
    known_at = d.QUOTE_DATE.map(following)
    ok = (known_at - d.QUOTE_DATE).dt.days <= MAX_GAP_DAYS
    d['QUOTE_DATE'] = known_at
    return d[ok].rename(columns={TARGET: 'IV_DELTA_LAST'}).dropna()


def return_features(panel):
    """Daily downside volatility and skewness of SPY log returns completed by the close."""
    r = panel.groupby('QUOTE_DATE').SPY_LOG_RET.first().sort_index()
    window = dict(window=RETURN_DAYS, min_periods=RETURN_MIN_DAYS)
    return pd.DataFrame({'DOWNSIDE_VOL': np.sqrt((r.clip(upper=0)**2).rolling(**window).mean()),
                         'ROLLING_SKEW': r.rolling(**window).skew()})


def extend(raw):
    """Raw vendor panel -> (panel with the nine features, sample report)."""
    panel, _ = build_panel(raw)
    n = len(panel)
    panel['option_id'] = panel.option_id.astype(str)
    panel = panel.merge(previous_iv_change(raw), on=['QUOTE_DATE', 'option_id'], how='left', validate='1:1')
    panel = panel.join(return_features(panel), on='QUOTE_DATE')
    ready = panel.dropna(subset=NEW_FEATURES).reset_index(drop=True)
    sides = ready.cp.value_counts()
    report = pd.DataFrame([('Task 1 panel', n), ('contract also quoted on the previous date', len(ready)),
                           ('of which calls', sides['C']), ('of which puts', sides['P'])],
                          columns=['step', 'rows'])
    return ready, report


def load_extended_panel(path=DATA):
    return extend(pd.read_parquet(path))[0]


def rolling_split(df, train_months=TRAIN_MONTHS, test_months=TEST_MONTHS):
    """Yield (test month, train, test) for January 2013 to December 2019, by calendar month.

    As in Task 1, training rows whose target is only known inside the test month are dropped."""
    for month in pd.period_range(FIRST_TEST, periods=test_months, freq='M'):
        train = df[df.YM.between(month - train_months, month - 1) & (df.TARGET_DATE < month.start_time)]
        yield month, train, df[df.YM == month]


def make_tensors_ext(train, test, features=FEATURES_EXT):
    """Standardise with the median and std of the training window only."""
    centre, scale = train[features].median(), train[features].std()
    X_train, X_test = (((d[features] - centre) / scale).to_numpy('float32') for d in (train, test))
    return X_train, train[TARGET].to_numpy('float32'), X_test, test[TARGET].to_numpy('float32')


def check_no_look_ahead(raw, panel, cutoffs=('2012-06-29', '2015-08-24', '2018-02-05')):
    """Scramble everything unknown at each cutoff: features up to it must not change."""
    rng = np.random.default_rng(0)
    dates = pd.to_datetime(raw.QUOTE_DATE)
    cols = ['QUOTE_DATE', 'option_id'] + FEATURES_EXT
    for cutoff in pd.to_datetime(list(cutoffs)):
        fake = raw.copy()
        future, unknown = (dates > cutoff).to_numpy(), (dates >= cutoff).to_numpy()
        for col in ['IV', 'DELTA', 'VIX', 'SPY_LOG_RET', 'UNDERLYING_LAST', 'MID']:
            fake.loc[future, col] = rng.permutation(fake.loc[future, col].to_numpy())
        fake.loc[unknown, TARGET] = rng.normal(size=unknown.sum())
        before, after = (p.loc[p.QUOTE_DATE <= cutoff, cols] for p in (panel, extend(fake)[0]))
        pd.testing.assert_frame_equal(before, after)


def check_previous_change(raw, panel):
    """IV_DELTA_LAST must equal IV(t-1) - IV(t-2) recomputed from the quoted IVs."""
    d = raw[['QUOTE_DATE', 'option_id', 'IV']].copy()
    d['QUOTE_DATE'], d['option_id'] = pd.to_datetime(d.QUOTE_DATE), d.option_id.astype(str)
    dates = pd.DatetimeIndex(d.QUOTE_DATE.unique()).sort_values()
    previous = pd.Series(dates[:-1], index=dates[1:])
    m = panel.assign(PREV=panel.QUOTE_DATE.map(previous)).merge(
        d.rename(columns={'QUOTE_DATE': 'PREV', 'IV': 'IV_PREV'}), on=['PREV', 'option_id'])
    assert len(m) == len(panel)
    assert np.allclose(m.IV - m.IV_PREV, m.IV_DELTA_LAST, atol=2e-5)


def main():
    ap = argparse.ArgumentParser(description='Task 1 additions: three extra features')
    ap.add_argument('data', nargs='?', default=DATA)
    ap.add_argument('--out', type=Path, default=HERE / 'extended_output')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(args.data)
    panel, report = extend(raw)
    check_previous_change(raw, panel)
    check_no_look_ahead(raw, panel)
    for _, side in panel.groupby('cp'):
        splits = [(len(a), len(b), a.TARGET_DATE.max() < b.QUOTE_DATE.min()) for _, a, b in rolling_split(side)]
        assert len(splits) == TEST_MONTHS and all(a and b and ok for a, b, ok in splits)
    summary = panel.groupby('cp')[FEATURES_EXT + [TARGET]].corr()[TARGET].unstack(0).loc[FEATURES_EXT]
    report.to_csv(args.out / 'sample_report.csv', index=False)
    summary.rename(columns={'C': 'corr_with_target_calls', 'P': 'corr_with_target_puts'}).to_csv(
        args.out / 'feature_summary.csv', index_label='feature')
    print(report.to_string(index=False), '\n\nCorrelation with the target\n', summary.round(3).to_string())
    print('\nLook-ahead and consistency checks passed.')


if __name__ == '__main__':
    main()
