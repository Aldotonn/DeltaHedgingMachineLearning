"""
Task 1: data preprocessing, feature engineering and chronological splitting.

Timing convention. A row quoted at the close of day t-1 holds
    X(t-1)     six features, all known at that close
    y = dIV    IV(t) - IV(t-1), the one-day-ahead change (vendor column IV_DELTA)
SPY_LOG_RET is the return from t-2 to t-1, so it is a legitimate feature.
IV_DELTA and IV_LOG_RET look one day ahead: they must never enter X on their own row.

Use from the next tasks:
    from task1_preprocessing import load_panel, chronological_split, make_tensors
    panel = load_panel()
    for month, train, test in chronological_split(panel[panel.cp == 'C']):
        X_train, y_train, X_test, y_test = make_tensors(train, test)

Usage: python task1_preprocessing.py [path_to_parquet] [--out DIR]
Runs the pipeline and the look-ahead checks, writes filter_report.csv and splits.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / 'option_dataset.parquet.gzip'

MIN_DTE = 14                                    # keep DTE > 14
DELTA_MIN, DELTA_MAX = 0.05, 0.95               # keep 0.05 <= |delta| <= 0.95
VOV_DAYS, VOV_MIN_DAYS = 21, 10                 # vol-of-vol window (about one month) and warm-up
TRAIN_MONTHS, TEST_MONTHS = 36, 84

FEATURES = ['SPY_LOG_RET', 'ABS_DELTA', 'DELTA_SQ', 'DTE', 'VIX', 'VOL_OF_VOL']
TARGET = 'IV_DELTA'


# ---------------------------------------------------------------- filters
def filter_panel(df):
    """Apply the filters in sequence. Returns (filtered panel, rows removed by each step)."""
    steps = [
        ('DTE > 14', lambda d: d.DTE > MIN_DTE),
        ('0.05 <= |delta| <= 0.95', lambda d: d.DELTA.abs().between(DELTA_MIN, DELTA_MAX)),
        ('bid <= ask (no crossed quotes)', lambda d: d.BidAskSpread >= 0),
        # VIX is missing only on 2012-10-29, 2012-10-30 and 2018-12-05: US market closed, stale quotes
        ('market open (VIX available)', lambda d: d.VIX.notna()),
    ]
    report = [('raw panel', 0, len(df))]
    for name, rule in steps:
        kept = df[rule(df)]
        report.append((name, len(df) - len(kept), len(kept)))
        df = kept
    return df.copy(), pd.DataFrame(report, columns=['step', 'removed', 'rows_left'])


# ---------------------------------------------------------------- features
def vol_of_vol(df):
    """v_t: rolling std of the daily change in the average implied vol of the panel.

    IV_DELTA on day s is only observed at the close of s+1, hence the shift: the value
    dated t uses IV changes completed by the close of t."""
    daily_change = df.groupby('QUOTE_DATE').IV_DELTA.mean().sort_index().shift(1)
    return daily_change.rolling(VOV_DAYS, min_periods=VOV_MIN_DAYS).std()


def add_features(df):
    df = df.copy()
    df['ABS_DELTA'] = df.DELTA.abs()            # direction-invariant: same scale for calls and puts
    df['DELTA_SQ'] = df.DELTA**2
    df['VOL_OF_VOL'] = df.QUOTE_DATE.map(vol_of_vol(df))
    return df


def build_panel(raw):
    """Raw vendor panel -> (model-ready panel, filter report)."""
    df = raw.copy()
    df['QUOTE_DATE'] = pd.to_datetime(df.QUOTE_DATE)
    df['cp'] = df.option_id.astype(str).str[0]
    # day on which the target becomes known: next date in the dataset (last date: next business day)
    dates = pd.DatetimeIndex(df.QUOTE_DATE.unique()).sort_values()
    next_date = pd.Series(dates[1:].append(dates[-1:] + pd.offsets.BDay()), index=dates)
    df['TARGET_DATE'] = df.QUOTE_DATE.map(next_date)

    df, report = filter_panel(df)
    df = add_features(df)
    ready = df.dropna(subset=FEATURES + [TARGET])
    report.loc[len(report)] = ('vol-of-vol warm-up', len(df) - len(ready), len(ready))
    ready = ready.sort_values(['QUOTE_DATE', 'option_id']).reset_index(drop=True)
    ready['YM'] = ready.QUOTE_DATE.dt.to_period('M')
    return ready, report


def load_panel(path=DATA):
    return build_panel(pd.read_parquet(path))[0]


# ---------------------------------------------------------------- split
def chronological_split(df, train_months=TRAIN_MONTHS, test_months=TEST_MONTHS):
    """Yield (test month, train set, test set), rolling forward one month at a time.

    Training rows whose target is only known inside the test month are dropped."""
    months = sorted(df.YM.unique())
    for i in range(train_months, min(len(months), train_months + test_months)):
        month = months[i]
        train = df[df.YM.between(months[i - train_months], months[i - 1])
                   & (df.TARGET_DATE < month.start_time)]
        yield month, train, df[df.YM == month]


def make_tensors(train, test):
    """Standardise X with the median and std of the training window only.

    Returns float32 arrays X_train (n, 6), y_train (n,), X_test (m, 6), y_test (m,)."""
    centre, scale = train[FEATURES].median(), train[FEATURES].std()
    X_train, X_test = (((d[FEATURES] - centre) / scale).to_numpy('float32') for d in (train, test))
    return X_train, train[TARGET].to_numpy('float32'), X_test, test[TARGET].to_numpy('float32')


# ---------------------------------------------------------------- checks
def check_no_look_ahead(raw, panel, cutoffs=('2012-06-29', '2015-08-24', '2018-02-05')):
    """Scramble everything unknown at the close of each cutoff: features up to it must not change."""
    rng = np.random.default_rng(0)
    dates = pd.to_datetime(raw.QUOTE_DATE)
    for cutoff in pd.to_datetime(list(cutoffs)):
        fake = raw.copy()
        future = (dates > cutoff).to_numpy()
        for col in ['IV', 'DELTA', 'VIX', 'SPY_LOG_RET', 'UNDERLYING_LAST', 'MID']:
            fake.loc[future, col] = rng.permutation(fake.loc[future, col].to_numpy())
        unknown = (dates >= cutoff).to_numpy()  # the target of the cutoff day is also unknown
        fake.loc[unknown, TARGET] = rng.normal(size=unknown.sum())
        cols = ['QUOTE_DATE', 'option_id'] + FEATURES
        before, after = (p.loc[p.QUOTE_DATE <= cutoff, cols] for p in (panel, build_panel(fake)[0]))
        pd.testing.assert_frame_equal(before, after)


def split_table(panel):
    """One row per test month and option type; also asserts the chronology of every split."""
    rows = []
    for cp, name in {'C': 'Call', 'P': 'Put'}.items():
        for month, train, test in chronological_split(panel[panel.cp == cp]):
            assert train.YM.nunique() == TRAIN_MONTHS
            assert train.TARGET_DATE.max() < test.QUOTE_DATE.min()
            X_train, y_train, X_test, y_test = make_tensors(train, test)
            assert all(np.isfinite(a).all() for a in (X_train, y_train, X_test, y_test))
            rows.append((name, month, train.QUOTE_DATE.min(), train.QUOTE_DATE.max(), len(train),
                         test.QUOTE_DATE.min(), test.QUOTE_DATE.max(), len(test)))
    return pd.DataFrame(rows, columns=['side', 'test_month', 'train_start', 'train_end', 'n_train',
                                       'test_start', 'test_end', 'n_test'])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Task 1: filters, features and rolling splits')
    ap.add_argument('data', nargs='?', default=DATA)
    ap.add_argument('--out', type=Path, default=HERE / 'task1_output')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(args.data)
    panel, report = build_panel(raw)
    splits = split_table(panel)
    check_no_look_ahead(raw, panel)
    report.to_csv(args.out / 'filter_report.csv', index=False)
    splits.to_csv(args.out / 'splits.csv', index=False)

    print(report.to_string(index=False))
    print(panel[FEATURES + [TARGET]].describe().T.drop(columns='count').round(4).to_string())
    print(splits.groupby('side').agg(test_months=('test_month', 'size'), first=('test_month', 'min'),
                                     last=('test_month', 'max'), min_train=('n_train', 'min'),
                                     max_train=('n_train', 'max'), n_test=('n_test', 'sum')).to_string())
    print('Look-ahead checks passed')


if __name__ == '__main__':
    main()
