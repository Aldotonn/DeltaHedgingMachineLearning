"""
Task 2, step 1: three rules that label each day calm or turbulent, compared with the
Hull-White forecast error.

Signals, all known at the close of day t:
  vix : closing level of the VIX
  vov : vol-of-vol v_t = std over 21 days of the daily change in average IV (task1_preprocessing.py)
  rv  : realised volatility = std over 21 days of the SPY log returns, annualised, in %

Same rule for the three:
  day t is turbulent if signal(t) > threshold(t), where
  threshold(t) = 80th percentile of that signal over the 756 trading days before t.

The error attached to day t is made on the move from t to t+1 (walk-forward forecasts of
hw_forecast.py), so the regime is always known before the error it is compared with.

Usage: python regime_detection.py [path_to_parquet] [--out DIR] [--percentile 0.8]
Writes three charts and the comparison tables to regime_output/.
"""
import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from hw_baseline import load_pairs
from hw_forecast import BLUE, INK, INK2, ORANGE, SIDES, TARGETS, WINDOW, add_targets, save, walk_forward
from task1_preprocessing import vol_of_vol, filter_panel

HERE = Path(__file__).resolve().parent
PERCENTILE = 0.80
RV_DAYS = 21
MIN_HISTORY = 700                               # signal days required before a threshold is set

# signal -> (name, unit, chart file)
METHODS = {
    'vix': ('VIX level', 'index points', '1_regime_vix.png'),
    'vov': ('Vol-of-vol', 'IV points', '2_regime_vol_of_vol.png'),
    'rv': ('Realised volatility of SPY', '% per year', '3_regime_realised_vol.png'),
}
EPISODES = {
    'Aug 2015 (China)': ('2015-08-21', '2015-09-30'),
    'Early 2016': ('2016-01-04', '2016-02-29'),
    'Brexit': ('2016-06-24', '2016-07-08'),
    'Feb 2018 (short-vol)': ('2018-02-05', '2018-03-02'),
    'Q4 2018': ('2018-10-10', '2018-12-31'),
    'All of 2017 (calm)': ('2017-01-01', '2017-12-31'),
}


# ---------------------------------------------------------------- signals and rule
def daily_signals(raw):
    """One row per open market day, one column per signal."""
    df = raw.copy()
    df['QUOTE_DATE'] = pd.to_datetime(df.QUOTE_DATE)
    panel, _ = filter_panel(df)                 # same filters as Task 1; also drops closed-market days
    day = panel.groupby('QUOTE_DATE')
    return pd.DataFrame({
        'vix': day.VIX.first(),
        'vov': vol_of_vol(panel) * 100,
        'rv': day.SPY_LOG_RET.first().rolling(RV_DAYS).std() * np.sqrt(252) * 100,
    })


def thresholds(signals, percentile=PERCENTILE):
    """Percentile of each signal over the WINDOW days before t (day t itself is excluded)."""
    return signals.shift(1).rolling(WINDOW, min_periods=MIN_HISTORY).quantile(percentile)


def regimes(signals, percentile=PERCENTILE):
    """True = turbulent. Days without a threshold are left out."""
    limit = thresholds(signals, percentile).dropna()
    return signals.loc[limit.index] > limit


def check_no_look_ahead(raw, turbulent, cutoffs=('2013-06-28', '2015-08-24', '2018-02-05')):
    """Scramble what is unknown at the close of each cutoff: regimes up to it must not change."""
    rng = np.random.default_rng(0)
    dates = pd.to_datetime(raw.QUOTE_DATE)
    for cutoff in pd.to_datetime(list(cutoffs)):
        fake = raw.copy()
        future, unknown = (dates > cutoff).to_numpy(), (dates >= cutoff).to_numpy()
        for col in ['VIX', 'SPY_LOG_RET', 'IV', 'DELTA']:
            fake.loc[future, col] = rng.permutation(fake.loc[future, col].to_numpy())
        fake.loc[unknown, 'IV_DELTA'] = rng.normal(size=unknown.sum())
        pd.testing.assert_frame_equal(turbulent.loc[:cutoff], regimes(daily_signals(fake)).loc[:cutoff])


# ---------------------------------------------------------------- errors
def daily_errors(path):
    """Per target, side and day: number of options, squared error with and without the model."""
    p = add_targets(load_pairs(path))
    rows = []
    for target, (scale, _, _) in TARGETS.items():
        pred, _ = walk_forward(p, target)
        ok = pred.notna()
        d = pd.DataFrame({'day': p.QUOTE_DATE, 'cp': p.cp, 'n': 1,
                          'sse': ((p[f'y_{target}'] - pred) * scale)**2,
                          'sse_no_model': (p[f'y_{target}'] * scale)**2})[ok]
        g = d.groupby(['cp', 'day'])[['n', 'sse', 'sse_no_model']].sum().reset_index()
        rows.append(g.assign(target=target))
    return pd.concat(rows, ignore_index=True)


def rmse(d, col='sse'):
    return np.sqrt(d[col].sum() / d.n.sum())


# ---------------------------------------------------------------- tables
def compare(errors, turbulent):
    """Error in the two regimes, per method, target and side."""
    rows = []
    for method in METHODS:
        for (target, cp), d in errors.groupby(['target', 'cp']):
            on = d.day.map(turbulent[method]).astype(bool)
            t, c = d[on], d[~on]
            daily = d.sse / d.n
            worst = daily >= daily.quantile(0.9)
            rows.append({
                'method': METHODS[method][0], 'target': target, 'unit': TARGETS[target][1], 'side': SIDES[cp],
                'turbulent_days': on.mean(),
                'rmse_calm': rmse(c), 'rmse_turbulent': rmse(t), 'ratio': rmse(t) / rmse(c),
                'gain_calm': 1 - c.sse.sum() / c.sse_no_model.sum(),
                'gain_turbulent': 1 - t.sse.sum() / t.sse_no_model.sum(),
                'worst_days_caught': on[worst].mean(),      # share of the 10% worst days flagged
            })
    return pd.DataFrame(rows)


def episode_table(turbulent):
    """Share of the days of each known episode flagged as turbulent, and number of regime spells."""
    out = {name: turbulent.loc[a:b].mean() for name, (a, b) in EPISODES.items()}
    out['Separate turbulent spells'] = (turbulent & ~turbulent.shift(fill_value=False)).sum()
    return pd.DataFrame(out).rename(index={m: v[0] for m, v in METHODS.items()}).rename_axis('method')


def sensitivity(errors, signals, levels=(0.70, 0.75, 0.80, 0.85, 0.90)):
    """Does the ranking of the methods depend on the chosen percentile?"""
    tables = []
    for q in levels:
        on = regimes(signals, q).reindex(errors.day.unique())
        tables.append(compare(errors, on).assign(percentile=q))
    cols = ['percentile', 'method', 'target', 'side', 'turbulent_days', 'ratio', 'worst_days_caught']
    return pd.concat(tables)[cols]


def bootstrap_ratio(errors, turbulent, target='hedge', block=21, reps=2000):
    """90% intervals for the turbulent / calm RMSE ratio, calls and puts together, and for the
    difference from the VIX rule. Blocks of consecutive days are resampled, since errors cluster."""
    d = errors[errors.target == target].groupby('day')[['n', 'sse']].sum()
    on = turbulent.loc[d.index].to_numpy()
    n, sse = d.n.to_numpy(), d.sse.to_numpy()

    def ratios(i):
        w, e, s = on[i], sse[i][:, None], n[i][:, None]
        return np.sqrt((e * w).sum(0) / (s * w).sum(0) / ((e * ~w).sum(0) / (s * ~w).sum(0)))

    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(d) - block + 1, (reps, int(np.ceil(len(d) / block))))
    draws = np.array([ratios((s[:, None] + np.arange(block)).ravel()[:len(d)]) for s in starts])
    diff = draws - draws[:, [0]]
    return pd.DataFrame({
        'method': [METHODS[m][0] for m in turbulent], 'ratio': ratios(np.arange(len(d))),
        'ratio_low': np.quantile(draws, .05, 0), 'ratio_high': np.quantile(draws, .95, 0),
        'minus_vix_low': np.quantile(diff, .05, 0), 'minus_vix_high': np.quantile(diff, .95, 0)})


# ---------------------------------------------------------------- charts
def shade(ax, on):
    """Colour the background of the turbulent days; a day lasts until the next one."""
    ends = on.index[1:].append(on.index[-1:] + pd.Timedelta(days=1))
    spell = (on != on.shift()).cumsum()
    for _, i in on[on].groupby(spell[on]).groups.items():
        ax.axvspan(i[0], ends[on.index.get_loc(i[-1])], color=ORANGE, alpha=.28, lw=0)


def plot_method(method, errors, signals, limit, turbulent, percentile, path):
    name, unit, _ = METHODS[method]
    on = turbulent[method]
    err = errors[errors.target == 'hedge']
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, layout='constrained')
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.90), h_pad=0.08)
    fig.text(0.012, 0.968, f'Hull-White error and regime: {name}', fontsize=14, fontweight='bold')
    fig.text(0.012, 0.938, f'Turbulent = {name} above the {percentile:.0%} percentile of its previous '
             f'{WINDOW} trading days ({on.mean():.0%} of days).'.replace('% percentile', 'th percentile'),
             fontsize=10, color=INK2)

    for ax, cp in zip(axes, SIDES):
        d = err[err.cp == cp].set_index('day')
        flag = on.loc[d.index]
        ax.plot(d.index, np.sqrt(d.sse / d.n), color=BLUE, lw=1)
        ax.set_title(f'{SIDES[cp]}: hedging error      RMSE calm {rmse(d[~flag]):.1f}, '
                     f'turbulent {rmse(d[flag]):.1f} bp of S')
        ax.set_ylabel('Daily RMSE (bp of S)')
    top = max(ax.get_ylim()[1] for ax in axes[:2])
    for ax in axes[:2]:
        ax.set_ylim(0, top)                     # calls and puts on the same scale

    axes[2].plot(on.index, signals.loc[on.index, method], color=INK, lw=1.2, label=name)
    axes[2].plot(on.index, limit.loc[on.index, method], color=INK2, lw=1.5, ls=(0, (5, 3)), label='Threshold')
    axes[2].set_title(f'Signal: {name}')
    axes[2].set_ylabel(unit)
    axes[2].set_ylim(bottom=0)
    axes[2].legend(loc='upper left', ncols=2)

    for ax in axes:
        shade(ax, on)
        ax.grid(axis='x', visible=False)
    axes[2].set_xlim(on.index[0], on.index[-1])
    axes[2].xaxis.set_major_locator(mdates.YearLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, label='Hull-White daily error'),
                        Patch(color=ORANGE, alpha=.28, lw=0, label='Turbulent regime')],
               loc='upper right', bbox_to_anchor=(0.995, 0.995), ncols=2)
    save(fig, path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Regime rules compared with the Hull-White error')
    ap.add_argument('data', nargs='?', default=HERE / 'option_dataset.parquet.gzip')
    ap.add_argument('--out', type=Path, default=HERE / 'regime_output')
    ap.add_argument('--percentile', type=float, default=PERCENTILE)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(args.data)
    signals = daily_signals(raw)
    check_no_look_ahead(raw, regimes(signals))
    limit, turbulent = thresholds(signals, args.percentile), regimes(signals, args.percentile)

    errors = daily_errors(args.data)
    errors = errors[errors.day.isin(turbulent.index)]       # drops 2018-12-05, market closed
    turbulent = turbulent.loc[turbulent.index.isin(errors.day)]

    comparison = compare(errors, turbulent)
    episodes = episode_table(turbulent)
    ratios = bootstrap_ratio(errors, turbulent)
    comparison.to_csv(args.out / 'comparison.csv', index=False)
    episodes.to_csv(args.out / 'episodes.csv')
    ratios.to_csv(args.out / 'ratio_intervals.csv', index=False)
    sensitivity(errors, signals).to_csv(args.out / 'sensitivity.csv', index=False)
    daily = signals.join(limit, rsuffix='_threshold').join(turbulent, rsuffix='_turbulent', how='right')
    daily.rename_axis('date').to_csv(args.out / 'regimes_daily.csv')
    for method, (_, _, file) in METHODS.items():
        plot_method(method, errors, signals, limit, turbulent, args.percentile, args.out / file)

    pd.set_option('display.width', 220, 'display.max_columns', 20)
    print(f'{len(turbulent):,} days, {turbulent.index[0]:%Y-%m-%d} to {turbulent.index[-1]:%Y-%m-%d}')
    print(comparison.round(3).to_string(index=False))
    print(episodes.T.round(2).to_string())
    print(ratios.round(2).to_string(index=False))
    print(f'Look-ahead checks passed. Tables and charts saved in {args.out}')


if __name__ == '__main__':
    main()
