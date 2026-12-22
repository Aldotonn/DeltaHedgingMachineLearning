"""
Task 2, early warning: see the start of turbulence coming, with fewer false alarms.

What changes from the start warnings of regime_classifier.py
  1. Question. Not "does it start tomorrow?" but "does it start within the next 5 trading days?".
     The exact day is mostly chance; early-warning studies use a window before the event.
  2. Cut. The model is trained without class weights, so its output is a probability, and a warning
     needs a probability above 50% (or 30%), i.e. it is given only when it is likely to be right.
  3. Inputs. Five market signals taken from the option panel and from SPY are added.

A start is a day that is turbulent after a calm one, with the rule of regime_detection.py. The model
only looks at days that are calm at t0. Model: logistic regression with a ridge penalty, because a
36-month window contains few starts.

Input sets, all known at t0
  signal : gap between the signal behind the label and its threshold (regime_classifier.py)
  market : gap, plus
    TERM   slope of implied volatility in log maturity, relative to its level (daily regression)
    SKEW   slope of implied volatility in delta, relative to its level (same regression)
    VRP    log(VIX / realised volatility), a proxy of the variance risk premium
    DVIX5  change of log VIX over 5 days
    RET5   SPY log return over 5 days

PROTOCOL (Task 1): train on 36 months, test on the next one, 84 times. A training day is used only if
its 5-day window ends before the test month. Results are also split in 2013-2016, the period used to
choose between input sets, and 2017-2019.

Usage: python regime_early_warning.py [path_to_parquet] [--out DIR]
Run regime_classifier.py first: its warnings are the comparison.
"""
import argparse
from pathlib import Path

from regime_classifier import LABELS, daily_table, header, test_months, year_axis   # sets one thread

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from hw_forecast import AQUA, BLUE, GREY, INK2, ORANGE, save
from regime_detection import PERCENTILE, shade
from task1_preprocessing import TRAIN_MONTHS, filter_panel

HERE = Path(__file__).resolve().parent
HORIZON, PENALTY_C, CUTS = 5, 0.1, (0.5, 0.3)
MARKET = ['TERM', 'SKEW', 'VRP', 'DVIX5', 'RET5']
INPUTS = {'signal': ['GAP'], 'market': ['GAP', *MARKET]}
NAMES = {'signal': 'Signal only', 'market': 'Signal and market inputs'}
LABELS = {k: LABELS[k] for k in ('vov', 'vix')}
PERIODS = {'2013-2019': ('2013', '2019'), '2013-2016': ('2013', '2016'), '2017-2019': ('2017', '2019')}


# ---------------------------------------------------------------- data
def surface_shape(raw):
    """Daily regression IV = level + slope * ln(DTE/30) + skew * d + curvature * d^2, d = call delta - 0.5."""
    df = raw.copy()
    df['QUOTE_DATE'] = pd.to_datetime(df.QUOTE_DATE)
    panel, _ = filter_panel(df)
    d = np.where(panel.DELTA > 0, panel.DELTA, 1 + panel.DELTA) - .5
    X, iv = np.column_stack([np.ones(len(d)), np.log(panel.DTE / 30), d, d**2]), panel.IV.to_numpy()
    fits = {day: np.linalg.lstsq(X[i], iv[i], rcond=None)[0] for day, i in panel.groupby('QUOTE_DATE').indices.items()}
    return pd.DataFrame(fits, index=['level', 'slope', 'skew', 'curvature']).T


def warning_table(raw):
    table, shape = daily_table(raw), surface_shape(raw)
    table['TERM'], table['SKEW'] = shape.slope / shape.level, shape['skew'] / shape.level
    table['VRP'] = np.log(table.VIX / table.RV)
    table['DVIX5'] = np.log(table.VIX).diff(5)
    table['RET5'] = table.SPY_LOG_RET.rolling(5).sum()
    return table


def start_within(on, horizon=HORIZON):
    """1 if turbulence starts in the next `horizon` days, 0 if not, missing if the window is not over."""
    start = (on == 1) & (on.shift() == 0)
    return sum(start.shift(-h, fill_value=False).astype(int) for h in range(1, horizon + 1)).clip(upper=1).where(
        on.shift(-horizon).notna())


# ---------------------------------------------------------------- rolling window
def walk_forward(table, k):
    """Probability of a start within the horizon, for every test day that is calm at t0."""
    rule = table[f'today_{k}'].dropna()
    outcome = start_within(rule)
    out, coefs = [], []
    for month in test_months(table):
        train = table[(table.YM >= month - TRAIN_MONTHS) & (table.YM < month)].dropna(subset=MARKET)
        limit = train[f'signal_{k}'].quantile(PERCENTILE)       # threshold of the window, as in regime_classifier
        on = (train[f'signal_{k}'] > limit).astype(float)
        y = start_within(on)                                    # missing for the last 5 days: they are dropped
        train = train.assign(GAP=np.log(train[f'carried_{k}'] / limit))[(on == 0) & y.notna()]
        y = y[train.index]
        test = table[(table.YM == month) & (table[f'today_{k}'] == 0)]
        if test.empty:
            continue
        test = test.assign(GAP=test[f'gap_{k}'])
        res = pd.DataFrame({'start': outcome.reindex(test.index)})
        for name, cols in INPUTS.items():
            centre, scale = train[cols].median(), train[cols].std()
            Z, Z_test = (((d[cols] - centre) / scale).clip(-5, 5) for d in (train, test))
            fit = LogisticRegression(C=PENALTY_C, max_iter=1000).fit(Z, y)
            res[f'prob_{name}'] = fit.predict_proba(Z_test)[:, 1]
            coefs.append({'test_month': str(month), 'label': k, 'inputs': name, 'n_train': len(y),
                          'positive_days': int(y.sum()), **dict(zip(cols, fit.coef_[0]))})
        out.append(res)
    return pd.concat(out).dropna(subset=['start']), pd.DataFrame(coefs)


# ---------------------------------------------------------------- evaluation
def evaluate(call, d, rule):
    """Warnings, how many were followed by a start within the horizon, and starts announced."""
    right = d.start == 1
    days = rule.index
    position = pd.Series(range(len(days)), index=days)
    starts = days[(rule == 1) & (rule.shift() == 0)]
    starts = starts[(starts > d.index[0]) & (starts <= days[min(position[d.index[-1]] + HORIZON, len(days) - 1)])]
    called = position[d.index[call]].to_numpy()
    announced = [((position[s] - called >= 1) & (position[s] - called <= HORIZON)).any() for s in starts]
    # warnings less than HORIZON days apart are one alarm; it is right if a start follows any of them
    alarm = np.cumsum(np.diff(called, prepend=-99) > HORIZON)
    alarm_right = pd.Series(right[call].to_numpy(), dtype=bool).groupby(alarm).any()
    return {'calm_days': len(d), 'warnings': int(call.sum()), 'right': int((call & right).sum()),
            'precision': right[call].mean() if call.any() else np.nan,
            'starts': len(starts), 'announced': int(np.sum(announced)),
            'alarms': len(alarm_right), 'false_alarms': int((~alarm_right).sum())}


def warnings_table(daily, old, rules):
    rows = []
    for k in LABELS:
        for period, (a, b) in PERIODS.items():
            d = daily[k].loc[a:b]
            previous = old.reindex(d.index)
            calls = {'Before: logistic regression': previous[f'score_logistic_{k}'] > .5,
                     'Before: network': previous[f'score_network_{k}'] > .5}
            calls |= {f'{NAMES[n]}, probability > {c:.0%}': d[f'prob_{n}'] > c for c in CUTS for n in INPUTS}
            for name, call in calls.items():
                rows.append({'label': k, 'period': period, 'rule': name, **evaluate(call, d, rules[k])})
    return pd.DataFrame(rows)


def starts_table(daily, rules):
    """Every start of the test period with the highest probability given in the days before it."""
    rows = []
    for k in LABELS:
        rule = rules[k].loc[daily[k].index[0]:]
        for s in rule.index[(rule == 1) & (rule.shift() == 0)]:
            i = rule.index.get_loc(s)
            before = daily[k].reindex(rule.index[max(i - HORIZON, 0):i])
            length = int((rule.iloc[i:] == 1).cummin().sum())
            rows.append({'label': k, 'start': s.date(), 'turbulent_days': length,
                         **{f'highest_{n}': before[f'prob_{n}'].max() for n in INPUTS}})
    return pd.DataFrame(rows)


def ranking_table(daily, block=21, reps=1000):
    """AUC and average precision, and 90% block-bootstrap interval of the gain from the market inputs."""
    rng, rows = np.random.default_rng(0), []
    for k in LABELS:
        for period, (a, b) in PERIODS.items():
            d = daily[k].loc[a:b]
            y, p = d.start.to_numpy(), {n: d[f'prob_{n}'].to_numpy() for n in INPUTS}
            first = rng.integers(0, len(d) - block + 1, (reps, int(np.ceil(len(d) / block))))
            draws = [(s[:, None] + np.arange(block)).ravel()[:len(d)] for s in first]
            for name, metric in (('AUC', roc_auc_score), ('average precision', average_precision_score)):
                gain = [metric(y[i], p['market'][i]) - metric(y[i], p['signal'][i]) for i in draws if y[i].any()]
                rows.append({'label': k, 'period': period, 'metric': name, 'share_before_start': y.mean(),
                             **{n: metric(y, p[n]) for n in INPUTS},
                             'gain_low': np.quantile(gain, .05), 'gain_high': np.quantile(gain, .95)})
    return pd.DataFrame(rows)


def check_no_look_ahead(raw, table, cutoff=pd.Timestamp('2018-02-01')):
    """Scramble everything unknown at the close of the cutoff: probabilities up to it must not change."""
    rng = np.random.default_rng(0)
    fake, dates = raw.copy(), pd.to_datetime(raw.QUOTE_DATE)
    future, unknown = (dates > cutoff).to_numpy(), (dates >= cutoff).to_numpy()
    for col in ['VIX', 'SPY_LOG_RET', 'IV', 'DELTA', 'DTE']:
        fake.loc[future, col] = rng.permutation(fake.loc[future, col].to_numpy())
    fake.loc[unknown, 'IV_DELTA'] = rng.normal(size=unknown.sum())
    fake = warning_table(fake)
    for k in LABELS:
        true, scrambled = (walk_forward(t, k)[0].loc[:cutoff].filter(like='prob_') for t in (table, fake))
        pd.testing.assert_frame_equal(true, scrambled)


# ---------------------------------------------------------------- charts
def plot_warnings(daily, rules, path, cut=CUTS[0]):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.4), sharex=True, sharey=True, layout='constrained')
    header(fig, f'Warnings of a start within {HORIZON} trading days',
           f'Signal and market inputs, out of sample. A warning is given on calm days when the probability is above {cut:.0%}.')
    for ax, (k, name) in zip(axes, LABELS.items()):
        d = daily[k]
        prob = d.prob_market.reindex(rules[k].loc[d.index[0]:].index)   # gaps while the market is turbulent
        shade(ax, rules[k].loc[d.index[0]:] == 1)
        ax.plot(prob.index, prob, color=BLUE, lw=1, label='Probability of a start')
        ax.axhline(cut, color=INK2, lw=1, ls=(0, (5, 3)))
        for right, color, label in ((1, AQUA, 'Warning, right'), (0, ORANGE, 'Warning, false')):
            w = d[(d.prob_market > cut) & (d.start == right)]
            ax.plot(w.index, w.prob_market, 'o' if right else 'X', color=color, ms=7, mec='white', mew=.8, label=label)
        ax.set(title=f'{name} regime (shaded: turbulent)', ylabel='Probability', ylim=(-.03, 1.03))
        ax.grid(axis='x', visible=False)
    year_axis(axes[-1], daily['vov'].index)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(0.995, 0.995), ncols=3)
    save(fig, path)


def plot_trade_off(daily, old, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True, layout='constrained')
    header(fig, 'Fewer false alarms cost missed starts', 'Each point of a line is a different cut. '
           'Dotted: random warnings.', top=.87)
    fig.texts[1].set_y(.92)
    for ax, (k, name) in zip(axes, LABELS.items()):
        d, previous = daily[k], old.reindex(daily[k].index)
        ax.axhline(d.start.mean(), color=GREY, lw=1, ls=':')
        for n, color in (('signal', INK2), ('market', BLUE)):
            precision, recall, _ = precision_recall_curve(d.start, d[f'prob_{n}'])
            seen = recall[:-1] >= .03                           # with fewer days the share is only noise
            ax.plot(recall[:-1][seen], precision[:-1][seen], color=color, lw=1.8, label=NAMES[n])
        for m, marker, label in (('logistic', 'o', 'Before: logistic regression'), ('network', 's', 'Before: network')):
            call = previous[f'score_{m}_{k}'] > .5
            ax.plot(d.start[call].sum() / d.start.sum(), d.start[call].mean(), marker, color=ORANGE, ms=9, mec='white',
                    ls='none', label=label)
        ax.set(title=f'{name} regime', xlabel='Days before a start that got a warning', xlim=(0, 1), ylim=(0, 1.02))
    axes[0].set_ylabel('Warnings that were right')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(0.995, 0.995), ncols=2)
    save(fig, path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Early warning of turbulent regimes')
    ap.add_argument('data', nargs='?', default=HERE / 'option_dataset.parquet.gzip')
    ap.add_argument('--out', type=Path, default=HERE / 'early_warning_output')
    ap.add_argument('--classifier', type=Path, default=HERE / 'classifier_output' / 'daily.csv')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(args.data)
    table = warning_table(raw)
    check_no_look_ahead(raw, table)
    old = pd.read_csv(args.classifier, parse_dates=['date'], index_col='date')
    rules = {k: table[f'today_{k}'].dropna() for k in LABELS}
    results = {k: walk_forward(table, k) for k in LABELS}
    daily = {k: r[0] for k, r in results.items()}

    warnings, ranking = warnings_table(daily, old, rules), ranking_table(daily)
    starts = starts_table(daily, rules)
    coefs = pd.concat([r[1] for r in results.values()])
    pd.concat({k: d for k, d in daily.items()}, names=['label', 'date']).to_csv(args.out / 'daily.csv', float_format='%.5f')
    warnings.to_csv(args.out / 'warnings.csv', index=False, float_format='%.4f')
    starts.to_csv(args.out / 'starts.csv', index=False, float_format='%.3f')
    ranking.to_csv(args.out / 'ranking.csv', index=False, float_format='%.4f')
    coefs.to_csv(args.out / 'weights.csv', index=False, float_format='%.4f')
    plot_warnings(daily, rules, args.out / '1_warnings.png')
    plot_trade_off(daily, old, args.out / '2_trade_off.png')
    pd.set_option('display.width', 220, 'display.max_columns', 20)
    print(warnings.round(2).to_string(index=False), '\n')
    print(ranking.round(3).to_string(index=False), '\n')
    print(coefs[coefs.inputs == 'market'].groupby('label')[['positive_days', *INPUTS['market']]].mean().round(2).to_string())
    print(f'Look-ahead check passed. Tables and charts saved in {args.out}')


if __name__ == '__main__':
    main()
