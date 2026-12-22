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
  har_rv : forecast of the HAR model of Corsi (2009) for SPY volatility over the next 5 days: a linear
           regression on the volatility of the last 1, 5 and 22 days. We only have daily returns, so
           volatility is the root mean square of daily returns and not an intraday measure.
  har_own: the same model on the quantity behind the label (daily changes of average IV for
           vol-of-vol, log VIX for the VIX), relative to the threshold.
  sig_*  : path signatures as in Lyu and Lee (2026), added to `signal` or to `market`. The path of the
           last 50 days has three channels: time, cumulative SPY return, cumulative absolute return.
           Its signature up to level 3 has 39 terms (raw) or 14 in logarithmic form (log).
The HAR regressions are fitted in the same 36-month window; the logistic regression then turns their
forecast into a probability, so all rows of the comparison use the same cut.

PROTOCOL (Task 1): train on 36 months, test on the next one, 84 times. A training day is used only if
its 5-day window ends before the test month. Results are also split in 2013-2016, the period used to
choose between input sets, and 2017-2019.

Usage: python regime_early_warning.py [path_to_parquet] [--out DIR] [--jobs N]
Run regime_classifier.py first: its warnings are the comparison.
"""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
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
SIG_DAYS, SIG_LEVEL, CHANNELS = 50, 3, 3
WORDS = [w for n in range(1, SIG_LEVEL + 1) for w in itertools.product(range(CHANNELS), repeat=n)]
LYNDON = [w for w in WORDS if all(w < w[i:] for i in range(1, len(w)))]     # basis of the log-signature
SIG_RAW, SIG_LOG = (['_'.join([kind, *map(str, w)]) for w in words] for kind, words in (('raw', WORDS), ('log', LYNDON)))
INPUTS = {'signal': ['GAP'], 'market': ['GAP', *MARKET], 'har_rv': ['HAR_RV'], 'har_own': ['HAR_OWN'],
          'sig_log': ['GAP', *SIG_LOG], 'sig_raw': ['GAP', *SIG_RAW],
          'market_sig_log': ['GAP', *MARKET, *SIG_LOG], 'market_sig_raw': ['GAP', *MARKET, *SIG_RAW]}
NAMES = {'signal': 'Signal only', 'market': 'Signal and market inputs', 'har_rv': 'HAR on SPY volatility',
         'har_own': 'HAR on the signal of the label', 'sig_log': 'Signal and log-signature',
         'sig_raw': 'Signal and raw signature', 'market_sig_log': 'Signal, market inputs and log-signature',
         'market_sig_raw': 'Signal, market inputs and raw signature'}
REFERENCE = {'vov': 'market', 'vix': 'signal'}  # best input set without signatures, for equal numbers of warnings
HAR_DAYS = (1, 5, 22)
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


def signatures(returns):
    """Raw signature and log-signature up to level 3 of the path of the last SIG_DAYS days.

    Each day adds a straight segment d to the path; the signature of a segment is (d, d*d/2, d*d*d/6)
    and two pieces are joined with the tensor product. Day t only uses returns up to t."""
    r = returns.to_numpy()
    windows = np.lib.stride_tricks.sliding_window_view(r, SIG_DAYS)
    steps = np.stack([np.full(windows.shape, 1 / SIG_DAYS), windows, np.abs(windows)], -1)
    n = len(steps)
    S1, S2, S3 = (np.zeros((n, *[CHANNELS] * k)) for k in (1, 2, 3))
    for d in steps.transpose(1, 0, 2):
        dd = np.einsum('ni,nj->nij', d, d)
        S3 = (S3 + np.einsum('nij,nk->nijk', S2, d) + np.einsum('ni,njk->nijk', S1, dd) / 2
              + np.einsum('nij,nk->nijk', dd, d) / 6)
        S2 = S2 + np.einsum('ni,nj->nij', S1, d) + dd / 2
        S1 = S1 + d
    S11 = np.einsum('ni,nj->nij', S1, S1)
    L2 = S2 - S11 / 2
    L3 = (S3 - (np.einsum('ni,njk->nijk', S1, S2) + np.einsum('nij,nk->nijk', S2, S1)) / 2
          + np.einsum('nij,nk->nijk', S11, S1) / 3)
    raw = {name: (S1, S2, S3)[len(w) - 1][(slice(None), *w)] for name, w in zip(SIG_RAW, WORDS)}
    log = {name: (S1, L2, L3)[len(w) - 1][(slice(None), *w)] for name, w in zip(SIG_LOG, LYNDON)}
    return pd.DataFrame(raw | log, index=returns.index[SIG_DAYS - 1:]).reindex(returns.index)


def warning_table(raw):
    table, shape = daily_table(raw), surface_shape(raw)
    table['TERM'], table['SKEW'] = shape.slope / shape.level, shape['skew'] / shape.level
    table['VRP'] = np.log(table.VIX / table.RV)
    table['DVIX5'] = np.log(table.VIX).diff(5)
    table['RET5'] = table.SPY_LOG_RET.rolling(5).sum()
    df = raw.assign(QUOTE_DATE=pd.to_datetime(raw.QUOTE_DATE))
    iv_change = filter_panel(df)[0].groupby('QUOTE_DATE').IV_DELTA.mean().shift(1) * 100    # known at the close
    for name, x, volatility in (('rv', table.SPY_LOG_RET * 100, True), ('vov', iv_change, True),
                                ('vix', np.log(table.VIX), False)):
        x = x.reindex(table.index)
        for days in HAR_DAYS:
            table[f'har_{name}_{days}'] = np.sqrt((x**2).rolling(days).mean()) if volatility else x.rolling(days).mean()
        table[f'har_{name}_next'] = table[f'har_{name}_{HORIZON}'].shift(-HORIZON)
    return table.join(signatures(table.SPY_LOG_RET))


def har_forecast(name, window, days):
    """HAR forecast of the next HORIZON days, fitted on the window without its last HORIZON days,
    whose outcome is not known yet."""
    cols = [f'har_{name}_{d}' for d in HAR_DAYS]
    known = window.iloc[:-HORIZON].dropna(subset=cols)
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(known)), known[cols]]), known[f'har_{name}_next'], rcond=None)
    return beta[0] + days[cols] @ beta[1:]


def start_within(on, horizon=HORIZON):
    """1 if turbulence starts in the next `horizon` days, 0 if not, missing if the window is not over."""
    start = (on == 1) & (on.shift() == 0)
    return sum(start.shift(-h, fill_value=False).astype(int) for h in range(1, horizon + 1)).clip(upper=1).where(
        on.shift(-horizon).notna())


# ---------------------------------------------------------------- rolling window
def fit_alarm(table, k, month, inputs=INPUTS):
    """Fit the 5-day alarm on the 36 months before `month`, once per input set.

    Returns (train, test, coefficients). Both periods keep all their days, with the columns `calm`
    (at t0) and `prob_{inputs}`; the probability only has a meaning on calm days."""
    train = table[(table.YM >= month - TRAIN_MONTHS) & (table.YM < month)].dropna(subset=MARKET)
    limit = train[f'signal_{k}'].quantile(PERCENTILE)           # threshold of the window, as in regime_classifier
    on = (train[f'signal_{k}'] > limit).astype(float)
    y = start_within(on)                                        # missing for the last 5 days: they are dropped
    test = table[table.YM == month]
    window, periods = train, []
    test_limit = test[f'carried_{k}'] / np.exp(test[f'gap_{k}'])
    for d, threshold, calm in ((train, limit, on == 0), (test, test_limit, test[f'today_{k}'] == 0)):
        own = har_forecast(k, window, d)
        periods.append(d.assign(GAP=np.log(d[f'carried_{k}'] / threshold), HAR_RV=har_forecast('rv', window, d),
                                HAR_OWN=(own if k == 'vix' else np.log(own)) - np.log(threshold), calm=calm))
    train, test = periods
    learn = (on == 0) & y.notna()
    coefs = []
    for name, cols in inputs.items():
        centre, scale = train.loc[learn, cols].median(), train.loc[learn, cols].std()
        scale = scale.where(scale > 1e-12, 1)           # pure time terms of the signature are constant
        Z, Z_test = (((d[cols] - centre) / scale).clip(-5, 5) for d in (train, test))
        use = learn & Z.notna().all(axis=1)             # the longer averages and paths miss the first days of 2010
        fit = LogisticRegression(C=PENALTY_C, max_iter=1000).fit(Z[use], y[use])
        for d, z in ((train, Z), (test, Z_test)):
            complete = z.notna().all(axis=1)
            d.loc[complete, f'prob_{name}'] = fit.predict_proba(z[complete])[:, 1]
        coefs.append({'test_month': str(month), 'label': k, 'inputs': name, 'n_train': int(learn.sum()),
                      'positive_days': int(y[learn].sum()),
                      **{c: b for c, b in zip(cols, fit.coef_[0]) if c not in (*SIG_RAW, *SIG_LOG)}})
    return train, test, coefs


def walk_forward(args):
    """Probability of a start within the horizon, for every test day that is calm at t0."""
    table, k = args
    outcome = start_within(table[f'today_{k}'].dropna())
    out, coefs = [], []
    for month in test_months(table):
        _, test, rows = fit_alarm(table, k, month)
        test = test[test.calm].filter(like='prob_')
        if len(test):
            out.append(test.assign(start=outcome.reindex(test.index)))
            coefs += rows
    out = pd.concat(out).dropna(subset=['start'])
    return out[['start', *(f'prob_{name}' for name in INPUTS)]], pd.DataFrame(coefs)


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


def equal_warnings_table(daily, warnings):
    """Share of right warnings when every model gives as many as the reference above the lower cut."""
    rows = []
    for k in LABELS:
        rule = f'{NAMES[REFERENCE[k]]}, probability > {CUTS[1]:.0%}'
        n = warnings.set_index(['label', 'period', 'rule']).warnings[k, '2013-2019', rule]
        for name in INPUTS:
            top = daily[k].nlargest(n, f'prob_{name}')
            rows.append({'label': k, 'inputs': name, 'warnings': n, 'right': int(top.start.sum()), 'precision': top.start.mean()})
    return pd.DataFrame(rows)


def ranking(args, block=21, reps=1000):
    """AUC and average precision, and 90% block-bootstrap intervals of the gain over the first two input sets."""
    d, k, period = args
    rng, rows = np.random.default_rng(0), []
    y, p = d.start.to_numpy(), {n: d[f'prob_{n}'].to_numpy() for n in INPUTS}
    first = rng.integers(0, len(d) - block + 1, (reps, int(np.ceil(len(d) / block))))
    draws = [(s[:, None] + np.arange(block)).ravel()[:len(d)] for s in first]
    draws = [i for i in draws if y[i].any()]
    for name, metric in (('AUC', roc_auc_score), ('average precision', average_precision_score)):
        sample = {n: np.array([metric(y[i], p[n][i]) for i in draws]) for n in INPUTS}
        for n in INPUTS:
            row = {'label': k, 'period': period, 'metric': name, 'inputs': n, 'share_before_start': y.mean(),
                   'value': metric(y, p[n])}
            for base in ('signal', 'market'):
                row[f'vs_{base}_low'], row[f'vs_{base}_high'] = np.quantile(sample[n] - sample[base], [.05, .95])
            rows.append(row)
    return rows


def check_signatures():
    """Known identities: shuffle product, and a straight path has no terms beyond the first level."""
    r = pd.Series(np.random.default_rng(0).normal(size=SIG_DAYS))
    x = signatures(r).iloc[-1]
    a, b = r.sum(), r.abs().sum()
    assert np.isclose(x.raw_1, a) and np.isclose(x.raw_2, b) and np.isclose(x.raw_0, 1)
    assert np.isclose(a * b, x.raw_1_2 + x.raw_2_1)
    assert np.isclose(x.raw_1_2 * a, 2 * x.raw_1_1_2 + x.raw_1_2_1)
    straight = signatures(pd.Series(np.full(SIG_DAYS, .01))).iloc[-1]
    assert np.allclose(straight[[c for c in SIG_LOG if len(c) > 5]], 0)


def check_no_look_ahead(raw, daily, pool, cutoff=pd.Timestamp('2018-02-01')):
    """Scramble everything unknown at the close of the cutoff: probabilities up to it must not change."""
    rng = np.random.default_rng(0)
    fake, dates = raw.copy(), pd.to_datetime(raw.QUOTE_DATE)
    future, unknown = (dates > cutoff).to_numpy(), (dates >= cutoff).to_numpy()
    for col in ['VIX', 'SPY_LOG_RET', 'IV', 'DELTA', 'DTE']:
        fake.loc[future, col] = rng.permutation(fake.loc[future, col].to_numpy())
    fake.loc[unknown, 'IV_DELTA'] = rng.normal(size=unknown.sum())
    fake = warning_table(fake)
    for k, (scrambled, _) in zip(LABELS, pool.map(walk_forward, [(fake, k) for k in LABELS])):
        pd.testing.assert_frame_equal(*(d.loc[:cutoff].filter(like='prob_') for d in (daily[k], scrambled)))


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
        for n, color in (('signal', INK2), ('market', BLUE), ('har_rv', AQUA)):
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
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1), help='parallel processes')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    check_signatures()
    raw = pd.read_parquet(args.data)
    table = warning_table(raw)
    old = pd.read_csv(args.classifier, parse_dates=['date'], index_col='date')
    rules = {k: table[f'today_{k}'].dropna() for k in LABELS}
    with ProcessPoolExecutor(args.jobs) as pool:
        results = dict(zip(LABELS, pool.map(walk_forward, [(table, k) for k in LABELS])))
        daily = {k: r[0] for k, r in results.items()}
        check_no_look_ahead(raw, daily, pool)
        jobs = [(daily[k].loc[a:b], k, period) for k in LABELS for period, (a, b) in PERIODS.items()]
        ranks = pd.DataFrame([row for rows in pool.map(ranking, jobs) for row in rows])
    warnings = warnings_table(daily, old, rules)
    equal, starts = equal_warnings_table(daily, warnings), starts_table(daily, rules)
    coefs = pd.concat([r[1] for r in results.values()])
    pd.concat({k: d for k, d in daily.items()}, names=['label', 'date']).to_csv(args.out / 'daily.csv', float_format='%.5f')
    warnings.to_csv(args.out / 'warnings.csv', index=False, float_format='%.4f')
    starts.to_csv(args.out / 'starts.csv', index=False, float_format='%.3f')
    equal.to_csv(args.out / 'equal_warnings.csv', index=False, float_format='%.4f')
    ranks.to_csv(args.out / 'ranking.csv', index=False, float_format='%.4f')
    coefs.to_csv(args.out / 'weights.csv', index=False, float_format='%.4f')
    plot_warnings(daily, rules, args.out / '1_warnings.png')
    plot_trade_off(daily, old, args.out / '2_trade_off.png')
    pd.set_option('display.width', 220, 'display.max_columns', 20)
    print(warnings.round(2).to_string(index=False), '\n')
    print(equal.round(3).to_string(index=False), '\n')
    print(ranks.round(3).to_string(index=False), '\n')
    print(coefs[coefs.inputs == 'market'].groupby('label')[['positive_days', *INPUTS['market']]].mean().round(2).to_string())
    print(f'Look-ahead check passed. Tables and charts saved in {args.out}')


if __name__ == '__main__':
    main()
