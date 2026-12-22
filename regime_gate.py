"""
Task 2, the link: the trained classifier becomes the gate rho between the two estimators.

    forecast = (1 - rho_t) * M_Q + rho_t * M_T            rho_t known at the close of t0

THE GATE. At t0 we know whether the day is calm or turbulent, so each state asks its own question:
    calm at t0      : rho = P(turbulence starts within 5 days)    regime_early_warning.py, no signatures
    turbulent at t0 : rho = P(the next day is still turbulent)    regime_classifier.py, logistic regression
Both are outputs of a logistic regression, so rho is still the sigmoid of the brief: v is the log-odds
of the classifier instead of vol-of-vol, tau = 0 and s = 1. No further calibration is needed, because
the output is already a probability between 0 and 1.

GATES COMPARED
    simple   : rho(v; tau, s) of the brief on the signal alone, tau and s learned in the window
    next_day : P(the next day is turbulent) of the classifier, on every day
    alarm    : the gate above
    switch   : the same gate as an on/off switch: 1 if turbulent at t0 or alarm above 30%, else 0
M_Q and M_T are the Hull-White regressions of regime_blend.py: every training day enters M_Q with
weight 1 - rho and M_T with weight rho. The gate never sees the hedging error.

PROTOCOL (Task 1): train on 36 months, test on the next one, 84 times. Calls and puts separately.

Usage: python regime_gate.py [path_to_parquet] [--out DIR] [--jobs N]
"""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from regime_classifier import fit_window, header, test_months, year_axis        # sets one thread

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from hw_baseline import load_pairs
from hw_forecast import BLUE, GREY, ORANGE, SIDES, save
from regime_detection import shade
from regime_early_warning import CUTS, HORIZON, INPUTS, LABELS, PERIODS, REFERENCE, fit_alarm, start_within, warning_table
from regime_router import daily_moments, fit_hull_white, sse, t_stat

HERE = Path(__file__).resolve().parent
GATES = {'simple': 'Simple sigmoid ρ(v; τ, s)', 'next_day': 'Next-day classifier',
         'alarm': 'Linked gate (5-day alarm)', 'switch': 'Linked gate, on/off at 30%'}
COMPARED = ('simple', 'alarm')
SIDE_NAMES = {'C': 'Calls', 'P': 'Puts'}


# ---------------------------------------------------------------- gate
def gates(table, month):
    """Training and test days of the window with `rho_{gate}_{label}`."""
    train, test, _ = fit_window(table, month)
    for k in LABELS:
        name = REFERENCE[k]
        alarms = fit_alarm(table, k, month, {name: INPUTS[name]})[:2]
        for d, alarm in zip((train, test), alarms):
            alarm = alarm.reindex(d.index)
            calm = d[f'today_{k}'] == 0
            assert (alarm.calm.dropna() == calm[alarm.calm.notna()]).all()
            rho = d[f'prob_logistic_{k}'].where(~calm, alarm[f'prob_{name}'])
            d[f'rho_simple_{k}'], d[f'rho_next_day_{k}'] = d[f'prob_router_{k}'], d[f'prob_logistic_{k}']
            d[f'rho_alarm_{k}'], d[f'rho_switch_{k}'] = rho, (~calm | (rho > CUTS[1])).astype(float)
    # market inputs need a few more warm-up days: drop them for every gate, so that all see the same days
    return train.dropna(subset=[c for c in train if c.startswith('rho_')]), test


# ---------------------------------------------------------------- blend
def run_month(args):
    table, moments, month = args
    torch.set_num_threads(1)
    days, XX, Xy, yy, n = moments
    train, test = (d[d.index.isin(days.index)] for d in gates(table, month))
    i, j = (days.index.get_indexer(d.index) for d in (train, test))
    assert days.outcome.iloc[i].max() < test.index.min()
    out = test.filter(regex='^(rho|today|y)_').copy()
    estimates = {'single': fit_hull_white(XX[i], Xy[i]), 'bs': np.zeros((2, 3))}
    coefs = []
    for gate, k in itertools.product(GATES, LABELS):
        w, r = (d[f'rho_{gate}_{k}'].to_numpy()[:, None, None] for d in (train, test))
        quiet = fit_hull_white(XX[i] * (1 - w[..., None]), Xy[i] * (1 - w))
        turbulent = fit_hull_white(XX[i] * w[..., None], Xy[i] * w)
        estimates[f'{gate}_{k}'] = (1 - r) * quiet + r * turbulent
        for estimator, theta in (('Q', quiet), ('T', turbulent)):
            coefs += [{'test_month': str(month), 'gate': gate, 'label': k, 'estimator': estimator, 'side': cp,
                       **dict(zip('abc', theta[side]))} for side, cp in enumerate(SIDES)]
    for side, cp in enumerate(SIDES):
        out[f'n_{cp}'] = n[j, side]
    for name, theta in estimates.items():
        error = sse(theta, XX[j], Xy[j], yy[j])
        for side, cp in enumerate(SIDES):
            out[f'sse_{name}_{cp}'] = error[:, side]
    return out, coefs


# ---------------------------------------------------------------- evaluation
def day_groups(daily, rule, k):
    """The test days split by what was happening, using the regimes that were then observed."""
    calm, soon = daily[f'today_{k}'] == 0, start_within(rule).reindex(daily.index) == 1
    return {'all days': daily.index == daily.index, 'calm, no start within 5 days': calm & ~soon,
            'calm, 1 to 5 days before a start': calm & soon, 'turbulent': ~calm}


def opening_table(daily, rules):
    """Average weight of the turbulent estimator in each group of days."""
    return pd.DataFrame([{'label': k, 'gate': gate, 'days': group, 'n_days': int(mask.sum()),
                          'mean_rho': daily.loc[mask, f'rho_{gate}_{k}'].mean(),
                          'share_above_30': (daily.loc[mask, f'rho_{gate}_{k}'] > CUTS[1]).mean()}
                         for k in LABELS for gate in GATES
                         for group, mask in day_groups(daily, rules[k], k).items()])


def calm_days(daily, rule, k):
    """Calm test days whose next 5 days are known, with the outcome and how long they have been calm."""
    d = daily.assign(start=start_within(rule).reindex(daily.index))
    on = rule.loc[:daily.index[-1]] == 1
    d['days_calm'] = (~on).groupby(on.cumsum()).cumsum().reindex(daily.index)
    return d[(d[f'today_{k}'] == 0) & d.start.notna()]


def equal_cuts(d, k):
    """Cut of each gate that gives as many warnings as the linked gate above 30%."""
    n = int((d[f'rho_alarm_{k}'] > CUTS[1]).sum())
    return {g: d[f'rho_{g}_{k}'].nlargest(n).min() for g in COMPARED}


def starts_table(daily, rules):
    """Every start: highest rho on the calm days among the 5 before it, and whether it was announced."""
    rows = []
    for k in LABELS:
        d, today = calm_days(daily, rules[k], k), daily[f'today_{k}']
        cuts = equal_cuts(d, k)
        for i in np.flatnonzero((today == 1) & (today.shift() == 0)):
            before = d.reindex(daily.index[max(i - HORIZON, 0):i]).dropna(subset=['start'])
            top = {g: before[f'rho_{g}_{k}'].max() for g in COMPARED}
            rows.append({'label': k, 'start': daily.index[i].date(), 'calm_days_before': int(before.days_calm.iloc[-1]),
                         'turbulent_days': int((today.iloc[i:] == 1).cummin().sum()),
                         'kind': 'new phase' if len(before) == HORIZON else 'relapse',
                         **{f'highest_{g}': v for g, v in top.items()},
                         **{f'announced_{g}': int(v >= cuts[g]) for g, v in top.items()}})
    return pd.DataFrame(rows)


def timing_table(daily, rules, starts, block=21, reps=1000):
    """How well rho announces a start within 5 days: AUC, and quality of the same number of warnings.

    The last two columns are the 90% block-bootstrap interval of linked minus simple."""
    rng, rows = np.random.default_rng(0), []
    for k, (period, (a, b)) in itertools.product(LABELS, PERIODS.items()):
        full = calm_days(daily, rules[k], k)
        cuts, d = equal_cuts(full, k), full.loc[a:b]
        y, rho = d.start.to_numpy(), {g: d[f'rho_{g}_{k}'].to_numpy() for g in COMPARED}
        first = rng.integers(0, len(d) - block + 1, (reps, int(np.ceil(len(d) / block))))
        draws = [(f[:, None] + np.arange(block)).ravel()[:len(d)] for f in first]
        gain = [np.subtract(*(roc_auc_score(y[i], rho[g][i]) for g in ('alarm', 'simple'))) for i in draws if y[i].any()]
        low, high = np.quantile(gain, [.05, .95])
        mine = starts[(starts.label == k) & pd.to_datetime(starts.start).between(d.index[0], daily.loc[a:b].index[-1])]
        for g in COMPARED:
            call, seen = rho[g] >= cuts[g], mine[f'announced_{g}']
            rows.append({'label': k, 'period': period, 'gate': g, 'auc': roc_auc_score(y, rho[g]), 'cut': cuts[g],
                         'warnings': int(call.sum()), 'right': int(y[call].sum()), 'precision': y[call].mean(),
                         **{f'{name}_{what}': int(v) for kind, name in (('new phase', 'new'), ('relapse', 'relapse'))
                            for what, v in (('starts', (mine.kind == kind).sum()), ('seen', seen[mine.kind == kind].sum()))},
                         'auc_gain_low': low, 'auc_gain_high': high})
    return pd.DataFrame(rows)


def error_table(daily, rules):
    """Hedging error against one Hull-White regression; t > 0 means that the blend errs less."""
    rows = []
    for k, cp in itertools.product(LABELS, SIDES):
        groups = day_groups(daily, rules[k], k)
        gain = daily[f'sse_single_{cp}'] - daily[f'sse_alarm_{k}_{cp}']
        groups['without the day that weighs most'] = daily.index != gain.abs().idxmax()
        for group, mask in groups.items():
            d = daily[mask]
            single = d[f'sse_single_{cp}']
            for name in ('bs', 'single', *(f'{g}_{k}' for g in GATES)):
                e = d[f'sse_{name}_{cp}']
                rows.append({'label': k, 'side': cp, 'days': group, 'n_days': len(d), 'model': name.removesuffix(f'_{k}'),
                             'rmse_bp': np.sqrt(e.sum() / d[f'n_{cp}'].sum()),
                             'gain_vs_single_pct': 100 * (1 - e.sum() / single.sum()),
                             't_vs_single': np.nan if name == 'single' else t_stat(single - e)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- check
def check_no_look_ahead(raw, pairs, args, true):
    """Scramble everything unknown at the close of the first test day: gate and estimators must not change."""
    month, first = args[2], true[0].index[0]
    rng = np.random.default_rng(0)
    fake, pairs, dates = raw.copy(), pairs.copy(), pd.to_datetime(raw.QUOTE_DATE)
    future, unknown = (dates > first).to_numpy(), (dates >= first).to_numpy()
    for col in ['VIX', 'SPY_LOG_RET', 'IV', 'DELTA', 'DTE']:
        fake.loc[future, col] = rng.permutation(fake.loc[future, col].to_numpy())
    fake.loc[unknown, 'IV_DELTA'] = rng.normal(size=unknown.sum())
    late = (pairs.DATE1 > first).to_numpy()
    pairs.loc[late, 'eps_bs'] = rng.normal(size=late.sum())
    scrambled = run_month((warning_table(fake), daily_moments(fake, pairs), month))
    assert true[1] == scrambled[1]
    a, b = (r[0].filter(like='rho_') for r in (true, scrambled))
    pd.testing.assert_series_equal(a.loc[first], b.loc[first])
    assert not np.allclose(a.iloc[1:4], b.iloc[1:4])        # the scramble did something


# ---------------------------------------------------------------- charts
def plot_gate(daily, rules, path, k='vov'):
    """The two gates over time, and their average around the starts."""
    fig = plt.figure(figsize=(13, 8.2), layout='constrained')
    header(fig, 'The gate ρ: simple sigmoid and linked classifier', 'Out of sample, vol-of-vol regime. Shaded: days '
           'that were turbulent. ρ is the weight of the turbulent estimator.')
    grid = fig.add_gridspec(3, 1)
    for row, (gate, color) in enumerate((('simple', BLUE), ('alarm', ORANGE))):
        ax = fig.add_subplot(grid[row])
        shade(ax, rules[k].reindex(daily.index) == 1)
        ax.plot(daily.index, daily[f'rho_{gate}_{k}'], color=color, lw=1)
        ax.set(title=GATES[gate], ylabel='ρ', ylim=(-.03, 1.03))
        ax.grid(axis='x', visible=False)
        year_axis(ax, daily.index)
    ax = fig.add_subplot(grid[2])
    today = daily[f'today_{k}'].to_numpy()
    starts = np.flatnonzero((today[1:] == 1) & (today[:-1] == 0)) + 1
    steps = np.arange(-10, 6)
    inside = starts[(starts >= 10) & (starts < len(daily) - 5)]
    for gate, color in (('simple', BLUE), ('alarm', ORANGE)):
        around, state = (daily[c].to_numpy()[inside[:, None] + steps] for c in (f'rho_{gate}_{k}', f'today_{k}'))
        around = np.where((steps >= 0) | (state == 0), around, np.nan)      # before a start: calm days only
        ax.plot(steps, np.nanmean(around, 0), color=color, lw=2, marker='o', ms=5, label=GATES[gate])
    ax.axvline(0, color=GREY, lw=1)
    ax.set(title=f'Average ρ around the {len(inside)} starts (before a start: calm days only)',
           xlabel='Trading days from the first turbulent day',
           ylabel='ρ', ylim=(0, 1), xticks=steps)
    ax.legend(loc='upper left')
    save(fig, path)


def plot_errors(errors, path):
    models = {'single': ('One Hull-White', GREY), 'simple': ('Blend, simple sigmoid', BLUE),
              'alarm': ('Blend, linked gate', ORANGE)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True, layout='constrained')
    header(fig, 'Hedging error with and without the gate', 'Out of sample, 84 test months, vol-of-vol regime. '
           'Lower is better.', top=0.87)
    fig.texts[1].set_y(0.915)
    groups = ['all days', 'calm, no start within 5 days', 'calm, 1 to 5 days before a start', 'turbulent']
    for ax, cp in zip(axes, SIDES):
        d = errors[(errors.label == 'vov') & (errors.side == cp)].pivot(index='days', columns='model', values='rmse_bp')
        for m, (model, (name, color)) in enumerate(models.items()):
            x, v = np.arange(len(groups)) + (m - 1) * .27, d.loc[groups, model]
            ax.bar(x, v, .25, color=color, label=name)
            for xi, vi in zip(x, v):
                ax.text(xi, vi + .12, f'{vi:.2f}', ha='center', fontsize=8.5)
        ax.set_xticks(range(len(groups)), ['All days', 'Calm, no\nstart close', '1-5 days\nbefore a start', 'Turbulent'])
        ax.set_title(SIDE_NAMES[cp])
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('RMSE (bp of S)')
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', bbox_to_anchor=(0.995, 0.99), ncols=3)
    save(fig, path)


def plot_starts(starts, timing, path, k='vov'):
    """Highest rho before every start, simple and linked gate, each with the cut that gives equal warnings."""
    d = starts[starts.label == k].reset_index(drop=True)
    t = timing[(timing.label == k) & (timing.period == '2013-2019')].set_index('gate')
    fig, axes = plt.subplots(1, 2, figsize=(13, 8), sharey=True, sharex=True, layout='constrained')
    header(fig, 'Which starts of turbulence does the gate see coming?', 'Highest ρ in the 5 trading days before each '
           f'start, vol-of-vol regime. Both gates give {t.warnings.iloc[0]} warnings. Orange: announced. '
           '* = relapse, less than 5 calm days before.')
    for ax, g in zip(axes, COMPARED):
        seen = d[f'announced_{g}'] == 1
        ax.barh(d.index, d[f'highest_{g}'], .7, color=np.where(seen, ORANGE, GREY))
        for i, v in enumerate(d[f'highest_{g}']):
            ax.text(v + .012, i, f'{v:.2f}', va='center', fontsize=9, bbox={'fc': 'white', 'ec': 'none', 'pad': .6})
        ax.axvline(t.cut[g], color=BLUE, lw=1.5, ls=(0, (5, 3)))
        ax.set(title=f'{GATES[g]}: {seen.sum()} of {len(d)}, cut {t.cut[g]:.2f}', xlabel='Highest ρ before the start', xlim=(0, .85))
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(d.index, [f"{pd.Timestamp(s):%d %b %Y}{'*' if x == 'relapse' else ''}" for s, x in zip(d.start, d.kind)])
    axes[0].invert_yaxis()
    save(fig, path)


def main():
    ap = argparse.ArgumentParser(description='The classifier as gate between two Hull-White estimators')
    ap.add_argument('data', nargs='?', default=HERE / 'option_dataset.parquet.gzip')
    ap.add_argument('--out', type=Path, default=HERE / 'gate_output')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1), help='parallel processes')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw, pairs = pd.read_parquet(args.data), load_pairs(args.data)
    table, moments = warning_table(raw), daily_moments(raw, pairs)
    months, checked = test_months(table), pd.Period('2018-02')
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run_month, [(table, moments, m) for m in months], chunksize=4))
    check_no_look_ahead(raw, pairs, (table, moments, checked), results[months.index(checked)])
    daily = pd.concat([d for d, _ in results]).rename_axis('date')
    coefs = pd.DataFrame([r for _, rows in results for r in rows])
    rules = {k: table[f'today_{k}'].dropna() for k in LABELS}
    opening, errors = opening_table(daily, rules), error_table(daily, rules)
    starts = starts_table(daily, rules)
    timing = timing_table(daily, rules, starts)
    starts.to_csv(args.out / 'starts.csv', index=False, float_format='%.4f')
    timing.to_csv(args.out / 'timing.csv', index=False, float_format='%.4f')
    plot_starts(starts, timing, args.out / '3_starts.png')
    daily.to_csv(args.out / 'daily.csv', float_format='%.5f')
    coefs.to_csv(args.out / 'coefficients.csv', index=False, float_format='%.4f')
    opening.to_csv(args.out / 'opening.csv', index=False, float_format='%.4f')
    errors.to_csv(args.out / 'errors.csv', index=False, float_format='%.4f')
    plot_gate(daily, rules, args.out / '1_gate.png')
    plot_errors(errors, args.out / '2_errors.png')
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(timing.round(3).to_string(index=False), '\n')
    print(opening.pivot(index=['label', 'gate'], columns='days', values='mean_rho').round(3).to_string(), '\n')
    for value in ('rmse_bp', 'gain_vs_single_pct', 't_vs_single'):
        print(value, errors.pivot(index=['label', 'side', 'days'], columns='model', values=value).round(3).to_string(), '\n')
    print(f'Look-ahead check passed. Tables and charts saved in {args.out}')


if __name__ == '__main__':
    main()
