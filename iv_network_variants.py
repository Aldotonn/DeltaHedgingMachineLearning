"""
Task 3, step 2: variants of the gated network, always on the rolling window.

    forecast = struct + G(X, rho) * (ml(X) - struct)          struct = Hull-White, 0 <= G <= 1

Every variant changes the network of iv_innovation_network.py in one way (see VARIANTS):
  size and regularisation : wider, deeper, dropout, stronger weight decay
  gate input              : the linked gate of Task 2 (probability of the 5-day turbulence alarm on calm
                            days, probability that turbulence continues on turbulent days)
  inputs                  : skew, curvature and maturity slope of the IV surface; two quote features
  structure               : ml = 0, so the gate only turns Hull-White down; ml with a part that reacts to dS

HOW ONE IS CHOSEN WITHOUT LOOKING AT THE TEST. In every window the networks are trained on 30 months
and scored on the last 6 months of the training window. Two rules use only those scores:
  selected : for each test month, the variant with the lowest validation loss
  average  : the mean forecast of all variants, no choice at all
Two controls: `market` is the average without the two variants that use the quote features, and
`ridge` is a linear regression of the Hull-White residual on all the inputs, without any network.
The table of all variants is there to see the behaviour. Its best line is picked with hindsight, so
its p-value is corrected for the number of variants (bootstrap of the largest t-statistic).

PROTOCOL (Task 1): train on 36 months, test on the next one, 84 times, calls and puts separate, no
look-ahead, medians and standard deviations from the training window only. Average of 3 random starts.

Needs regime_classifier.py, regime_early_warning.py and regime_gate.py of Task 2 (pull request 9).

Usage: python iv_network_variants.py [path_to_parquet] [--out DIR] [--jobs N] [--tables-only]
A stopped run continues from the windows already saved in <out>/windows/ (delete it to start again).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from iv_innovation_network import (BATCH, INFLUENTIAL_DAYS, LEARNING_RATE, MAX_EPOCHS, PENALTIES, QUOTE_FEATURES, SEEDS,
                                   VALIDATION_MONTHS, compare, fit_hw, header, huber, hw_matrix, make_panel,
                                   regime_rule, robust_limit, split_sides)       # sets one thread per process

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from hw_forecast import AQUA, BLUE, GREY, INK2, ORANGE, SIDES, save
from regime_router import t_stat, year_axis
from task1_preprocessing import DATA, FEATURES, chronological_split

HERE = Path(__file__).resolve().parent
PATIENCE = 3                                    # stop after 3 epochs without a better validation loss
SURFACE_FEATURES = ['skew', 'curvature', 'slope']      # regime_early_warning.surface_shape, known at t-1
DEFAULT = {'width': 32, 'layers': 2, 'dropout': 0., 'weight_decay': 1e-2, 'gate': 'rule', 'features': FEATURES,
           'head': 'direct'}
VARIANTS = {
    'base': {},
    'wide': {'width': 64},
    'deep': {'layers': 3},
    'dropout': {'dropout': .2},
    'decay': {'weight_decay': 1.},
    'alarm': {'gate': 'alarm'},
    'surface': {'features': FEATURES + SURFACE_FEATURES},
    'quotes': {'features': FEATURES + QUOTE_FEATURES},
    'shrink': {'head': 'zero'},
    'two_part': {'head': 'two_part'},
    'all': {'features': FEATURES + SURFACE_FEATURES + QUOTE_FEATURES, 'gate': 'alarm', 'dropout': .2},
}
NAMES = {'base': 'Assignment network', 'wide': 'Wider (64 units)', 'deep': 'Deeper (3 layers)',
         'dropout': 'Dropout 20%', 'decay': 'Strong weight decay', 'alarm': '5-day alarm in the gate',
         'surface': '+ skew, curvature, slope', 'quotes': '+ quote features', 'shrink': 'Gate only (ML = 0)',
         'two_part': 'ML also reacts to dS', 'all': 'All inputs + alarm + dropout',
         'selected': 'Selected in training', 'average': 'Average of all variants',
         'market': 'Average without quote features', 'ridge': 'Ridge, all inputs (no network)'}
RULES = ['selected', 'average', 'market', 'ridge']
RULE_GATES = ['selected', 'average']            # those with a gate


# ---------------------------------------------------------------- data
def variant_panel(raw):
    from regime_early_warning import surface_shape
    p = make_panel(raw).merge(surface_shape(raw)[SURFACE_FEATURES], left_on='QUOTE_DATE', right_index=True, how='left')
    return p.sort_values('QUOTE_DATE', kind='stable').reset_index(drop=True)


def alarm_gate(args):
    """rho of Task 2 (vol-of-vol regime) for the days of one window, training and test."""
    from regime_gate import gates
    torch.set_num_threads(1)
    table, month = args
    train, test = gates(table, month)
    return month, pd.concat([train.rho_alarm_vov, test.rho_alarm_vov])


# ---------------------------------------------------------------- network
class GatedNetwork(nn.Module):
    """The network of the assignment with the options of VARIANTS."""

    def __init__(self, n_features, width, layers, dropout, head):
        super().__init__()
        blocks, n = [], n_features
        for _ in range(layers):
            blocks += [nn.Linear(n, width), nn.ELU(), nn.Dropout(dropout)]
            n = width
        self.feature_extractor = nn.Sequential(*blocks)
        self.ml_predictor = nn.Linear(width, 2 if head == 'two_part' else 1)
        self.gating_layer = nn.Linear(width + 1, 1)                 # last input: the regime signal
        self.head = head

    def forward(self, x, rho, base, struct):
        h = self.feature_extractor(x)
        gate = torch.sigmoid(self.gating_layer(torch.cat([h, rho], 1))[:, 0])
        ml = self.ml_predictor(h)
        if self.head == 'two_part':
            ml = ml[:, 0] + ml[:, 1] * base
        else:
            ml = ml[:, 0] if self.head == 'direct' else torch.zeros_like(struct)
        return struct + gate * (ml - struct), gate


def tensors(train, test, setup, rho):
    """Tensors of both samples. Everything estimated here uses `train` only.

    With an ML part that reacts to dS the inputs are kept inside the range seen in training."""
    names = setup['features']
    centre, scale = train[names].median(), train[names].std()
    low, high = train[names].quantile(.005), train[names].quantile(.995)
    beta, unit, base_unit = fit_hw(train), train.y.std(), train.base.std()
    limit = robust_limit(train.y - hw_matrix(train) @ beta)
    out = []
    for d in (train, test):
        x = d[names].clip(low, high, axis=1) if setup['head'] == 'two_part' else d[names]
        columns = ((x - centre) / scale, d.QUOTE_DATE.map(rho), d.base / base_unit, hw_matrix(d) @ beta / unit,
                   d.y / unit, d.vega / train.vega.mean())
        x, r, *rest = (torch.tensor(np.asarray(v), dtype=torch.float32) for v in columns)
        assert torch.isfinite(x).all() and torch.isfinite(r).all()
        out.append((x, r[:, None], *rest))
    return *out, limit / unit, unit


def fit(data, limit, setup, seed, epochs, valid=None):
    """Train one network. With `valid`, returns the validation loss after each epoch instead."""
    torch.manual_seed(seed)
    net = GatedNetwork(data[0].shape[1], setup['width'], setup['layers'], setup['dropout'], setup['head'])
    weights = [p for n, p in net.named_parameters() if n.endswith('weight')]
    biases = [p for n, p in net.named_parameters() if n.endswith('bias')]
    optimiser = torch.optim.AdamW([{'params': weights, 'weight_decay': setup['weight_decay']},
                                   {'params': biases, 'weight_decay': 0.}], lr=LEARNING_RATE, fused=True)
    losses = []
    for _ in range(epochs):
        net.train()
        mixed = [v[torch.randperm(len(data[0]), generator=torch.Generator().manual_seed(seed * 100 + len(losses)))]
                 for v in data]
        for *inputs, y, w in zip(*(v.split(BATCH) for v in mixed)):
            optimiser.zero_grad()
            (huber(net(*inputs)[0] - y, limit) * w).mean().backward()
            optimiser.step()
        net.eval()
        if valid is not None:
            with torch.no_grad():
                losses.append((huber(net(*valid[:4])[0] - valid[4], limit) * valid[5]).mean().item())
            if len(losses) - 1 - np.argmin(losses) >= PATIENCE:
                break
        else:
            losses.append(None)
    return net if valid is None else losses


def run_variant(train, test, inner, valid, setup, signals, seed):
    """Epochs from the validation months, refit on the whole window, forecast of the test month."""
    rho = signals[setup['gate']]
    fit_data, valid_data, limit, unit = tensors(inner, valid, setup, rho)
    curves = [fit(fit_data, limit, setup, seed + s, MAX_EPOCHS, valid_data) for s in range(SEEDS)]
    shortest = min(map(len, curves))
    mean_curve = np.mean([c[:shortest] for c in curves], axis=0)
    epochs = int(np.argmin(mean_curve)) + 1
    # same scale for every variant: Huber loss relative to Hull-White on the validation months
    reference = (huber(valid_data[3] - valid_data[4], limit) * valid_data[5]).mean().item()

    fit_data, test_data, limit, unit = tensors(train, test, setup, rho)
    with torch.no_grad():
        outputs = []
        for s in range(SEEDS):
            with torch.enable_grad():
                net = fit(fit_data, limit, setup, seed + s, epochs)
            outputs.append(torch.stack(net(*test_data[:4])))
    forecast, gate = torch.stack(outputs).mean(0).numpy()
    return forecast * unit, gate, epochs, mean_curve.min() / reference


# ---------------------------------------------------------------- rolling window
_DATA = {}


def set_data(panel, alarms):
    _DATA.update(panel=panel, alarms=alarms)
    torch.set_num_threads(1)


def window(cp, month):
    """Training and test rows, and the split of the training rows for the internal validation."""
    panel, alarm = _DATA['panel'], _DATA['alarms'][month]
    panel = panel[(panel.cp == cp) & (panel.YM >= month - 36) & (panel.YM <= month)]
    (_, train, test), = [s for s in chronological_split(panel, test_months=1) if s[0] == month]
    train = train[train.QUOTE_DATE.isin(alarm.index)]        # warm-up of the alarm, early 2010 only
    assert test.QUOTE_DATE.isin(alarm.index).all()
    split = month - VALIDATION_MONTHS
    valid = train[train.YM >= split]
    inner = train[(train.YM < split) & (train.TARGET_DATE < split.start_time)]
    assert train.TARGET_DATE.max() < test.QUOTE_DATE.min() and inner.TARGET_DATE.max() < valid.QUOTE_DATE.min()
    return train, test, inner, valid, alarm


def ridge_forecast(train, test, inner, valid):
    """Hull-White plus a ridge regression of its residual on all the inputs."""
    names = VARIANTS['all']['features']

    def fit_predict(a, b, penalty):
        centre, scale, beta = a[names].median(), a[names].std(), fit_hw(a)
        X, Z = ((d[names] - centre) / scale for d in (a, b))
        model = Ridge(alpha=penalty * len(a)).fit(X.to_numpy(), a.y - hw_matrix(a) @ beta)
        return hw_matrix(b) @ beta + model.predict(Z.to_numpy())

    losses = [((valid.y - fit_predict(inner, valid, p))**2).sum() for p in PENALTIES]
    return fit_predict(train, test, PENALTIES[int(np.argmin(losses))])


def run_ridge(args):
    cp, month = args
    train, test, inner, valid, _ = window(cp, month)
    return ridge_forecast(train, test, inner, valid)


def run_window(args):
    """One side and one test month, all variants. The result is saved, so a stopped run can go on."""
    cp, month, variants, folder = args
    file = folder and folder / f'{month}_{cp}.parquet'
    if file and file.exists():
        return pd.read_parquet(file)
    train, test, inner, valid, alarm = window(cp, month)
    rule = regime_rule(train, test)
    signals = {'rule': pd.concat(rule), 'alarm': alarm}

    beta = fit_hw(train)
    out = test[['QUOTE_DATE', 'cp', 'DELTA', 'VIX', 'vega', 'y']].copy()
    out['test_month'], out['turbulent'] = str(month), out.QUOTE_DATE.map(rule[1])
    out['alarm_signal'] = out.QUOTE_DATE.map(alarm)
    out['limit'], out['hw'] = robust_limit(train.y - hw_matrix(train) @ beta), hw_matrix(test) @ beta
    seed = 1000 + 10 * (month.ordinal * 2 + (cp == 'P'))
    for name in variants:
        setup = DEFAULT | VARIANTS[name]
        out[name], out[f'gate_{name}'], out[f'epochs_{name}'], out[f'valid_{name}'] = run_variant(
            train, test, inner, valid, setup, signals, seed)
    if file:
        out.to_parquet(file)
    return out


def add_rules(f):
    """Forecasts that need no hindsight: variant selected on the validation months, and the average."""
    f = f.copy()
    names = list(VARIANTS)
    choice = f[[f'valid_{v}' for v in names]].to_numpy().argmin(1)
    f['choice'] = np.array(names)[choice]
    f['selected'] = f[names].to_numpy()[np.arange(len(f)), choice]
    f['gate_selected'] = f[[f'gate_{v}' for v in names]].to_numpy()[np.arange(len(f)), choice]
    f['average'] = f[names].mean(axis=1)
    f['market'] = f[[v for v in names if v not in ('quotes', 'all')]].mean(axis=1)
    f['gate_average'] = f[[f'gate_{v}' for v in names]].mean(axis=1)
    return f


# ---------------------------------------------------------------- evaluation
def adjusted_p(d, names, block=21, reps=5000):
    """One-sided p-values against Hull-White, corrected for having tried len(names) forecasts.

    Blocks of days are resampled; each t-statistic is compared with the largest one that luck alone
    produces among all the forecasts."""
    loss = pd.DataFrame({k: (d.y - d.hw)**2 - (d.y - d[k])**2 for k in names}).groupby(d.QUOTE_DATE).sum()
    t = loss.apply(t_stat)
    X = loss.to_numpy()
    n, error = len(X), X.mean(0) / t.to_numpy()                     # Newey-West standard error of the mean
    centred = X - X.mean(0)
    total = np.vstack([np.zeros(X.shape[1]), np.cumsum(np.vstack([centred, centred[:block]]), 0)])
    starts = np.random.default_rng(0).integers(0, n, (reps, n // block))
    means = (total[starts + block] - total[starts]).sum(1) / (n // block * block)
    largest = (means / error).max(1)
    return {k: (largest >= v).mean() for k, v in t.items()}


def comparison_table(f):
    names, tables = [*VARIANTS, *RULES], []
    for side, d in split_sides(f).items():
        for sample, g in {'all': d, 'calm': d[d.turbulent == 0], 'turbulent': d[d.turbulent == 1],
                          '2013-2016': d[d.QUOTE_DATE < '2017'], '2017-2019': d[d.QUOTE_DATE >= '2017']}.items():
            p = adjusted_p(g, names)
            t = compare(g, ['hw', *names]).assign(sample=sample, side=side)
            t['p_adjusted'] = t.model.map(p)
            tables.append(t)
    table = pd.concat(tables, ignore_index=True).rename(columns={'r2_zeta': 'error_saved',
                                                                 'r2_zeta_without_10_days': 'error_saved_without_10_days'})
    return table[['sample', 'side', 'model', 'rmse', 'mae', 'error_saved', 'dm_t', 'p_adjusted',
                  'error_saved_without_10_days', 'dm_t_without_10_days', 'dm_t_huber_loss', 'months_better', 'days_better']]


def against_base(f):
    """Every variant against the network of the assignment, both sides together and separately."""
    return pd.concat([compare(d, [k for k in [*VARIANTS, *RULES] if k != 'base'], reference='base').assign(side=side)
                      for side, d in split_sides(f).items()])[['side', 'model', 'r2_zeta', 'dm_t', 'dm_t_without_10_days']
                                                              ].rename(columns={'r2_zeta': 'error_saved'})


def window_table(f):
    """Validation loss (Hull-White = 1), epochs and the variant selected, per window."""
    columns = ['choice'] + [f'{c}_{v}' for c in ('valid', 'epochs') for v in VARIANTS]
    return f.groupby(['test_month', 'cp'])[columns].first().reset_index()


def monthly_table(f):
    """RMSE of each month and side."""
    rows = {}
    for key, d in f.groupby(['cp', 'test_month']):
        rows[key] = {k: np.sqrt(((d.y - d[k])**2).mean()) for k in ['hw', *VARIANTS, *RULES]}
    return pd.DataFrame.from_dict(rows, orient='index').rename_axis(['cp', 'test_month']).reset_index()


def common_spread_table(f):
    """Which part of the daily move is predicted: the common one or the gap between calls and puts?

    Daily average change of IV of calls C and puts P: common = (C + P) / 2, spread = (C - P) / 2.
    By put-call parity calls and puts should move together, so the spread is mostly noise in the
    quotes (for example option and SPY prices taken at slightly different times)."""
    names = ['y', 'hw', *VARIANTS, *RULES]
    day = f.groupby(['QUOTE_DATE', 'cp'])[names].mean().unstack()
    part = {'common': {k: (day[k].C + day[k].P) / 2 for k in names}, 'spread': {k: (day[k].C - day[k].P) / 2 for k in names}}
    total = sum(((p['y'] - p['hw'])**2).sum() for p in part.values())
    rows = []
    for k in [*VARIANTS, *RULES]:
        row = {'model': k}
        for name, p in part.items():
            saved = (p['y'] - p['hw'])**2 - (p['y'] - p[k])**2
            own = ((p['y'] - p['hw'])**2).sum()
            row |= {f'{name}_share_of_hw_error': own / total, f'{name}_error_saved': saved.sum() / own,
                    f'{name}_t': t_stat(saved), f'{name}_autocorrelation': p['y'].autocorr()}
        rows.append(row | {'correlation_calls_puts': day['y'].C.corr(day['y'].P)})
    return pd.DataFrame(rows)


def gate_table(f):
    """Average gate on calm and turbulent days."""
    regime = f.turbulent.map({0: 'calm', 1: 'turbulent'})
    return (f.groupby([f.cp.map(SIDES).rename('side'), regime.rename('regime')])
            [[f'gate_{k}' for k in [*VARIANTS, *RULE_GATES]]].mean().T.rename_axis('gate').reset_index())


# ---------------------------------------------------------------- checks
def check_no_look_ahead(raw, month=pd.Period('2018-02')):
    """Scramble everything unknown at the close of the first test day: the gate and the validation
    scores must not change for the variant that uses every input."""
    from regime_early_warning import warning_table
    rng = np.random.default_rng(0)
    dates = pd.to_datetime(raw.QUOTE_DATE)
    first = dates[dates >= month.start_time].min()
    later, unknown = (dates > first).to_numpy(), (dates >= first).to_numpy()
    fake = raw.copy()
    for col in ('VIX', 'SPY_LOG_RET', 'IV', 'DELTA'):
        fake.loc[later, col] = rng.permutation(fake.loc[later, col].to_numpy())
    fake.loc[later, 'UNDERLYING_LAST'] *= 1.1
    fake.loc[unknown, 'IV_DELTA'] = rng.normal(size=unknown.sum()) / 100
    results = []
    for data in (raw, fake):
        set_data(variant_panel(data), dict([alarm_gate((warning_table(data), month))]))
        out = run_window(('C', month, ['all'], None))
        results.append(out[out.QUOTE_DATE == first].reset_index(drop=True))
    a, b = results
    names = ['gate_all', 'epochs_all', 'valid_all', 'turbulent', 'alarm_signal']
    pd.testing.assert_frame_equal(a[names], b[names], rtol=1e-4, atol=1e-5)
    assert not np.allclose(a.y, b.y) and not np.allclose(a.hw, b.hw)        # the scramble did something


# ---------------------------------------------------------------- charts
HIGHLIGHT = {'base': ORANGE, 'selected': BLUE, 'average': AQUA}


def shade_regime(ax, f):
    turbulent = f.groupby('QUOTE_DATE').turbulent.first()
    ax.fill_between(turbulent.index, 0, 1, where=turbulent == 1, transform=ax.get_xaxis_transform(),
                    color=ORANGE, alpha=.15, lw=0, step='post')
    ax.grid(axis='x', visible=False)


def plot_variants(table, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.4), sharey=True, layout='constrained')
    header(fig, 'Every variant against Hull-White', 'Squared error saved, out of sample, 84 months. Right of zero: better '
           'than Hull-White. p = chance of such a result by luck, given all the variants tried.', top=.91)
    names = [*VARIANTS, *RULES]
    y = np.r_[np.arange(len(names), len(RULES), -1), np.arange(len(RULES))[::-1]].astype(float)
    for ax, side in zip(axes, ('Call', 'Put')):
        t = table[(table['sample'] == 'all') & (table.side == side)].set_index('model').loc[names]
        ax.axvline(0, color=INK2, lw=1)
        ax.axhline(len(RULES) - .2, color=GREY, lw=1, ls=(0, (4, 4)))
        ax.plot(t.error_saved * 100, y, 'o', color=BLUE, ms=9, label='All days')
        ax.plot(t.error_saved_without_10_days * 100, y, 'o', mfc='white', mec=BLUE, mew=1.8, ms=8,
                label=f'Without the {INFLUENTIAL_DAYS} most influential days')
        for yi, p in zip(y, t.p_adjusted):
            ax.annotate('p < 0.01' if p < .01 else f'p = {p:.2f}', (1.01, yi), xycoords=('axes fraction', 'data'), va='center', fontsize=9, color=INK2)
        ax.set(title=f'{side}s', yticks=y, yticklabels=[NAMES[k] for k in names], xlabel='Squared error saved (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', ncols=2, bbox_to_anchor=(.99, .995))
    save(fig, path)


def plot_monthly(monthly, path):
    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True, layout='constrained', height_ratios=[1.3, 1, 1.3, 1])
    header(fig, 'Error in each of the 84 test months',
           'RMSE of the forecast of ΔIV in vol points, and difference from Hull-White (below zero: the network is better).', top=.925)
    for i, (cp, side) in enumerate(SIDES.items()):
        m = monthly[monthly.cp == cp]
        x = pd.PeriodIndex(m.test_month, freq='M').to_timestamp()
        axes[2 * i].plot(x, m.hw, color=GREY, lw=3, label='Hull-White')
        axes[2 * i].plot(x, m.average, color=BLUE, lw=1.4, label=NAMES['average'])
        axes[2 * i].set(title=f'{side}s: RMSE', ylabel='Vol points')
        axes[2 * i].set_ylim(bottom=0)
        gap = (m.average / m.hw - 1) * 100
        axes[2 * i + 1].axhline(0, color=INK2, lw=1)
        axes[2 * i + 1].bar(x, gap, width=22, color=np.where(gap < 0, BLUE, ORANGE), lw=0)
        axes[2 * i + 1].set(title=f'{side}s: RMSE of the average of all variants against Hull-White '
                                  f'(better in {(gap < 0).sum()} months of {len(gap)})', ylabel='%')
    axes[0].legend(loc='upper left', ncols=2)
    for ax in axes:
        ax.grid(axis='x', visible=False)
    year_axis(axes[-1], x)
    axes[-1].set_xlim(x[0] - pd.Timedelta(days=20), x[-1] + pd.Timedelta(days=20))
    save(fig, path)


def plot_gate(f, path):
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, layout='constrained')
    header(fig, 'Gate opening and market regime', 'Daily average gate: 0 = pure Hull-White, 1 = pure ML. '
           'Shaded: turbulent at t-1 (VIX rule of Task 2).', top=.915)
    for ax, (cp, side) in zip(axes, SIDES.items()):
        d = f[f.cp == cp].groupby('QUOTE_DATE')
        for k, color in (('base', ORANGE), ('alarm', BLUE), ('average', AQUA)):
            ax.plot(d[f'gate_{k}'].mean(), color=color, lw=1.8 if k == 'average' else .9, label=NAMES[k])
        ax.set(title=f'{side}s', ylabel='Gate', ylim=(0, 1))
    axes[0].legend(loc='upper left', ncols=3)
    axes[2].plot(f.groupby('QUOTE_DATE').alarm_signal.first(), color=INK2, lw=1)
    axes[2].set(title='Regime signal given to the gate: 5-day alarm of Task 2', ylabel='Probability', ylim=(0, 1))
    for ax in axes:
        shade_regime(ax, f)
    year_axis(axes[2], pd.DatetimeIndex(np.sort(f.QUOTE_DATE.unique())))
    save(fig, path)


def plot_cumulative(f, path):
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, layout='constrained')
    header(fig, 'When do the variants win or lose?', 'Squared error saved against Hull-White, cumulated, in % of the total '
           'Hull-White error. Rising: better than Hull-White. Grey: the other variants. Shaded: turbulent.', top=.91)
    for ax, (cp, side) in zip(axes, SIDES.items()):
        d = f[f.cp == cp]
        ref = (d.y - d.hw)**2
        ax.axhline(0, color=INK2, lw=1)
        for k in [*(v for v in VARIANTS if v not in HIGHLIGHT), *HIGHLIGHT]:
            saved = (ref - (d.y - d[k])**2).groupby(d.QUOTE_DATE).sum().cumsum() / ref.sum() * 100
            ax.plot(saved, color=HIGHLIGHT.get(k, '#c9c9c9'), lw=2 if k in HIGHLIGHT else 1,
                    label=NAMES[k] if k in HIGHLIGHT else None)
        ax.set(title=f'{side}s', ylabel='Cumulated saving (%)')
        shade_regime(ax, f)
    axes[0].legend(loc='upper left', ncols=3)
    year_axis(axes[1], saved.index)
    save(fig, path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Variants of the gated network, rolling window')
    ap.add_argument('data', nargs='?', default=DATA)
    ap.add_argument('--out', type=Path, default=HERE / 'iv_variants_output')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--tables-only', action='store_true', help='reuse the saved windows')
    args = ap.parse_args()
    folder = args.out / 'windows'
    folder.mkdir(parents=True, exist_ok=True)

    if args.tables_only:
        f = pd.read_parquet(folder / 'all.parquet')
    else:
        from regime_classifier import test_months
        from regime_early_warning import warning_table
        raw = pd.read_parquet(args.data)
        check_no_look_ahead(raw)
        print('Look-ahead checks passed', flush=True)
        table, panel = warning_table(raw), variant_panel(raw)
        months = test_months(table)
        with ProcessPoolExecutor(args.jobs) as pool:
            alarms = dict(pool.map(alarm_gate, [(table, m) for m in months]))
        print('Regime signal ready', flush=True)
        jobs = [(cp, m, list(VARIANTS), folder) for m in months for cp in SIDES]
        with ProcessPoolExecutor(args.jobs, initializer=set_data, initargs=(panel, alarms)) as pool:
            frames = []
            for i, out in enumerate(pool.map(run_window, jobs), 1):
                frames.append(out)
                if i % 24 == 0:
                    print(f'{i} of {len(jobs)} windows', flush=True)
            f = pd.concat(frames, ignore_index=True)
            f['ridge'] = np.concatenate(list(pool.map(run_ridge, [j[:2] for j in jobs])))
        f.to_parquet(folder / 'all.parquet')

    f['YM'] = pd.PeriodIndex(f.test_month, freq='M')
    assert f.groupby('cp').test_month.nunique().eq(84).all()
    f = add_rules(f)
    table, base = comparison_table(f), against_base(f)
    windows, monthly, gate, level = window_table(f), monthly_table(f), gate_table(f), common_spread_table(f)
    for name, t in {'variants': table, 'against_assignment_network': base, 'windows': windows,
                    'monthly_rmse': monthly, 'gate_by_regime': gate, 'common_and_spread': level}.items():
        t.to_csv(args.out / f'{name}.csv', index=False)
    plot_variants(table, args.out / '1_variants.png')
    plot_monthly(monthly, args.out / '2_monthly_rmse.png')
    plot_gate(f, args.out / '3_gate_and_regime.png')
    plot_cumulative(f, args.out / '4_cumulative.png')

    pd.set_option('display.width', 220, 'display.max_columns', 30)
    print(table.round(4).to_string(index=False))
    print(base.round(4).to_string(index=False))
    print(windows.groupby('cp').choice.value_counts().to_string())
    print(gate.round(3).to_string(index=False))
    print(level.round(3).to_string(index=False))
    print(f'Tables and charts saved in {args.out}')


if __name__ == '__main__':
    main()
