"""
Task 2: predict at the close of day t0 whether day t1 (the next one) is calm or turbulent, and turn
the prediction into the sigmoid routing operator of the brief.

    rho(v; tau, s) = 1 / (1 + exp(-s (v - tau)))        0 = quiet, 1 = turbulent

LABEL (rule of regime_detection.py)
  Day t is turbulent if signal(t) > 80th percentile of that signal over the previous 756 days.
  Three labels: vov = vol-of-vol (the v_t of the brief), vix and rv (realised volatility).
  The rule needs three years of history, so no label exists before December 2012. In training the
  threshold is therefore the 80th percentile of the 36-month window itself, which is known when the
  model is trained. The test always uses the original rule.

BOTH CHANGES MATTER: the start of turbulence (calm at t0, turbulent at t1) and its end (turbulent at
t0, calm at t1). Changes are rare, so each of the four cases (stays calm, starts, stays turbulent,
ends) gets the same total weight in training.
  score : raw output. Used to warn of a change: a start if score > 0.5 on a calm day, an end if
          score < 0.5 on a turbulent day.
  prob  : score with the weights undone (known shift of the log-odds): the probability of a
          turbulent t1. Used for the regime forecast (prob > 0.5) and for the calibration.

MODELS
  router   : rho(v; tau, s) of the brief, v = the signal of the label at t0. tau and s are learned by
             a logistic regression on v alone, without weights, so rho is a probability.
  logistic : logistic regression on all inputs, i.e. sigmoid(s (v - tau) + linear(x)), the form of
             VolatilityRegimeRouter in the brief.
  network  : one hidden layer of 8 tanh units, average of 5 random starts.
Inputs of logistic and network, all known at t0: the seven features, today's regime, and the gap
between the signal carried to t1 and the threshold of t1. Vol-of-vol and realised volatility at t1
use 21 daily changes, of which 20 are known at t0: "carried" is the signal computed on those 20.
The threshold of t1 only uses days up to t0.

PROTOCOL (Task 1): train on 36 months, test on the next one, 84 times; training days whose t1 falls
in the test month are dropped; median and std come from the training window only.

Usage: python regime_classifier.py [path_to_parquet] [--out DIR] [--jobs N]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')              # one thread per process: the matrices are small

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Patch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from hw_forecast import AQUA, BLUE, GREY, INK, INK2, ORANGE, WINDOW, save
from regime_detection import MIN_HISTORY, PERCENTILE, RV_DAYS, daily_signals, regimes, shade
from task1_preprocessing import (TEST_MONTHS, TRAIN_MONTHS, VOV_DAYS, add_features, chronological_split,
                                 filter_panel)

HERE = Path(__file__).resolve().parent
FEATURES = {
    'SPY_LOG_RET': 'SPY log return', 'ABS_DELTA': '|Δ|, daily average', 'DELTA_SQ': 'Δ², daily average',
    'DTE': 'DTE, daily average', 'VIX': 'VIX', 'VOL_OF_VOL': 'Vol-of-vol', 'RV': 'Realised volatility',
}
LABELS = {'vov': 'Vol-of-vol', 'vix': 'VIX', 'rv': 'Realised volatility'}
INPUTS = [*FEATURES, 'TODAY', 'GAP']            # TODAY and GAP are different for each label
MODELS = {'network': 'Network', 'logistic': 'Logistic regression', 'router': 'Router ρ(v; τ, s)'}
COLORS = {'network': BLUE, 'logistic': ORANGE, 'router': AQUA}
HIDDEN, PENALTY, LOGISTIC_C, ROUTER_C = 8, 1e-3, 1.0, 1e3
SEEDS, STEPS, LEARNING_RATE = 5, 300, 0.02


# ---------------------------------------------------------------- data
def carried_signals(panel, signals):
    """Signals of t1 as far as they are known at t0: the 21-day windows without their last day."""
    day = panel.groupby('QUOTE_DATE')
    change = day.IV_DELTA.mean().shift(1)               # completed by the close of the day
    return pd.DataFrame({'vov': change.rolling(VOV_DAYS - 1, min_periods=9).std() * 100, 'vix': signals.vix,
                         'rv': day.SPY_LOG_RET.first().rolling(RV_DAYS - 1).std() * np.sqrt(252) * 100})


def daily_table(raw):
    """One row per open market day t0: features, signals, regime at t0 and at t1."""
    df = raw.copy()
    df['QUOTE_DATE'] = pd.to_datetime(df.QUOTE_DATE)
    panel = add_features(filter_panel(df)[0])
    # the regime belongs to the day, not to the option: option features are daily averages
    table = panel.groupby('QUOTE_DATE')[[f for f in FEATURES if f != 'RV']].mean()
    signals = daily_signals(raw)
    table['RV'] = signals.rv
    table['TARGET_DATE'] = table.index.to_series().shift(-1)
    table['YM'] = table.index.to_period('M')
    today, carried = regimes(signals).astype(float), carried_signals(panel, signals)
    next_threshold = signals.rolling(WINDOW, min_periods=MIN_HISTORY).quantile(PERCENTILE)  # days up to t0
    for k in LABELS:
        table[f'signal_{k}'], table[f'carried_{k}'] = signals[k], carried[k]
        table[f'today_{k}'] = today[k]
        table[f'gap_{k}'] = np.log(carried[k] / next_threshold[k])
        table[f'y_{k}'] = today[k].reindex(table.TARGET_DATE).to_numpy()
    return table.dropna(subset=['TARGET_DATE'])


def label_window(train, table):
    """Regimes and gap of the training days, with the percentile of the window itself as threshold."""
    train = train.copy()
    for k in LABELS:
        known = table.loc[train.index[0]:train.TARGET_DATE.max(), f'signal_{k}']
        limit = known.quantile(PERCENTILE)
        train[f'today_{k}'] = (train[f'signal_{k}'] > limit).astype(float)
        train[f'y_{k}'] = (known.loc[train.TARGET_DATE] > limit).to_numpy(float)
        train[f'gap_{k}'] = np.log(train[f'carried_{k}'] / limit)
    return train


def model_inputs(train, test):
    """Standardised inputs [label, day, input], with the median and std of the training window."""
    out = []
    for d in (train, test):
        blocks = []
        for k in LABELS:
            cols = [*FEATURES, f'today_{k}', f'gap_{k}']
            centre, scale = train[cols].median(), train[cols].std()
            blocks.append(((d[cols] - centre) / scale).to_numpy(float))
        out.append(np.stack(blocks))
    return out


# ---------------------------------------------------------------- models
def change_weights(Y, today):
    """Weights [label, day] that give the four cases the same total, and the log-odds they add.

    The log-odds shift is returned for calm and for turbulent days at t0 [label, 2]."""
    W, shift = np.zeros_like(Y), np.zeros((len(Y), 2))
    for j, (y, now) in enumerate(zip(Y, today)):
        for state in (0, 1):
            n = [((now == state) & (y == v)).sum() for v in (0, 1)]
            assert min(n) > 0, 'a training window without a start or an end of turbulence'
            for v in (0, 1):
                W[j, (now == state) & (y == v)] = y.size / (4 * n[v])
            shift[j, state] = np.log(n[0] / n[1])
    return W, shift


def fit_network(Z, Y, W, hidden=HIDDEN, penalty=PENALTY):
    """Train one network per label and random start, all together. Z is [label, day, input]."""
    n_labels, _, k = Z.shape
    gen = torch.Generator().manual_seed(0)
    X, y, w = (torch.tensor(a).repeat_interleave(SEEDS, 0) for a in (Z, Y, W))
    B = n_labels * SEEDS

    def init(*shape, scale):
        return (torch.randn(*shape, generator=gen, dtype=torch.float64) * scale).requires_grad_()

    W1, b1 = init(B, k, hidden, scale=k**-.5), init(B, 1, hidden, scale=.5)
    W2, b2 = init(B, hidden, 1, scale=hidden**-.5), init(B, 1, 1, scale=.1)
    params = [W1, b1, W2, b2]

    def logit(X):
        return (torch.tanh(X @ W1 + b1) @ W2 + b2)[..., 0]

    optimiser = torch.optim.Adam(params, lr=LEARNING_RATE)
    for _ in range(STEPS):
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit(X), y, weight=w, reduction='none').mean(1)
        (loss + penalty * ((W1**2).sum((1, 2)) + (W2**2).sum((1, 2)))).sum().backward()
        optimiser.step()

    def predict(Znew):
        """Log-odds [label, day], averaged over the random starts."""
        with torch.no_grad():
            out = logit(torch.tensor(Znew).repeat_interleave(SEEDS, 0))
        return out.reshape(n_labels, SEEDS, -1).mean(1).numpy()

    def effects(Znew):
        """Average slope of the log-odds with respect to each input [label, input]."""
        Xg = torch.tensor(Znew).repeat_interleave(SEEDS, 0).requires_grad_()
        slope, = torch.autograd.grad(logit(Xg).sum(), Xg)
        return slope.mean(1).reshape(n_labels, SEEDS, k).mean(1).numpy()

    return predict, effects


def rho(v, tau, s):
    """The sigmoid routing operator of the brief."""
    return expit(s * (np.asarray(v) - tau))


def fit_router(v, y):
    """tau and s of rho(v; tau, s), in the units of v, by logistic regression."""
    centre, scale = v.mean(), v.std()
    fit = LogisticRegression(C=ROUTER_C, max_iter=1000).fit(((v - centre) / scale)[:, None], y)
    s = fit.coef_[0, 0] / scale
    return centre - fit.intercept_[0] / s, s


# ---------------------------------------------------------------- rolling window
def fit_window(table, month, options=None):
    """Train on the 36 months before `month`. Returns (train, test, weights): the first two are the
    days of each period with scores and probabilities, the third what the models learned."""
    options = options or {}
    train, test = next((a, b) for m, a, b in chronological_split(table) if m == month)
    train = label_window(train.dropna(subset=[*FEATURES]), table)       # 21 warm-up days in January 2010
    assert train.TARGET_DATE.max() < test.index.min()
    test = test.copy()

    Z, Z_test = model_inputs(train, test)
    Y, today = (np.stack([train[f'{c}_{k}'] for k in LABELS]) for c in ('y', 'today'))
    W, shift = change_weights(Y, today)
    predict, effects = fit_network(Z, Y, W, options.get('hidden', HIDDEN), options.get('penalty', PENALTY))
    linear = [LogisticRegression(C=options.get('C', LOGISTIC_C), max_iter=1000).fit(z, y, sample_weight=w)
              for z, y, w in zip(Z, Y, W)]
    slope, rows = effects(Z), []
    for j, k in enumerate(LABELS):
        tau, s = fit_router(train[f'signal_{k}'].to_numpy(), Y[j])
        persistence = [Y[j][today[j] == state].mean() for state in (0, 1)]
        for d, z in ((train, Z), (test, Z_test)):
            now = d[f'today_{k}'].to_numpy(int)
            for name, logit in (('network', predict(z)[j]), ('logistic', linear[j].decision_function(z[j]))):
                d[f'score_{name}_{k}'] = expit(logit)
                d[f'prob_{name}_{k}'] = expit(logit - shift[j][now])
            d[f'prob_router_{k}'] = rho(d[f'signal_{k}'], tau, s)
            d[f'score_router_{k}'] = expit(s * (d[f'signal_{k}'] - tau) + shift[j][now])     # same cut as the others
            d[f'prob_today_{k}'] = np.take(persistence, now)
        rows.append({'test_month': str(month), 'label': k, 'n_train': len(train),
                     'starts': int(((today[j] == 0) & (Y[j] == 1)).sum()),
                     'ends': int(((today[j] == 1) & (Y[j] == 0)).sum()),
                     'threshold': train[f'signal_{k}'].quantile(PERCENTILE), 'tau': tau, 's': s,
                     **{f'logistic_{f}': c for f, c in zip(INPUTS, linear[j].coef_[0])},
                     **{f'network_{f}': c for f, c in zip(INPUTS, slope[j])}})
    return train, test, rows


def run_month(args):
    torch.set_num_threads(1)
    _, test, rows = fit_window(*args)
    return test.filter(regex='^(TARGET_DATE|signal|today|gap|y|score|prob)'), rows


def test_months(table):
    return sorted(table.YM.unique())[TRAIN_MONTHS:TRAIN_MONTHS + TEST_MONTHS]


def walk_forward(table, pool, **options):
    results = list(pool.map(run_month, [(table, m, options) for m in test_months(table)], chunksize=4))
    return pd.concat([d for d, _ in results]), pd.DataFrame([r for _, rows in results for r in rows])


# ---------------------------------------------------------------- evaluation
def hits(call, y):
    """Precision, recall and F1 of the calls."""
    tp = (call & y).sum()
    return (tp / call.sum() if call.any() else np.nan), tp / y.sum(), 2 * tp / (call.sum() + y.sum())


def regime_table(daily):
    """Forecast of the regime of t1, all days. A day is called turbulent when prob > 0.5."""
    rows = []
    for k in LABELS:
        y, now = daily[f'y_{k}'] == 1, daily[f'today_{k}'] == 1
        rules = {name: (daily[f'prob_{m}_{k}'], daily[f'prob_{m}_{k}'] > .5) for m, name in MODELS.items()}
        rules |= {'Tomorrow = today': (daily[f'prob_today_{k}'], now), 'Always calm': (0. * now, now & False)}
        for name, (prob, call) in rules.items():
            precision, recall, f1 = hits(call, y)
            rows.append({'label': k, 'predictor': name, 'days': len(y), 'turbulent_days': y.mean(),
                         'auc': roc_auc_score(y, now if name == 'Tomorrow = today' else prob), 'precision': precision, 'recall': recall, 'f1': f1,
                         'accuracy': (call == y).mean(), 'brier': ((prob - y)**2).mean()})
    return pd.DataFrame(rows)


def change_days(daily, k, change):
    """Days on which the change is possible, whether it happened, and the sign of the score."""
    d = daily[daily[f'today_{k}'] == (change == 'end')]
    return d, d[f'y_{k}'] == (change == 'start'), 1 if change == 'start' else -1


def change_table(daily):
    """Starts among the calm days and ends among the turbulent days. "Tomorrow = today" and
    "always calm" cannot warn of a start, and the first never warns of an end."""
    rows = []
    for k in LABELS:
        for change in ('start', 'end'):
            d, y, sign = change_days(daily, k, change)
            for m, name in MODELS.items():
                score = d[f'score_{m}_{k}']
                call = sign * (score - .5) > 0
                precision, recall, _ = hits(call, y)
                rows.append({'label': k, 'change': change, 'predictor': name, 'days': len(d), 'changes': int(y.sum()),
                             'auc': roc_auc_score(y, sign * score), 'warnings': int(call.sum()),
                             'caught': int((call & y).sum()), 'recall': recall, 'precision': precision,
                             'false_alarm_rate': call[~y].mean()})
    return pd.DataFrame(rows)


def interval_table(daily, block=21, reps=1000):
    """90% intervals; blocks of days are resampled, because regimes persist."""
    rng = np.random.default_rng(0)
    n = len(daily)
    starts = rng.integers(0, n - block + 1, (reps, int(np.ceil(n / block))))
    draws = [(s[:, None] + np.arange(block)).ravel()[:n] for s in starts]

    def auc(y, score):
        return roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan

    rows = []
    for k in LABELS:
        y, now = (daily[f'{c}_{k}'].to_numpy() == 1 for c in ('y', 'today'))
        net, router = (daily[f'score_{m}_{k}'].to_numpy() for m in ('network', 'router'))
        call = daily[f'prob_network_{k}'].to_numpy() > .5

        def values(i):
            c, t = i[~now[i]], i[now[i]]
            start, end = auc(y[c], net[c]), auc(~y[t], -net[t])
            return (hits(call[i], y[i])[2] - hits(now[i], y[i])[2], start, start - auc(y[c], router[c]),
                    end, end - auc(~y[t], -router[t]))

        names = ['F1, network minus tomorrow = today', 'AUC of starts, network',
                 'AUC of starts, network minus router', 'AUC of ends, network', 'AUC of ends, network minus router']
        sample = np.array([values(i) for i in draws])
        for name, value, low, high in zip(names, values(np.arange(n)), *np.nanquantile(sample, [.05, .95], axis=0)):
            rows.append({'label': k, 'quantity': name, 'value': value, 'low': low, 'high': high})
    return pd.DataFrame(rows)


def reliability(prob, y, edges=(0, .05, .2, .4, .6, .8, 1)):
    """Mean probability, observed frequency and number of days in each probability bin."""
    bins = pd.cut(prob, edges, include_lowest=True)
    return pd.DataFrame({'prob': prob, 'y': y}).groupby(bins, observed=True).agg(
        prob=('prob', 'mean'), observed=('y', 'mean'), days=('y', 'size'))


def sensitivity_table(table, daily, pool):
    """Other settings of the models. None of these chose the model."""
    runs = {'as reported': None, '4 hidden units': {'hidden': 4}, '16 hidden units': {'hidden': 16},
            'stronger penalties (x 10)': {'penalty': PENALTY * 10, 'C': LOGISTIC_C / 10},
            'weaker penalties (/ 10)': {'penalty': PENALTY / 10, 'C': LOGISTIC_C * 10}}
    tables = [change_table(daily if o is None else walk_forward(table, pool, **o)[0]).assign(variant=name)
              for name, o in runs.items()]
    out = pd.concat(tables)
    return out[out.predictor != MODELS['router']][['variant', 'label', 'change', 'predictor', 'auc', 'recall', 'precision']]


# ---------------------------------------------------------------- checks
def check_no_look_ahead(raw, table, month=pd.Period('2018-02')):
    """Scramble everything unknown at the close of the first test day: its prediction must not change."""
    rng = np.random.default_rng(0)
    first = table.index[table.YM == month][0]
    fake = raw.copy()
    dates = pd.to_datetime(raw.QUOTE_DATE)
    future, unknown = (dates > first).to_numpy(), (dates >= first).to_numpy()
    for col in ['VIX', 'SPY_LOG_RET', 'IV', 'DELTA', 'DTE']:
        fake.loc[future, col] = rng.permutation(fake.loc[future, col].to_numpy())
    fake.loc[unknown, 'IV_DELTA'] = rng.normal(size=unknown.sum())
    (true, w_true), (scrambled, w_fake) = (run_month((t, month)) for t in (table, daily_table(fake)))
    pd.testing.assert_frame_equal(pd.DataFrame(w_true), pd.DataFrame(w_fake))
    known = [c for c in true if not c.startswith('y_')]
    pd.testing.assert_series_equal(true.loc[first, known], scrambled.loc[first, known])
    assert not np.allclose(true.score_network_vix.iloc[1:4], scrambled.score_network_vix.iloc[1:4])


# ---------------------------------------------------------------- charts
def header(fig, title, subtitle, top=0.90):
    fig.get_layout_engine().set(rect=(0, 0, 1, top), h_pad=0.08, w_pad=0.08)
    fig.text(0.012, 0.965, title, fontsize=14, fontweight='bold')
    fig.text(0.012, 0.932, subtitle, fontsize=10, color=INK2)


def year_axis(ax, index):
    ax.set_xlim(index[0], index[-1])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))


def plot_probability(daily, path):
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, sharey=True, layout='constrained')
    header(fig, 'Predicted probability of a turbulent day and what then happened',
           'Network, out of sample. Each value is placed on the day t1 it predicts and was known at the close of t0.')
    d = daily.set_index('TARGET_DATE')
    for ax, (k, name) in zip(axes, LABELS.items()):
        shade(ax, d[f'y_{k}'] == 1)
        ax.plot(d.index, d[f'prob_network_{k}'], color=BLUE, lw=1)
        ax.set(title=f'Label: {name}', ylabel='Probability', ylim=(-.03, 1.03))
        ax.grid(axis='x', visible=False)
    year_axis(axes[-1], d.index)
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, label='Predicted probability'),
                        Patch(color=ORANGE, alpha=.28, lw=0, label='Day was turbulent')],
               loc='upper right', bbox_to_anchor=(0.995, 0.995), ncols=2)
    save(fig, path)


def plot_changes(daily, path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), sharex=True, sharey=True, layout='constrained')
    header(fig, 'Does it see the change coming? ROC curves',
           'Top: starts, on days that are calm at t0. Bottom: ends, on days that are turbulent at t0. '
           'Dotted: coin toss, the level of "tomorrow = today".')
    for row, change in enumerate(('start', 'end')):
        for ax, (k, name) in zip(axes[row], LABELS.items()):
            d, y, sign = change_days(daily, k, change)
            ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=':')
            text = []
            for m, label in MODELS.items():
                score = sign * d[f'score_{m}_{k}']
                fpr, tpr, _ = roc_curve(y, score)
                ax.plot(fpr, tpr, color=COLORS[m], lw=1.8, label=label)
                call = score > sign * .5
                ax.plot(call[~y].mean(), call[y].mean(), 'o', color=COLORS[m], ms=8, mec='white')
                text.append(f'{label}  {roc_auc_score(y, score):.2f}')
            ax.set_title(f'{name}: {y.sum()} {change}s in {len(d):,} days', fontsize=11)
            ax.text(.97, .05, '\n'.join(['AUC', *text]), ha='right', va='bottom', transform=ax.transAxes,
                    fontsize=9.5, color=INK)
            ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02))
        axes[row, 0].set_ylabel(f'{change.capitalize()}s caught')
    for ax in axes[1]:
        ax.set_xlabel('False alarms, share of the other days')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(0.995, 0.995), ncols=3)
    save(fig, path)


def plot_calibration(daily, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4), sharex=True, sharey=True, layout='constrained')
    header(fig, 'Calibration: does 60% mean 60%?', 'Days grouped by predicted probability; the small numbers are '
           'the days in each group (network). On the diagonal the probability is right.', top=0.84)
    fig.texts[0].set_y(.94), fig.texts[1].set_y(.885)
    for ax, (k, name) in zip(axes, LABELS.items()):
        ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=':')
        for m, label in MODELS.items():
            r = reliability(daily[f'prob_{m}_{k}'], daily[f'y_{k}'])
            ax.plot(r.prob, r.observed, 'o-', color=COLORS[m], lw=1.8, ms=7, mec='white', label=label)
            if m == 'network':
                for _, b in r.iterrows():
                    ax.annotate(f'{b.days:.0f}', (b.prob, b.observed), xytext=(7, -12), textcoords='offset points',
                                fontsize=9, color=INK2, zorder=5,
                                bbox={'fc': 'white', 'ec': 'none', 'pad': .6, 'alpha': .85})
        ax.set(title=name, xlabel='Predicted probability', xlim=(-.03, 1.08), ylim=(-.05, 1.05))
    axes[0].set_ylabel('Share of days that were turbulent')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(0.995, 0.99), ncols=3)
    save(fig, path)


def plot_weights(weights, path):
    """Average over the 84 trainings, with the range of the central 80% of them."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.8), sharex=True, sharey=True, layout='constrained')
    header(fig, 'What the models learned', 'Change in the log-odds of a turbulent t1 when the input rises by one '
           'standard deviation: average of the 84 trainings and range of the central 80%.', top=0.85)
    fig.texts[0].set_y(.945), fig.texts[1].set_y(.893)
    names = [*FEATURES.values(), 'Regime at t0', 'Carried signal vs threshold']
    y = np.arange(len(INPUTS))[::-1]
    for ax, (k, name) in zip(axes, LABELS.items()):
        w = weights[weights.label == k]
        ax.axvline(0, color=INK2, lw=1)
        for m, offset in (('network', .14), ('logistic', -.14)):
            v = w[[f'{m}_{f}' for f in INPUTS]]
            ax.hlines(y + offset, v.quantile(.1), v.quantile(.9), color=COLORS[m], lw=2, alpha=.5)
            ax.plot(v.mean(), y + offset, 'o', color=COLORS[m], ms=7, mec='white', label=MODELS[m])
        ax.set_yticks(y, names)
        ax.set(title=f'Label: {name}', xlabel='Effect on the log-odds')
        ax.grid(axis='y', visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(0.995, 0.99), ncols=2)
    save(fig, path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Network that predicts tomorrow's volatility regime")
    ap.add_argument('data', nargs='?', default=HERE / 'option_dataset.parquet.gzip')
    ap.add_argument('--out', type=Path, default=HERE / 'classifier_output')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1), help='parallel processes')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    raw = pd.read_parquet(args.data)
    table = daily_table(raw)
    check_no_look_ahead(raw, table)

    with ProcessPoolExecutor(args.jobs) as pool:
        daily, weights = walk_forward(table, pool)
        sensitivity = sensitivity_table(table, daily, pool)
    assert weights.test_month.nunique() == TEST_MONTHS and daily.notna().all().all()

    daily.rename_axis('date').to_csv(args.out / 'daily.csv', float_format='%.5f')
    weights.to_csv(args.out / 'weights.csv', index=False, float_format='%.5f')
    tables = {'regime_scores': regime_table(daily), 'change_scores': change_table(daily),
              'intervals': interval_table(daily), 'sensitivity': sensitivity}
    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 200)
    print(f'{len(daily):,} test days, {daily.index[0]:%Y-%m-%d} to {daily.index[-1]:%Y-%m-%d}')
    for name, t in tables.items():
        t.to_csv(args.out / f'{name}.csv', index=False, float_format='%.4f')
        print(t.round(3).to_string(index=False), '\n')
    plot_probability(daily, args.out / '1_probability.png')
    plot_changes(daily, args.out / '2_starts_and_ends.png')
    plot_calibration(daily, args.out / '3_calibration.png')
    plot_weights(weights, args.out / '4_weights.png')
    print(f'Look-ahead check passed. Tables and charts saved in {args.out}')


if __name__ == '__main__':
    main()
