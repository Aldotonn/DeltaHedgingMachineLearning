"""
Task 2, step 3: a small neural network that predicts tomorrow's volatility regime.

    input  : seven features known at the close of day t-1
    output : rho = probability that day t is turbulent
The only goal is to predict the regime. Hedging errors are not used anywhere in this file.

LABEL (rule of regime_detection.py)
  Day t is turbulent if signal(t) > 80th percentile of that signal over the previous 756 days.
  Four labels, one network each: vix (the main one), vov, rv, and combined = at least two of three.
  The rule needs three years of history, so no label exists before 2013, while the first training
  window is 2010-2012. In training a day is therefore turbulent if its signal is above the 80th
  percentile of the 36-month training window itself. That percentile is known when the network is
  trained. The test always uses the original rule.

MODELS, both with class weights (calm and turbulent days count the same in training)
  logistic : rho = 1 / (1 + exp(-s(v - tau))), v = weighted sum of the features, |weights| = 1
  network  : one hidden layer of 8 tanh units and a sigmoid output; average of 5 random starts
Class weights inflate the probability of the rare class. `score` is the raw output, and a day is
called turbulent when score > 0.5. `prob` undoes the weights (known shift of the log-odds) and is
the number to read as a probability.

BASELINES
  tomorrow = today    : repeat today's regime
  distance today      : today's signal divided by today's threshold, a continuous version of it
  always calm

PROTOCOL (Task 1): train on 36 months, test on the next one, 84 times; training days whose outcome
falls in the test month are dropped; median and std come from the training window only.
Network size and penalties were fixed beforehand; sensitivity.csv shows other choices.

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

from hw_forecast import AQUA, BLUE, GREY, INK, INK2, ORANGE, save
from regime_detection import PERCENTILE, daily_signals, regimes, shade, thresholds
from task1_preprocessing import TEST_MONTHS, TRAIN_MONTHS, add_features, chronological_split, filter_panel

HERE = Path(__file__).resolve().parent
FEATURES = {
    'SPY_LOG_RET': 'SPY log return', 'ABS_DELTA': '|Δ|, daily average', 'DELTA_SQ': 'Δ², daily average',
    'DTE': 'DTE, daily average', 'VIX': 'VIX', 'VOL_OF_VOL': 'Vol-of-vol', 'RV': 'Realised volatility',
}
OPTION_FEATURES = ['ABS_DELTA', 'DELTA_SQ', 'DTE']
LABELS = {'vix': 'VIX', 'vov': 'Vol-of-vol', 'rv': 'Realised volatility', 'combined': 'Combined (2 of 3)'}
OWN_SIGNAL = {'vix': ['VIX'], 'vov': ['VOL_OF_VOL'], 'rv': ['RV'], 'combined': ['VIX', 'VOL_OF_VOL', 'RV']}
SIGNALS = ['vix', 'vov', 'rv']
MODELS = {'network': 'Network', 'logistic': 'Logistic regression'}
HIDDEN, PENALTY, LOGISTIC_C = 8, 1e-3, 1.0
SEEDS, STEPS, LEARNING_RATE = 5, 300, 0.02


# ---------------------------------------------------------------- data
def add_combined(flags):
    return flags.assign(combined=flags[SIGNALS].sum(axis=1) >= 2)


def daily_table(raw):
    """One row per open market day t-1: features, next open day, today's and tomorrow's regime."""
    df = raw.copy()
    df['QUOTE_DATE'] = pd.to_datetime(df.QUOTE_DATE)
    panel = add_features(filter_panel(df)[0])
    names = [f for f in FEATURES if f != 'RV']
    table = panel.groupby('QUOTE_DATE')[names].mean()   # the regime belongs to the day, not to the option
    signals = daily_signals(raw)
    table['RV'] = signals.rv
    table['TARGET_DATE'] = table.index.to_series().shift(-1)
    table['YM'] = table.index.to_period('M')

    today = add_combined(regimes(signals)).astype(float)
    ratio = signals / thresholds(signals)
    ratio['combined'] = ratio[SIGNALS].median(axis=1, skipna=False)     # above 1 when two of three are
    for k in SIGNALS:
        table[f'signal_{k}'] = signals[k]
    for k in LABELS:
        table[f'today_{k}'] = today[k]
        table[f'distance_{k}'] = ratio[k]
        table[f'y_{k}'] = today[k].reindex(table.TARGET_DATE).to_numpy()
    return table.dropna(subset=['TARGET_DATE'])


def window_labels(train, signals):
    """Regime tomorrow and today for the training days, with the percentile of the window itself."""
    known = signals.loc[train.index[0]:train.TARGET_DATE.max(), SIGNALS]
    flags = add_combined(known > known.quantile(PERCENTILE))
    return flags.loc[train.TARGET_DATE].to_numpy(float), flags.loc[train.index].to_numpy(float)


# ---------------------------------------------------------------- models
def class_weights(Y):
    """Weight of each day so that calm and turbulent days have the same total weight."""
    share = Y.mean(0)
    return np.where(Y == 1, 0.5 / share, 0.5 / (1 - share))


def fit_network(Z, Y, masks, hidden=HIDDEN, penalty=PENALTY):
    """Train one network per label and random start, all together. Returns predict and effects.

    masks [label, feature] is 0 where a feature is hidden from a label."""
    n_labels = Y.shape[1]
    gen = torch.Generator().manual_seed(0)
    mask = torch.tensor(masks, dtype=torch.float64).repeat_interleave(SEEDS, 0)[:, None]
    y = torch.tensor(Y.T).repeat_interleave(SEEDS, 0)
    w = torch.tensor(class_weights(Y).T).repeat_interleave(SEEDS, 0)
    B, k = n_labels * SEEDS, Z.shape[1]

    def init(*shape, scale):
        return (torch.randn(*shape, generator=gen, dtype=torch.float64) * scale).requires_grad_()

    W1, b1 = init(B, k, hidden, scale=k**-.5), init(B, 1, hidden, scale=.5)
    W2, b2 = init(B, hidden, 1, scale=hidden**-.5), init(B, 1, 1, scale=.1)
    params = [W1, b1, W2, b2]

    def logit(X):
        return (torch.tanh((X * mask) @ W1 + b1) @ W2 + b2)[..., 0]

    X = torch.tensor(Z).expand(B, *Z.shape)
    optimiser = torch.optim.Adam(params, lr=LEARNING_RATE)
    for _ in range(STEPS):
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit(X), y, weight=w, reduction='none').mean(1)
        (loss + penalty * ((W1**2).sum((1, 2)) + (W2**2).sum((1, 2)))).sum().backward()
        optimiser.step()

    def predict(Znew):
        """Log-odds [day, label], averaged over the random starts."""
        with torch.no_grad():
            out = logit(torch.tensor(Znew).expand(B, *Znew.shape))
        return out.reshape(n_labels, SEEDS, -1).mean(1).T.numpy()

    def effects(Znew):
        """Average slope of the log-odds with respect to each feature [label, feature]."""
        Xg = torch.tensor(Znew).expand(B, *Znew.shape).clone().requires_grad_()
        slope, = torch.autograd.grad(logit(Xg).sum(), Xg)
        return slope.mean(1).reshape(n_labels, SEEDS, k).mean(1).numpy()

    return predict, effects


def fit_logistic(Z, Y, masks, C=LOGISTIC_C):
    fits = [LogisticRegression(C=C, class_weight='balanced', max_iter=1000).fit(Z * m, y)
            for m, y in zip(masks, Y.T)]
    coef, bias = np.array([f.coef_[0] for f in fits]), np.array([f.intercept_[0] for f in fits])
    return (lambda Znew: Znew @ coef.T + bias), coef, bias


# ---------------------------------------------------------------- rolling window
def run_month(args):
    """Train on one window and predict the next month. Returns (daily predictions, learned weights)."""
    table, month, options = args
    masks = np.array([[f not in options.get('hide', {}).get(k, []) for f in FEATURES] for k in LABELS], float)
    _, train, test = next(s for s in chronological_split(table) if s[0] == month)
    signals = table.filter(like='signal_').rename(columns=lambda c: c.removeprefix('signal_'))
    names = list(FEATURES)
    train = train.dropna(subset=names)                  # 21 warm-up days in January 2010
    assert train.TARGET_DATE.max() < test.index.min()

    Y, Y_today = window_labels(train, signals)
    if options.get('rule_labels'):                      # original rule in training: only from 2016
        Y = train[[f'y_{k}' for k in LABELS]].to_numpy(float)
        assert np.isfinite(Y).all()
    centre, scale = train[names].median(), train[names].std()
    Z, Z_test = (((d[names] - centre) / scale).to_numpy(float) for d in (train, test))

    predict, effects = fit_network(Z, Y, masks, options.get('hidden', HIDDEN), options.get('penalty', PENALTY))
    linear, coef, bias = fit_logistic(Z, Y, masks, options.get('C', LOGISTIC_C))
    shift = np.log((1 - Y.mean(0)) / Y.mean(0))         # log-odds added by the class weights
    out = test[['TARGET_DATE']].copy()
    for j, k in enumerate(LABELS):
        for name, z in (('network', predict(Z_test)[:, j]), ('logistic', linear(Z_test)[:, j])):
            out[f'score_{name}_{k}'], out[f'prob_{name}_{k}'] = expit(z), expit(z - shift[j])
        after = [Y[Y_today[:, j] == s, j].mean() for s in (0, 1)]       # P(turbulent | regime today)
        now = test[f'today_{k}']
        out[f'prob_today_{k}'] = np.where(now == 1, after[1], after[0])
        out[[f'today_{k}', f'distance_{k}', f'y_{k}']] = test[[f'today_{k}', f'distance_{k}', f'y_{k}']]

    slope, rows = effects(Z), []
    for j, k in enumerate(LABELS):
        s = np.linalg.norm(coef[j])
        rows.append({'test_month': str(month), 'label': k, 'n_train': len(Y), 'turbulent_share': Y[:, j].mean(),
                     's': s, 'tau': -bias[j] / s,
                     **{f'logistic_{f}': c for f, c in zip(FEATURES, coef[j])},
                     **{f'network_{f}': c for f, c in zip(FEATURES, slope[j])}})
    return out, rows


def walk_forward(table, pool, first=None, **options):
    months = [m for m in sorted(table.YM.unique())[TRAIN_MONTHS:TRAIN_MONTHS + TEST_MONTHS]
              if first is None or m >= pd.Period(first)]
    results = list(pool.map(run_month, [(table, m, options) for m in months], chunksize=4))
    return pd.concat([d for d, _ in results]), pd.DataFrame([r for _, rows in results for r in rows])


# ---------------------------------------------------------------- evaluation
def auc(y, score):
    return roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan


def predictors(d, k):
    """name -> (score used for the AUC, days called turbulent, probability or None)."""
    now = d[f'today_{k}'] == 1
    out = {name: (d[f'score_{m}_{k}'], d[f'score_{m}_{k}'] > .5, d[f'prob_{m}_{k}']) for m, name in MODELS.items()}
    return out | {'Tomorrow = today': (now.astype(float), now, d[f'prob_today_{k}']),
                  'Distance today': (d[f'distance_{k}'], now, None),
                  'Always calm': (0. * now, now & False, 0. * now)}


def scores(d, k):
    y, now = d[f'y_{k}'] == 1, d[f'today_{k}'] == 1
    rows = []
    for name, (score, call, prob) in predictors(d, k).items():
        hits = (call & y).sum()
        precision, recall = hits / call.sum() if call.any() else np.nan, hits / y.sum()
        rows.append({
            'label': k, 'predictor': name, 'days': len(d), 'turbulent_days': y.mean(),
            'auc': auc(y, score), 'precision': precision, 'recall': recall,
            'f1': 2 * hits / (call.sum() + y.sum()), 'accuracy': (call == y).mean(),
            'brier': np.nan if prob is None else ((prob - y)**2).mean(),
            'mean_prob': np.nan if prob is None else prob.mean(),
            # days on which "tomorrow = today" cannot see the change
            'auc_calm_today': auc(y[~now], score[~now]), 'auc_turbulent_today': auc(y[now], score[now]),
            'starts': int((y & ~now).sum()), 'starts_caught': call[y & ~now].mean(),
            'false_alarms_calm_today': call[~y & ~now].mean(),
            # calm days called turbulent, and starts caught by taking the same number of days closest to the threshold
            'alerts_calm_today': int(call[~now].sum()),
            'starts_caught_by_distance': y[d.loc[~now, f'distance_{k}'].nlargest(int(call[~now].sum())).index].sum()
                                         / (y & ~now).sum(),
            'ends': int((~y & now).sum()), 'ends_caught': (~call)[~y & now].mean()})
    return rows


def score_table(daily):
    return pd.DataFrame([r for k in LABELS for r in scores(daily, k)])


def probability_cut_table(daily):
    """Same models, but a day is called turbulent when the corrected probability is above 50%."""
    rows = []
    for k in LABELS:
        y = daily[f'y_{k}'] == 1
        for m, name in MODELS.items():
            call = daily[f'prob_{m}_{k}'] > .5
            hits = (call & y).sum()
            rows.append({'label': k, 'predictor': name, 'precision': hits / call.sum(), 'recall': hits / y.sum(),
                         'f1': 2 * hits / (call.sum() + y.sum()), 'accuracy': (call == y).mean()})
    return pd.DataFrame(rows)


def bootstrap_table(daily, block=21, reps=1000):
    """90% intervals of the network minus each rival; blocks of days, because regimes persist."""
    rng = np.random.default_rng(0)
    n = len(daily)
    starts = rng.integers(0, n - block + 1, (reps, int(np.ceil(n / block))))
    draws = [(s[:, None] + np.arange(block)).ravel()[:n] for s in starts]
    rows = []
    for k in LABELS:
        y, now = (daily[f'{c}_{k}'].to_numpy() == 1 for c in ('y', 'today'))
        net, logit, dist = (daily[f'{c}_{k}'].to_numpy() for c in ('score_network', 'score_logistic', 'distance'))
        p_net, p_today = daily[f'prob_network_{k}'].to_numpy(), daily[f'prob_today_{k}'].to_numpy()

        def f1(call, y):
            return 2 * (call & y).sum() / (call.sum() + y.sum())

        def differences(i):
            c = i[~now[i]]
            a, ac = auc(y[i], net[i]), auc(y[c], net[c])
            return (a - auc(y[i], now[i]), a - auc(y[i], dist[i]), a - auc(y[i], logit[i]),
                    ac - .5, ac - auc(y[c], dist[c]), f1(net[i] > .5, y[i]) - f1(now[i], y[i]),
                    ((p_net[i] - y[i])**2).mean() - ((p_today[i] - y[i])**2).mean())

        names = ['AUC minus tomorrow = today', 'AUC minus distance today', 'AUC minus logistic',
                 'AUC on calm days minus 0.5', 'AUC on calm days minus distance today',
                 'F1 minus tomorrow = today', 'Brier minus tomorrow = today']
        sample = np.array([differences(i) for i in draws])
        for name, value, low, high in zip(names, differences(np.arange(n)),
                                          *np.nanquantile(sample, [.05, .95], axis=0)):
            rows.append({'label': k, 'difference': name, 'value': value, 'low': low, 'high': high})
    return pd.DataFrame(rows)


def reliability(prob, y, edges=(0, .05, .2, .4, .6, .8, 1)):
    """Mean probability, observed frequency and number of days in each probability bin."""
    bins = pd.cut(prob, edges, include_lowest=True)
    return pd.DataFrame({'prob': prob, 'y': y}).groupby(bins, observed=True).agg(
        prob=('prob', 'mean'), observed=('y', 'mean'), days=('y', 'size'))


def sensitivity_table(table, daily, pool):
    """Other inputs, network settings and training labels. None of these chose the model."""
    hidden = {'all inputs': {},
              'without the signal behind the label': OWN_SIGNAL,
              'without option averages': {k: OPTION_FEATURES for k in LABELS}}
    runs = [(name, {'hide': hide}, None) for name, hide in hidden.items()]
    runs += [('4 hidden units', {'hidden': 4}, None), ('16 hidden units', {'hidden': 16}, None),
             ('penalty x 10, C / 10', {'penalty': PENALTY * 10, 'C': LOGISTIC_C / 10}, None),
             ('penalty / 10, C x 10', {'penalty': PENALTY / 10, 'C': LOGISTIC_C * 10}, None),
             ('2016-2019, window label in training', None, '2016-01'),
             ('2016-2019, original rule in training', {'rule_labels': True}, '2016-01')]
    rows = []
    for name, options, first in runs:
        d = daily.loc[first:] if options is None else walk_forward(table, pool, first, **options)[0]
        for r in score_table(d).to_dict('records'):
            if r['predictor'] in MODELS.values():
                rows.append({'variant': name} | {c: r[c] for c in (
                    'label', 'predictor', 'auc', 'precision', 'recall', 'f1', 'brier', 'auc_calm_today')})
    return pd.DataFrame(rows)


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
    (true, w_true), (scrambled, w_fake) = (run_month((t, month, {})) for t in (table, daily_table(fake)))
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
    fig, axes = plt.subplots(4, 1, figsize=(13, 10.5), sharex=True, sharey=True, layout='constrained')
    header(fig, 'Predicted probability of a turbulent day and what then happened',
           'Network, out of sample. Each value is placed on the day it predicts and was known the evening before.')
    for ax, (k, name) in zip(axes, LABELS.items()):
        d = daily.set_index('TARGET_DATE')
        shade(ax, d[f'y_{k}'] == 1)
        ax.plot(d.index, d[f'prob_network_{k}'], color=BLUE, lw=1)
        ax.set(title=f'Label: {name}', ylabel='Probability', ylim=(-.03, 1.03))
        ax.grid(axis='x', visible=False)
    year_axis(axes[-1], pd.DatetimeIndex(daily.TARGET_DATE))
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, label='Predicted probability'),
                        Patch(color=ORANGE, alpha=.28, lw=0, label='Day was turbulent')],
               loc='upper right', bbox_to_anchor=(0.995, 0.995), ncols=2)
    save(fig, path)


def plot_roc(daily, path):
    fig, axes = plt.subplots(2, 4, figsize=(15, 8.6), sharex=True, sharey=True, layout='constrained')
    header(fig, 'ROC curves', 'Top: all test days. Bottom: only days that are calm today, where '
           '"tomorrow = today" always answers calm. The dotted diagonal is a coin toss.')
    lines = {'Network': (BLUE, '-'), 'Logistic regression': (ORANGE, '-'), 'Distance today': (INK2, (0, (4, 2)))}
    for col, (k, name) in enumerate(LABELS.items()):
        for row, d in enumerate((daily, daily[daily[f'today_{k}'] == 0])):
            ax, y, rules = axes[row, col], d[f'y_{k}'] == 1, predictors(d, k)
            ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=':')
            for label, (color, style) in lines.items():
                fpr, tpr, _ = roc_curve(y, rules[label][0])
                ax.plot(fpr, tpr, color=color, ls=style, lw=1.8, label=label)
            if row == 0:
                call = rules['Tomorrow = today'][1]
                ax.plot(call[~y].mean(), call[y].mean(), 'o', color=AQUA, ms=9, mec='white', label='Tomorrow = today')
            ax.set_title(name if row == 0 else f'{name}, calm today ({y.sum()} starts)', fontsize=11)
            ax.text(.97, .05, '\n'.join(f'{n}  {auc(y, rules[n][0]):.3f}' for n in lines), ha='right', va='bottom',
                    transform=ax.transAxes, fontsize=9.5, color=INK)
            ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    for ax in axes[:, 0]:
        ax.set_ylabel('Turbulent days caught')
    for ax in axes[1]:
        ax.set_xlabel('Calm days called turbulent')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(0.995, 0.995), ncols=4)
    save(fig, path)


def plot_calibration(daily, path):
    fig, axes = plt.subplots(1, 4, figsize=(15, 5), sharex=True, sharey=True, layout='constrained')
    header(fig, 'Calibration: does 60% mean 60%?', 'Days grouped by predicted probability; the small numbers are '
           'the days in each group (network). On the diagonal the probability is right.', top=0.84)
    fig.texts[0].set_y(.94), fig.texts[1].set_y(.885)
    for ax, (k, name) in zip(axes, LABELS.items()):
        ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=':')
        for (m, label), color in zip(MODELS.items(), (BLUE, ORANGE)):
            r = reliability(daily[f'prob_{m}_{k}'], daily[f'y_{k}'])
            ax.plot(r.prob, r.observed, 'o-', color=color, lw=1.8, ms=7, mec='white', label=label)
            if m == 'network':
                for _, b in r.iterrows():
                    ax.annotate(f'{b.days:.0f}', (b.prob, b.observed), xytext=(7, -12), textcoords='offset points',
                                fontsize=9, color=INK2, zorder=5,
                                bbox={'fc': 'white', 'ec': 'none', 'pad': .6, 'alpha': .85})
        ax.set(title=name, xlabel='Predicted probability', xlim=(-.03, 1.08), ylim=(-.05, 1.05))
    axes[0].set_ylabel('Share of days that were turbulent')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(0.995, 0.99), ncols=2)
    save(fig, path)


def plot_weights(weights, path, label='vix'):
    w = weights[weights.label == label]
    x = pd.PeriodIndex(w.test_month, freq='M').to_timestamp()
    fig, axes = plt.subplots(4, 2, figsize=(13, 10.5), sharex=True, sharey=True, layout='constrained')
    header(fig, f'What the models learned, one training per test month (label: {LABELS[label]})',
           'Change in the log-odds of a turbulent tomorrow when the feature rises by one standard deviation. '
           'Zero = ignored.')
    for ax, (f, name) in zip(axes.flat, FEATURES.items()):
        ax.axhline(0, color=INK2, lw=1)
        for (m, legend), color in zip(MODELS.items(), (BLUE, ORANGE)):
            ax.plot(x, w[f'{m}_{f}'], color=color, lw=1.8, label=legend)
        ax.set_title(name)
        ax.grid(axis='x', visible=False)
    axes[3, 1].set_axis_off()
    axes[2, 1].tick_params(labelbottom=True)
    year_axis(axes[3, 0], x)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, ['Network (average slope)', 'Logistic regression'], loc='upper right',
               bbox_to_anchor=(0.995, 0.995), ncols=2)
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
    assert weights.test_month.nunique() == TEST_MONTHS
    assert daily.filter(regex='^(y|today|distance)_').notna().all().all()

    result, cut, intervals = score_table(daily), probability_cut_table(daily), bootstrap_table(daily)
    daily.rename_axis('date').to_csv(args.out / 'daily.csv', float_format='%.5f')
    weights.to_csv(args.out / 'weights.csv', index=False, float_format='%.5f')
    for name, t in (('scores', result), ('scores_probability_cut', cut), ('intervals', intervals),
                    ('sensitivity', sensitivity)):
        t.to_csv(args.out / f'{name}.csv', index=False, float_format='%.4f')
    plot_probability(daily, args.out / '1_probability.png')
    plot_roc(daily, args.out / '2_roc.png')
    plot_calibration(daily, args.out / '3_calibration.png')
    plot_weights(weights, args.out / '4_weights.png')

    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 200)
    print(f'{len(daily):,} test days, {daily.index[0]:%Y-%m-%d} to {daily.index[-1]:%Y-%m-%d}')
    for t in (result, cut, intervals, sensitivity):
        print(t.round(3).to_string(index=False), '\n')
    print(f'Look-ahead check passed. Tables and charts saved in {args.out}')


if __name__ == '__main__':
    main()
