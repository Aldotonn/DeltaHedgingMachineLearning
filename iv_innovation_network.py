"""
Task 3: predict the change in implied volatility with a gated neural network.

    dIV       = IV(t) - IV(t-1)                                              target, in vol points
    struct    = (dS/S) / sqrt(T) * (a + b*d + c*d^2)                         Hull-White, OLS on the training window
    zeta      = dIV - struct                                                 what Hull-White leaves unexplained
    forecast  = struct + G * (ml - struct),   0 <= G <= 1                    so it always lies between struct and ml

NETWORK (layout of the assignment): two ELU layers of 32 units, one ML head and one sigmoid gate head.
  inputs      : the six Task 1 features, all known at the close of t-1
  extra input : p, the turbulent-regime signal of day t-1, enters the gate head directly. See REGIMES
                below: another regime model only needs one more function there.

TWO VERSIONS OF THE ML HEAD. Hull-White is told the SPY move dS of day t; the features stop at t-1.
  direct   : ml = f(X)                     as in the assignment snippet; ml does not know dS
  response : ml = f(X) * (dS/S) / sqrt(T)  ml learns the reaction to dS, so it has the same information
                                           as Hull-White; this is also the quantity a hedge needs
Each version is trained with the gate and without it (G = 1).

LOSS: Huber, weighted by vega (an IV error costs money in proportion to vega, and the options with
little vega have the noisiest IV). The Huber threshold is 1.345 robust standard deviations of zeta.
`hw_huber` is Hull-White refitted with this same loss: it separates the effect of the loss from the
effect of the network.

PROTOCOL (Task 1): train on 36 months, test on the next one, 84 times, calls and puts separate.
Training rows whose outcome falls in the test month are dropped; medians, standard deviations, the
regime threshold and Hull-White come from the training window only. The number of epochs is chosen on
the last 6 months of the training window, then the network is refitted on all 36 months.
Forecasts are averages of 3 random starts. Settings were fixed before looking at the test months.

Usage: python iv_innovation_network.py [path_to_parquet] [--out DIR] [--jobs N] [--tables-only] [--no-sensitivity]
Writes tables and charts to iv_network_output/. --tables-only reuses the saved predictions.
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
from scipy.stats import norm
from sklearn.linear_model import Lasso, LogisticRegression, Ridge

from hw_forecast import AQUA, BLUE, GREY, INK2, ORANGE, SIDES, save
from regime_detection import PERCENTILE
from regime_router import t_stat, year_axis
from task1_preprocessing import DATA, FEATURES, build_panel, chronological_split

HERE = Path(__file__).resolve().parent
VALIDATION_MONTHS = 6
HIDDEN, SEEDS, MAX_EPOCHS, BATCH, LEARNING_RATE, WEIGHT_DECAY = 32, 3, 8, 1024, 1e-3, 1e-2
HUBER = 1.345
INFLUENTIAL_DAYS = 10                           # left out in the robustness check
# kind -> (ml head multiplied by dS/sqrt(T)?, gate?)
KINDS = {'direct': (False, False), 'direct_gated': (False, True),
         'response': (True, False), 'response_gated': (True, True)}
NAMES = {'hw': 'Hull-White', 'hw_huber': 'Hull-White, Huber loss',
         'direct': 'ML direct, no gate', 'direct_gated': 'ML direct, gated',
         'response': 'ML response, no gate', 'response_gated': 'ML response, gated',
         'switch': 'Switch: ML response if turbulent'}
# quote noise: known at t-1, but they describe errors in the quoted IV rather than the market
QUOTE_FEATURES = ['LAST_IV_CHANGE', 'SMILE_GAP']


# ---------------------------------------------------------------- data
def smile_gap(p):
    """IV of each option minus a smooth surface fitted to the same day and side, in vol points."""
    gap = np.zeros(len(p))
    d, m = p.DELTA.to_numpy(), np.sqrt(p['T'].to_numpy())
    X = np.column_stack([np.ones(len(p)), d, d**2, m, m * d, m * d**2])
    iv = p.IV.to_numpy() * 100
    for i in p.groupby(['QUOTE_DATE', 'cp']).indices.values():
        if len(i) >= 20:
            gap[i] = iv[i] - X[i] @ np.linalg.lstsq(X[i], iv[i], rcond=None)[0]
    return gap


def make_panel(raw):
    """Task 1 panel plus the target in vol points, the Hull-White regressor and the loss weights.

    A row quoted at the close of t-1 is dated t-1; IV_DELTA and dS are the changes from t-1 to t."""
    p, _ = build_panel(raw)
    spot = raw.groupby(pd.to_datetime(raw.QUOTE_DATE)).UNDERLYING_LAST.first().sort_index()
    p['dS'] = p.QUOTE_DATE.map(spot.shift(-1) / spot - 1)
    p = p.dropna(subset=['dS']).reset_index(drop=True)
    p['T'] = p.DTE / 365
    p['y'] = p.IV_DELTA * 100
    p['base'] = p.dS / np.sqrt(p['T'])
    p['vega'] = norm.pdf(norm.ppf(p.ABS_DELTA)) * np.sqrt(p['T'])      # Black-Scholes vega / S
    p['SMILE_GAP'] = smile_gap(p)
    # change over the previous day, when the same contract was also quoted then; otherwise 0
    p = p.sort_values(['option_id', 'QUOTE_DATE'])
    before = p.groupby('option_id', observed=True)[['y', 'TARGET_DATE']].shift(1)
    p['LAST_IV_CHANGE'] = before.y.where(before.TARGET_DATE == p.QUOTE_DATE, 0.)
    columns = ['QUOTE_DATE', 'TARGET_DATE', 'YM', 'cp', 'IV', 'DELTA', 'dS', 'y', 'base', 'vega'] + FEATURES + QUOTE_FEATURES
    return p.sort_values(['QUOTE_DATE', 'option_id'])[columns].reset_index(drop=True)


# ---------------------------------------------------------------- regime input of the gate
def daily_vix(train, test):
    return train.groupby('QUOTE_DATE').VIX.first(), test.groupby('QUOTE_DATE').VIX.first()


def regime_rule(train, test):
    """Percentile rule of regime_detection.py on the VIX: 1 = turbulent at the close of t-1.

    The threshold is the percentile of the training window (about 756 days), because the original
    rolling threshold does not exist before December 2012."""
    a, b = daily_vix(train, test)
    limit = a.quantile(PERCENTILE)
    return (a > limit).astype(float), (b > limit).astype(float)


def regime_logistic(train, test):
    """Probability that day t is turbulent, from the VIX of t-1 (logistic regression on the window)."""
    a, b = daily_vix(train, test)
    tomorrow = (a > a.quantile(PERCENTILE)).astype(int).shift(-1).dropna()
    centre, scale = a.median(), a.std()
    fit = LogisticRegression().fit((a.loc[tomorrow.index].to_frame() - centre) / scale, tomorrow.astype(int))
    return tuple(pd.Series(fit.predict_proba((s.to_frame() - centre) / scale)[:, 1], s.index) for s in (a, b))


def regime_none(train, test):
    return tuple(s * 0. for s in daily_vix(train, test))


# To use another regime model, add a function with the same arguments: it returns two daily series of
# numbers in [0, 1], for the days of `train` and of `test`, and may only learn from `train`.
REGIMES = {'rule': regime_rule, 'logistic': regime_logistic, 'none': regime_none}


# ---------------------------------------------------------------- Hull-White
def hw_matrix(d):
    base, delta = d.base.to_numpy(), d.DELTA.to_numpy()
    return np.column_stack([base, base * delta, base * delta**2])


def fit_hw(d):
    X = hw_matrix(d)
    return np.linalg.solve(X.T @ X, X.T @ d.y.to_numpy())


def robust_limit(residual):
    return HUBER * 1.4826 * np.median(np.abs(residual - np.median(residual)))


def fit_hw_huber(d, limit, steps=30):
    """Hull-White with the weighted Huber loss, by iteratively reweighted least squares."""
    X, y, vega = hw_matrix(d), d.y.to_numpy(), d.vega.to_numpy()
    beta = fit_hw(d)
    for _ in range(steps):
        w = vega * np.minimum(1, limit / np.maximum(np.abs(y - X @ beta), 1e-12))
        beta = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
    return beta


# ---------------------------------------------------------------- network
class GatedNetworks:
    """len(kinds) x SEEDS copies of the assignment's network, trained side by side.

    Every copy has its own parameters; all kinds share the starting values of each seed."""

    def __init__(self, n_features, seed, kinds=tuple(KINDS)):
        gen = torch.Generator().manual_seed(seed)
        sizes = [(n_features, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, 1), (HIDDEN + 1, 1)]   # last: gate, with p
        self.params = []
        for n_in, n_out in sizes:
            for shape in ((SEEDS, n_in, n_out), (SEEDS, 1, n_out)):         # weights, bias
                start = (torch.rand(shape, generator=gen) * 2 - 1) / n_in**.5
                self.params.append(start.repeat(len(kinds), 1, 1).requires_grad_())
        flags = torch.tensor([KINDS[k] for k in kinds], dtype=torch.float32).repeat_interleave(SEEDS, 0)
        self.is_response, self.is_gated = flags[:, :1], flags[:, 1:]

    def forward(self, x, p, base, struct, params=None):
        """Returns (forecast, ml, gate), each [copy, option]."""
        W1, b1, W2, b2, W3, b3, W4, b4 = params or self.params
        h = torch.nn.functional.elu(x @ W1 + b1)
        h = torch.nn.functional.elu(h @ W2 + b2)
        ml = (h @ W3 + b3)[..., 0]
        ml = ml * (self.is_response * base + 1 - self.is_response)
        gate = torch.sigmoid(torch.cat([h, p.expand(len(h), -1, 1)], -1) @ W4 + b4)[..., 0]
        gate = gate * self.is_gated + 1 - self.is_gated
        return struct + gate * (ml - struct), ml, gate

    def fit(self, data, epochs, seed, after_epoch):
        """data = (x, p, base, struct, y, w, limit). Calls after_epoch(number) at the end of each epoch."""
        x, p, base, struct, y, w, limit = data
        gen = torch.Generator().manual_seed(seed)
        optimiser = torch.optim.AdamW([{'params': self.params[::2], 'weight_decay': WEIGHT_DECAY},
                                       {'params': self.params[1::2], 'weight_decay': 0.}], lr=LEARNING_RATE)
        for epoch in range(1, epochs + 1):
            for i in torch.randperm(len(y), generator=gen).split(BATCH):
                optimiser.zero_grad()
                error = self.forward(x[i], p[i], base[i], struct[i])[0] - y[i]
                (huber(error, limit) * w[i]).mean(1).sum().backward()
                optimiser.step()
            after_epoch(epoch)


def huber(error, limit):
    size = error.abs()
    return torch.where(size <= limit, error**2 / 2, limit * (size - limit / 2))


def prepare(train, test, features, regime, weighted):
    """Tensors for both samples; everything estimated here uses `train` only."""
    centre, scale = train[features].median(), train[features].std()
    beta, unit, base_unit = fit_hw(train), train.y.std(), train.base.std()
    limit = robust_limit(train.y - hw_matrix(train) @ beta)
    out = []
    for d, p in zip((train, test), REGIMES[regime](train, test)):
        w = d.vega / train.vega.mean() if weighted else d.vega * 0 + 1
        columns = (d.QUOTE_DATE.map(p), d.base / base_unit, hw_matrix(d) @ beta / unit, d.y / unit, w)
        x, *rest = (torch.tensor(np.asarray(v), dtype=torch.float32) for v in ((d[features] - centre) / scale, *columns))
        out.append((x, rest[0][:, None], *rest[1:], limit / unit))
    return *out, beta, limit, unit


def train_networks(train, test, features, regime, weighted, seed, kinds):
    """Choose the epochs on the last months of the window, refit on all of it, forecast `test`."""
    split = train.YM.max() - VALIDATION_MONTHS + 1
    valid = train[train.YM >= split]
    inner = train[(train.YM < split) & (train.TARGET_DATE < split.start_time)]
    assert inner.TARGET_DATE.max() < valid.QUOTE_DATE.min()

    fit_data, valid_data, *_ = prepare(inner, valid, features, regime, weighted)
    net, scores = GatedNetworks(len(features), seed, kinds), []

    def score(_):
        with torch.no_grad():
            error = net.forward(*valid_data[:4])[0] - valid_data[4]
            loss = (huber(error, valid_data[6]) * valid_data[5]).mean(1)
        scores.append(loss.reshape(len(kinds), SEEDS).mean(1).numpy())

    net.fit(fit_data, MAX_EPOCHS, seed, score)
    epochs = np.argmin(scores, axis=0) + 1                              # one choice per kind

    fit_data, test_data, beta, limit, unit = prepare(train, test, features, regime, weighted)
    net = GatedNetworks(len(features), seed, kinds)
    final = [v.detach().clone() for v in net.params]

    def keep(epoch):
        for j in np.flatnonzero(epochs == epoch):
            for kept, now in zip(final, net.params):
                kept[j * SEEDS:(j + 1) * SEEDS] = now.detach()[j * SEEDS:(j + 1) * SEEDS]

    net.fit(fit_data, epochs.max(), seed, keep)
    with torch.no_grad():
        forecast, ml, gate = (v.reshape(len(kinds), SEEDS, -1).mean(1).numpy()
                              for v in net.forward(*test_data[:4], params=final))
    return forecast * unit, ml * unit, gate, dict(zip(kinds, epochs)), beta, limit


# ---------------------------------------------------------------- ridge and lasso on zeta
def linear_inputs(d, names, centre, scale):
    Z = ((d[names] - centre) / scale).to_numpy()
    Z = np.column_stack([np.ones(len(d)), Z])
    return Z, Z * d.base.to_numpy()[:, None]


LINEAR_SETS = {'direct': (FEATURES, False), 'response': (FEATURES, True),
               'direct + quote noise': (FEATURES + QUOTE_FEATURES, False)}
PENALTIES = 10.0**np.arange(-5, 1)              # relative to the variance of the inputs


def linear_forecasts(train, test):
    """Out-of-sample forecasts of zeta with ridge and lasso; penalty chosen on the last 6 months."""
    split = train.YM.max() - VALIDATION_MONTHS + 1
    inner, valid = train[(train.YM < split) & (train.TARGET_DATE < split.start_time)], train[train.YM >= split]
    out, chosen = {}, {}
    for set_name, (names, response) in LINEAR_SETS.items():
        def design(fit_on, *samples):
            """Inputs with unit variance and the residual of a Hull-White fitted on fit_on."""
            centre, scale, beta = fit_on[names].median(), fit_on[names].std(), fit_hw(fit_on)
            pairs = [(linear_inputs(d, names, centre, scale)[response], d.y.to_numpy() - hw_matrix(d) @ beta)
                     for d in samples]
            size = np.sqrt((pairs[0][0]**2).mean(0))
            return [(X / size, z) for X, z in pairs]

        (Xi, zi), (Xv, zv) = design(inner, inner, valid)
        (Xt, zt), (Xs, _) = design(train, train, test)
        for name, model in {'ridge': lambda a, n: Ridge(alpha=a * n, fit_intercept=False),
                            'lasso': lambda a, n: Lasso(alpha=a * zi.std(), fit_intercept=False)}.items():
            loss = [((zv - model(a, len(zi)).fit(Xi, zi).predict(Xv))**2).sum() for a in PENALTIES]
            best = PENALTIES[int(np.argmin(loss))]
            fit = model(best, len(zt)).fit(Xt, zt)
            out[f'{name}, {set_name}'] = fit.predict(Xs)
            chosen[f'{name}, {set_name}'] = best
    return out, chosen


# ---------------------------------------------------------------- rolling window
_PANEL = None


def set_panel(panel):
    global _PANEL
    _PANEL = panel
    torch.set_num_threads(1)


def run_window(args):
    """One side and one test month. Returns (one row per option of the test month, fit details)."""
    cp, month, options = args
    panel = _PANEL[(_PANEL.cp == cp) & (_PANEL.YM >= month - 36) & (_PANEL.YM <= month)]
    (_, train, test), = [s for s in chronological_split(panel, test_months=1) if s[0] == month]
    assert train.TARGET_DATE.max() < test.QUOTE_DATE.min()
    regime = options.get('regime', 'rule')
    features = FEATURES + (QUOTE_FEATURES if options.get('quote_noise') else [])
    kinds, seed = options.get('kinds', tuple(KINDS)), month.ordinal * 2 + (cp == 'P')
    forecast, ml, gate, epochs, beta, limit = train_networks(
        train, test, features, regime, options.get('weighted', True), seed, kinds)

    out = test[['QUOTE_DATE', 'YM', 'cp', 'DELTA', 'DTE', 'VIX', 'VOL_OF_VOL', 'dS', 'vega', 'y']].copy()
    out['turbulent'] = out.QUOTE_DATE.map(regime_rule(train, test)[1])
    out['limit'] = limit
    out['hw'] = hw_matrix(test) @ beta
    out['hw_huber'] = hw_matrix(test) @ fit_hw_huber(train, limit)
    for j, kind in enumerate(kinds):
        out[kind] = forecast[j]
        if KINDS[kind][1]:
            out[f'gate_{kind}'], out[f'ml_{kind}'] = gate[j], ml[j]
    if 'response' in out:
        out['switch'] = np.where(out.turbulent == 1, out.response, out.hw)
    info = {'side': SIDES[cp], 'test_month': str(month), 'n_train': len(train), 'n_test': len(test),
            **dict(zip('abc', beta)), 'huber_limit': limit, **{f'epochs_{k}': v for k, v in epochs.items()}}
    if options.get('linear', True):
        linear, chosen = linear_forecasts(train, test)
        for name, v in linear.items():
            out[name] = v
        info |= {f'penalty {k}': v for k, v in chosen.items()}
    return out, info


def walk_forward(pool, months, **options):
    results = list(pool.map(run_window, [(cp, m, options) for m in months for cp in SIDES]))
    return pd.concat([d for d, _ in results], ignore_index=True), pd.DataFrame([i for _, i in results])


# ---------------------------------------------------------------- evaluation
def without_influential(diff, k=INFLUENTIAL_DAYS):
    """Days left after removing the k days that move the comparison most, in either direction."""
    return diff.index.difference(diff.abs().nlargest(k).index)


def huber_np(error, limit):
    size = np.abs(error)
    return np.where(size <= limit, error**2 / 2, limit * (size - limit / 2))


def compare(d, forecasts, reference='hw'):
    """Accuracy of each forecast of dIV and its test against the reference, one row per forecast.

    All tests use one number per day (Diebold-Mariano, Newey-West errors): options quoted on the same
    day move together and are not separate pieces of evidence. t > 0 = better than the reference."""
    rows = []
    e_ref = d.y - d[reference]
    for name in forecasts:
        e = d.y - d[name]
        diff = (e_ref**2 - e**2).groupby(d.QUOTE_DATE).sum()
        robust = pd.Series(huber_np(e_ref, d.limit) - huber_np(e, d.limit)).groupby(d.QUOTE_DATE.to_numpy()).sum()
        monthly = 1 - (e**2).groupby(d.YM).sum() / (e_ref**2).groupby(d.YM).sum()
        kept = without_influential(diff)
        base = (e_ref**2).groupby(d.QUOTE_DATE).sum()
        same = not diff.any()                   # the reference itself, or the switch in calm days
        rows.append({'model': name, 'n_options': len(d), 'n_days': len(diff),
                     'rmse': np.sqrt((e**2).mean()), 'mae': e.abs().mean(),
                     'rmse_vega_weighted': np.sqrt((e**2 * d.vega).sum() / d.vega.sum()),
                     'r2': 1 - (e**2).sum() / (d.y**2).sum(),
                     # share of the squared residual zeta explained = squared error saved against Hull-White
                     'r2_zeta': 1 - (e**2).sum() / (e_ref**2).sum(),
                     'r2_zeta_mean_of_months': monthly.mean(),
                     'months_better': np.nan if same else (monthly > 0).mean(),
                     'dm_t': np.nan if same else t_stat(diff),
                     'r2_zeta_without_10_days': diff[kept].sum() / base[kept].sum(),
                     'dm_t_without_10_days': np.nan if same else t_stat(diff[kept]),
                     'dm_t_huber_loss': np.nan if same else t_stat(robust),
                     'days_better': np.nan if same else (diff > 0).mean()})
    return pd.DataFrame(rows)


def split_sides(f):
    return {'Call': f[f.cp == 'C'], 'Put': f[f.cp == 'P'], 'Both': f}


def comparison_table(f, forecasts):
    """All days, calm and turbulent days (regime known at t-1), and each year."""
    tables = []
    for side, d in split_sides(f).items():
        samples = {'all': d, 'calm': d[d.turbulent == 0], 'turbulent': d[d.turbulent == 1],
                   **{str(y): g for y, g in d.groupby(d.QUOTE_DATE.dt.year)}}
        for sample, g in samples.items():
            tables.append(compare(g, forecasts).assign(sample=sample, side=side))
    table = pd.concat(tables, ignore_index=True)
    return table[['sample', 'side'] + [c for c in table if c not in ('sample', 'side')]]


def gate_vs_ungated(f):
    """The gate against the same network without it: does the gate itself help?"""
    rows = []
    for side, d in split_sides(f).items():
        for kind in ('direct', 'response'):
            row = compare(d, [f'{kind}_gated'], reference=kind)
            rows.append(row.assign(side=side, reference=kind))
    table = pd.concat(rows, ignore_index=True).rename(columns=lambda c: c.replace('r2_zeta', 'error_saved'))
    return table[['side', 'reference', 'model', 'error_saved', 'dm_t', 'error_saved_without_10_days',
                  'dm_t_without_10_days', 'dm_t_huber_loss']]


def zeta_table(f, linear):
    """Predictable share of zeta out of sample, with ridge and lasso."""
    g = f.copy()
    for name in linear:
        g[name] = g.hw + g[name]                # forecast of zeta -> forecast of dIV
    return pd.concat([compare(d, linear).assign(side=side) for side, d in split_sides(g).items()],
                     ignore_index=True)[['side', 'model', 'r2_zeta', 'dm_t', 'r2_zeta_without_10_days',
                                         'dm_t_without_10_days', 'r2_zeta_mean_of_months', 'months_better']]


def decomposition_table(f):
    """Where does the gated direct network's result come from?

    shrink_only sets ml to zero and keeps the gate: Hull-White turned down by 1 - G. ml_only keeps
    Hull-White whole and adds G * ml. hw_slope is the size of the reaction that was really seen, as a
    multiple of the Hull-White forecast (1 = right on average, below 1 = Hull-White overreacts)."""
    g = f[['QUOTE_DATE', 'YM', 'cp', 'DELTA', 'vega', 'limit', 'turbulent', 'y', 'hw', 'direct_gated']].copy()
    g['shrink_only'] = (1 - f.gate_direct_gated) * f.hw
    g['ml_only'] = f.hw + f.gate_direct_gated * f.ml_direct_gated
    rows = []
    for regime, d in {'all': g, 'calm': g[g.turbulent == 0], 'turbulent': g[g.turbulent == 1]}.items():
        for side, q in split_sides(d).items():
            table = compare(q, ['direct_gated', 'shrink_only', 'ml_only'])
            rows.append(table.assign(regime=regime, side=side, hw_slope=(q.y * q.hw).sum() / (q.hw**2).sum()))
    return pd.concat(rows)[['regime', 'side', 'model', 'r2_zeta', 'dm_t', 'r2_zeta_without_10_days',
                            'dm_t_without_10_days', 'dm_t_huber_loss', 'hw_slope']]


def gate_table(f):
    """Average gate in groups of days and of options."""
    groups = {
        'regime': f.turbulent.map({0: 'calm', 1: 'turbulent'}),
        'VIX': pd.cut(f.VIX, [0, 12, 15, 20, 25, 100]).astype(str),
        'vol-of-vol, fifths': pd.qcut(f.VOL_OF_VOL, 5, labels=['1 lowest', '2', '3', '4', '5 highest']).astype(str),
        '|delta|': pd.cut(f.DELTA.abs(), [0, .3, .5, .7, 1]).astype(str),
        'DTE': pd.cut(f.DTE, [14, 30, 60, 120, 2000]).astype(str),
    }
    rows = []
    for group, key in groups.items():
        for (side, value), d in f.groupby([f.cp.map(SIDES), key]):
            rows.append({'group': group, 'value': value, 'side': side, 'n_options': len(d),
                         **{k: d[f'gate_{k}'].mean() for k in ('direct_gated', 'response_gated')}})
    return pd.DataFrame(rows)


def sensitivity_table(f, pool, months):
    """Same walk-forward with one choice changed at a time. None of these chose the model."""
    variants = {'main settings': None, 'regime probability (logistic) in the gate': {'regime': 'logistic'},
                'no regime input in the gate': {'regime': 'none'}, 'Huber loss without vega weights': {'weighted': False},
                'with the two quote-noise features': {'quote_noise': True}}
    tables, gated = [], tuple(k for k in KINDS if KINDS[k][1])
    for name, options in variants.items():
        g = f if options is None else walk_forward(pool, months, linear=False, kinds=gated, **options)[0]
        for side, d in split_sides(g).items():
            tables.append(compare(d, gated).assign(variant=name, side=side))
        print(f'  {name}: done', flush=True)
    return pd.concat(tables)[['variant', 'side', 'model', 'rmse', 'r2_zeta', 'dm_t', 'r2_zeta_without_10_days',
                              'dm_t_without_10_days']]


# ---------------------------------------------------------------- checks
def check_forecast_between():
    """Convex hull: every gated forecast (one start) lies between Hull-White and ml.

    An average over starts is an average of such forecasts, so the test is on the single network."""
    net = GatedNetworks(6, 0)
    gen = torch.Generator().manual_seed(1)
    x, base, struct = torch.randn(500, 6, generator=gen) * 3, torch.randn(500, generator=gen), torch.randn(500, generator=gen)
    out, ml, gate = net.forward(x, torch.rand(500, 1, generator=gen), base, struct)
    low, high = torch.minimum(ml, struct), torch.maximum(ml, struct)
    assert ((out >= low - 1e-5) & (out <= high + 1e-5)).all() and ((gate >= 0) & (gate <= 1)).all()


def check_no_look_ahead(raw, month=pd.Period('2018-02')):
    """Scramble everything unknown at the close of the first test day. Hull-White, the chosen epochs and
    penalties, and the gate and ML output of that day must not change."""
    rng = np.random.default_rng(0)
    dates = pd.to_datetime(raw.QUOTE_DATE)
    first = dates[dates >= month.start_time].min()
    later, unknown = (dates > first).to_numpy(), (dates >= first).to_numpy()
    fake = raw.copy()
    for col in ('VIX', 'SPY_LOG_RET', 'IV', 'DELTA'):
        fake.loc[later, col] = rng.permutation(fake.loc[later, col].to_numpy())
    fake.loc[later, 'UNDERLYING_LAST'] *= 1.1                       # changes dS of the first test day
    fake.loc[unknown, 'IV_DELTA'] = rng.normal(size=unknown.sum()) / 100
    results = []
    for data in (raw, fake):
        set_panel(make_panel(data))
        out, info = run_window(('C', month, {'quote_noise': True}))
        results.append((out[out.QUOTE_DATE == first].reset_index(drop=True), info))
    (a, info_a), (b, info_b) = results
    info_a.pop('n_test'), info_b.pop('n_test')
    assert info_a == info_b
    names = ['gate_direct_gated', 'gate_response_gated', 'ml_direct_gated', 'direct', 'turbulent']
    pd.testing.assert_frame_equal(a[names], b[names], rtol=1e-4, atol=1e-5)     # 32-bit rounding
    assert not np.allclose(a.y, b.y) and not np.allclose(a.hw, b.hw)    # the scramble did something


# ---------------------------------------------------------------- charts
STYLE = {'hw': GREY, 'direct': '#f9b795', 'direct_gated': ORANGE, 'response': '#92bef0', 'response_gated': BLUE}


def header(fig, title, subtitle, top=0.90):
    fig.get_layout_engine().set(rect=(0, 0, 1, top), h_pad=0.08, w_pad=0.08)
    fig.text(0.012, 0.965, title, fontsize=14, fontweight='bold')
    fig.text(0.012, 0.925, subtitle, fontsize=10, color=INK2)


def signed(v):
    return f'{v:+.1f}%'.replace('-', '−')


def plot_predictability(zeta, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True, layout='constrained')
    header(fig, 'How much of the Hull-White residual ζ can a linear model predict?',
           'Out of sample, 84 months. Share of ζ² explained; below zero the forecast is worse than ζ = 0. '
           'Hollow: without the 10 most influential days.')
    models = list(zeta.model.unique())
    for ax, side in zip(axes, ('Call', 'Put')):
        t = zeta[zeta.side == side].set_index('model').loc[models]
        y = np.arange(len(t))[::-1]
        ax.axvline(0, color=INK2, lw=1)
        ax.plot(t.r2_zeta * 100, y, 'o', color=BLUE, ms=9, label='All days')
        ax.plot(t.r2_zeta_without_10_days * 100, y, 'o', mfc='white', mec=BLUE, mew=1.8, ms=9, label='Without 10 days')
        ax.set(title=f'{side}s', yticks=y, yticklabels=[m.capitalize() for m in models],
               xlabel='Out-of-sample R² of ζ (%)', ylim=(-.6, len(t) - .4))
    axes[0].legend(loc='best')
    save(fig, path)


def plot_comparison(table, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True, layout='constrained')
    header(fig, 'Squared error saved against Hull-White',
           'Out of sample, 84 months. Right of zero: better than Hull-White. t = Diebold-Mariano on daily losses '
           '(beyond ±2 is significant).')
    models = [m for m in NAMES if m != 'hw']
    for ax, side in zip(axes, ('Call', 'Put')):
        t = table[(table['sample'] == 'all') & (table.side == side)].set_index('model').loc[models]
        y = np.arange(len(t))[::-1]
        ax.axvline(0, color=INK2, lw=1)
        ax.plot(t.r2_zeta * 100, y, 'o', color=BLUE, ms=9, label='All days')
        ax.plot(t.r2_zeta_without_10_days * 100, y, 'o', mfc='white', mec=BLUE, mew=1.8, ms=9,
                label=f'Without the {INFLUENTIAL_DAYS} most influential days')
        for yi, (_, r) in zip(y, t.iterrows()):
            ax.annotate(f'{signed(r.r2_zeta * 100)}   t = {r.dm_t:.1f}'.replace('-', '−'), (r.r2_zeta * 100, yi),
                        xytext=(0, 9), textcoords='offset points', ha='center', fontsize=9, color=INK2)
        ax.set(title=f'{side}s', yticks=y, yticklabels=[NAMES[m] for m in models],
               xlabel='Squared error saved (%)', ylim=(-.6, len(t) - .2))
        ax.margins(x=.18)
    axes[0].legend(loc='lower left')
    save(fig, path)


def plot_cumulative(f, path):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, layout='constrained')
    header(fig, 'When does the network win or lose?',
           'Squared error saved against Hull-White, cumulated, in % of the total Hull-White error. '
           'Rising line: the model is doing better.')
    for ax, (cp, side) in zip(axes, SIDES.items()):
        d = f[f.cp == cp]
        ref = (d.y - d.hw)**2
        ax.axhline(0, color=INK2, lw=1)
        for kind in KINDS:
            saved = (ref - (d.y - d[kind])**2).groupby(d.QUOTE_DATE).sum().cumsum() / ref.sum() * 100
            ax.plot(saved.index, saved, color=STYLE[kind], lw=1.8, label=NAMES[kind])
        ax.set(title=f'{side}s', ylabel='Cumulated saving (%)')
        ax.grid(axis='x', visible=False)
    axes[0].legend(loc='best', ncols=2)
    year_axis(axes[1], saved.index)
    save(fig, path)


def plot_gate(f, path):
    fig, axes = plt.subplots(3, 1, figsize=(13, 9.5), sharex=True, layout='constrained')
    header(fig, 'When does the gate open?',
           'Average gate of the day (0 = pure Hull-White, 1 = pure ML). '
           'Shaded: turbulent regime, VIX of t-1 above its 80th percentile.')
    day = f.groupby('QUOTE_DATE')
    turbulent, vix = day.turbulent.first(), day.VIX.first()
    for ax, kind, title in zip(axes, ('direct_gated', 'response_gated'),
                               ('Gate of the direct version (ML does not know dS)',
                                'Gate of the response version (ML and Hull-White both know dS)')):
        for cp, color in zip(SIDES, (BLUE, ORANGE)):
            g = f[f.cp == cp].groupby('QUOTE_DATE')[f'gate_{kind}'].mean()
            ax.plot(g.index, g, color=color, lw=1, label=f'{SIDES[cp]}s')
        ax.set(title=title, ylabel='Gate', ylim=(0, 1))
    axes[0].legend(loc='upper left', ncols=2)
    axes[2].plot(vix.index, vix, color=GREY, lw=1.2)
    axes[2].set(title='VIX at t-1', ylabel='Index points')
    axes[2].set_ylim(bottom=0)
    for ax in axes:
        ax.fill_between(turbulent.index, 0, 1, where=turbulent == 1, transform=ax.get_xaxis_transform(),
                        color=ORANGE, alpha=.18, lw=0, step='post')
        ax.grid(axis='x', visible=False)
    year_axis(axes[2], vix.index)
    save(fig, path)


def plot_regimes(table, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, layout='constrained')
    header(fig, 'Does the network help more in turbulent days?',
           'Squared error saved against Hull-White, by regime known at t-1.')
    for ax, side in zip(axes, ('Call', 'Put')):
        ax.axhline(0, color=INK2, lw=1)
        for i, kind in enumerate(KINDS):
            t = table[(table.side == side) & (table.model == kind)].set_index('sample').r2_zeta * 100
            x = np.arange(2) + (i - 1.5) * .2
            ax.bar(x, t[['calm', 'turbulent']], width=.18, color=STYLE[kind], label=NAMES[kind], lw=0)
        ax.set(title=f'{side}s', xticks=range(2), xticklabels=['Calm days', 'Turbulent days'])
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Squared error saved (%)')
    axes[0].legend(loc='best')
    save(fig, path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Gated network for the changes in implied volatility')
    ap.add_argument('data', nargs='?', default=DATA)
    ap.add_argument('--out', type=Path, default=HERE / 'iv_network_output')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--tables-only', action='store_true', help='reuse predictions.parquet from the last run')
    ap.add_argument('--no-sensitivity', action='store_true', help='skip the runs with other settings')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    saved = args.out / 'predictions.parquet'

    check_forecast_between()
    if args.tables_only:
        f = pd.read_parquet(saved)
        f['YM'] = f.QUOTE_DATE.dt.to_period('M')
    else:
        raw = pd.read_parquet(args.data)
        panel = make_panel(raw)
        months = sorted(panel.YM.unique())[36:36 + 84]
        with ProcessPoolExecutor(args.jobs, initializer=set_panel, initargs=(panel,)) as pool:
            f, info = walk_forward(pool, months)
            f.drop(columns='YM').to_parquet(saved)
            info.to_csv(args.out / 'parameters.csv', index=False)
            print('Walk-forward done', flush=True)
            if not args.no_sensitivity:
                sensitivity_table(f, pool, months).to_csv(args.out / 'sensitivity.csv', index=False)
        check_no_look_ahead(raw)
        print('Look-ahead checks passed', flush=True)

    linear = [c for c in f if c.startswith(('ridge', 'lasso'))]
    zeta, table = zeta_table(f, linear), comparison_table(f, list(NAMES))
    zeta.to_csv(args.out / 'zeta_predictability.csv', index=False)
    table.to_csv(args.out / 'comparison.csv', index=False)
    gate_vs_ungated(f).to_csv(args.out / 'gate_vs_no_gate.csv', index=False)
    decomposition_table(f).to_csv(args.out / 'decomposition.csv', index=False)
    gate_table(f).to_csv(args.out / 'gate_by_group.csv', index=False)
    plot_predictability(zeta, args.out / '1_predictability_of_zeta.png')
    plot_comparison(table, args.out / '2_comparison.png')
    plot_cumulative(f, args.out / '3_cumulative.png')
    plot_gate(f, args.out / '4_gate.png')
    plot_regimes(table, args.out / '5_regimes.png')

    pd.set_option('display.width', 220, 'display.max_columns', 30)
    print(zeta.round(4).to_string(index=False))
    print(table[table['sample'].isin(['all', 'calm', 'turbulent'])].round(4).to_string(index=False))
    print(gate_vs_ungated(f).round(4).to_string(index=False))
    print(gate_table(f).round(3).to_string(index=False))
    print(f'Tables and charts saved in {args.out}')


if __name__ == '__main__':
    main()
