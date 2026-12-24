"""
Task 3: forecast the implied-volatility change dIV and the structural residual zeta.

Two questions that must not share a table, because they use different information:

  ex_ante      Everything is known at the close of t-1. The structural model is Hull-White on the last
               known SPY return. This is a real forecast, and it matches the paper's baseline.
  conditional  The move of SPY from t-1 to t is given. The structural model is A_d(t-1) * dS(t), so the
               target of the ML part is exactly the brief's residual zeta(t) = dIV(t) - A_d(t-1) * dS(t).
               It is not a forecast of dIV: it asks what is left once the move of SPY is explained.

Models. Regressions: one coefficient on the previous IV change, ridge, Huber ridge. Networks: the
brief's own snippet, single network, shared-trunk quiet / turbulent network (Soft-MoE), and the gated
residual with the paper's bounded gate or a plain 0-1 gate. See gated_network.py.

Protocol (Task 1): 36 training months, next month as test, 84 times, calls and puts separate. The last
20% of the training dates choose penalties and stop training. Rows whose target is only known after a
boundary are dropped on both boundaries. Nothing was tuned on the test months.

Usage: python iv_forecast.py [path_to_parquet] [--out DIR] [--jobs N] [--seeds N]
Writes monthly squared errors, score tables and charts to iv_forecast_output/, and row-level forecasts
to _cache/ (needed by enhanced_hedge.py, not committed).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')              # one process per month: more threads only slow it down

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from extended_features import FEATURES_EXT, load_extended_panel
from gated_network import Config, fit, predict, standardise, to_data
from scoring import score_table
from task1_preprocessing import DATA, HERE, TARGET, TEST_MONTHS, TRAIN_MONTHS

torch.set_num_threads(1)
SIDES = {'C': 'Call', 'P': 'Put'}
VALID_SHARE = 0.20
RIDGE = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)           # penalty relative to the size of X'X
HUBER_DELTA = 1.0                               # in standard deviations of the target

SINGLE = Config(experts=1)
MOE = Config()
GATED = Config(gate='bounded', residual=True)
BRIEF = Config(layers=2, experts=1, gate='plain', ml_loss=False)     # the snippet of Task 3, as given
NETWORKS = {
    'ex_ante': {
        'Brief snippet': BRIEF,
        'Single network K=1': SINGLE,
        'Single network K=5': Config(experts=1, batches=5),
        'Soft-MoE K=1': MOE,
        'Soft-MoE K=5': Config(batches=5),
        'Soft-MoE vov router K=1': Config(router='vov'),
        'Gated residual K=1': GATED,
        'Gated residual K=5': Config(gate='bounded', residual=True, batches=5),
        'Gated residual 0-1 gate K=1': Config(gate='plain', residual=True),
        'Gated residual K=1, inputs not clipped': Config(gate='bounded', residual=True, clip=False),
    },
    'conditional': {
        'Brief snippet': BRIEF,
        'Gated residual K=1': GATED,
        'Gated residual K=5': Config(gate='bounded', residual=True, batches=5),
        'Gated residual 0-1 gate K=1': Config(gate='plain', residual=True),
        'Gated residual K=1, inputs not clipped': Config(gate='bounded', residual=True, clip=False),
    },
}
STRUCT = 'Hull-White'
ZERO = 'No change'


# ---------------------------------------------------------------- data
def add_moves(panel):
    """MOVE: SPY return from the quote date to the next one, i.e. dS(t)/S(t-1). Outcome, not a feature."""
    price = panel.groupby('QUOTE_DATE').UNDERLYING_LAST.first()
    panel = panel.assign(MOVE=panel.TARGET_DATE.map(price) / panel.UNDERLYING_LAST - 1)
    return panel.dropna(subset=['MOVE'])


def window(panel, month):
    """(training rows, inner training rows, validation rows, test rows) for one test month."""
    train = panel[(panel.YM >= month - TRAIN_MONTHS) & (panel.YM < month) & (panel.TARGET_DATE < month.start_time)]
    dates = np.sort(train.QUOTE_DATE.unique())
    first_valid = pd.Timestamp(dates[int(len(dates) * (1 - VALID_SHARE))])
    inner, valid = train[train.TARGET_DATE < first_valid], train[train.QUOTE_DATE >= first_valid]
    test = panel[panel.YM == month]
    assert inner.TARGET_DATE.max() < valid.QUOTE_DATE.min() and train.TARGET_DATE.max() < test.QUOTE_DATE.min()
    return train, inner, valid, test


def parabola(d, move):
    """Hull-White regressors for dIV: move / sqrt(T) * (1, delta, delta^2)."""
    base, delta = (d[move] / np.sqrt(d.DTE / 365)).to_numpy(), d.DELTA.to_numpy()
    return np.column_stack([base, base * delta, base * delta**2])


def vov_weight(d):
    """Weight of a row in the loss: calm days count more, within a factor of 4 of the median day."""
    return np.clip(d.VOL_OF_VOL.median() / d.VOL_OF_VOL, 0.25, 4).to_numpy()


# ---------------------------------------------------------------- regressions
def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def ridge(X, y, penalty):
    A = X.T @ X
    P = np.diag(np.r_[0, np.full(X.shape[1] - 1, penalty * len(X))])      # column 0 is the intercept
    return np.linalg.solve(A + P, X.T @ y)


def huber_ridge(X, y, penalty, w):
    """Weighted Huber loss plus ridge penalty. y in standard deviations."""
    w = w / w.sum()

    def loss(beta):
        e = X @ beta - y
        small = np.abs(e) <= HUBER_DELTA
        value = np.where(small, e**2 / 2, HUBER_DELTA * (np.abs(e) - HUBER_DELTA / 2))
        grad = X.T @ (w * np.clip(e, -HUBER_DELTA, HUBER_DELTA))
        return w @ value + penalty / 2 * beta[1:] @ beta[1:], grad + penalty * np.r_[0, beta[1:]]
    return minimize(loss, ridge(X, y, penalty), jac=True, method='L-BFGS-B').x


# ---------------------------------------------------------------- one month
def run_month(args):
    """Every model of one information set, one option type, one test month."""
    panel, info, month, seeds = args
    move = 'SPY_LOG_RET' if info == 'ex_ante' else 'MOVE'
    train, inner, valid, test = window(panel, month)
    out = {ZERO: np.zeros(len(test))}

    # structural model: used as a benchmark (fit on the full window) and inside the networks (inner fit)
    coef = {k: ols(parabola(d, move), d[TARGET].to_numpy()) for k, d in (('train', train), ('inner', inner))}
    struct = {k: parabola(d, move) @ coef[c] for k, d, c in
              (('train', train, 'train'), ('inner', inner, 'inner'), ('valid', valid, 'inner'), ('test', test, 'train'))}
    out[STRUCT] = struct['test']

    # Regressions fit what the structural model leaves. ex_ante: the whole of dIV, as SPY's past return is a feature
    offset = {k: struct[k] if info == 'conditional' else np.zeros(len(struct[k])) for k in struct}
    y = {k: d[TARGET].to_numpy() - offset[k] for k, d in (('train', train), ('inner', inner), ('valid', valid))}
    last = train.IV_DELTA_LAST.to_numpy()
    out['Previous change'] = offset['test'] + test.IV_DELTA_LAST.to_numpy() * (last @ y['train']) / (last @ last)

    def design(d, ref):
        return np.column_stack([np.ones(len(d)), standardise(d, ref, FEATURES_EXT)])

    chosen = {}
    unit = y['train'].std()
    fits = {'Ridge': lambda X, t, p, w: ridge(X, t, p), 'Huber ridge': huber_ridge}
    for name, estimator in fits.items():
        X_in, X_va = design(inner, inner), design(valid, inner)
        errors = [np.square(y['valid'] / unit - X_va @ estimator(X_in, y['inner'] / unit, p, vov_weight(inner))).sum()
                  for p in RIDGE]
        chosen[name] = RIDGE[int(np.argmin(errors))]
        beta = estimator(design(train, train), y['train'] / unit, chosen[name], vov_weight(train))
        out[name] = offset['test'] + design(test, train) @ beta * unit

    # networks: everything in standard deviations of the target
    unit = inner[TARGET].std()
    tau, spread = inner.VOL_OF_VOL.quantile(0.8), inner.VOL_OF_VOL.std()
    samples = {clip: {k: to_data(standardise(d, inner, FEATURES_EXT, clip), (d.VOL_OF_VOL - tau) / spread,
                                 struct[k] / unit, np.ones(len(d)), d[TARGET] / unit, vov_weight(d))
                      for k, d in (('inner', inner), ('valid', valid), ('test', test))} for clip in (True, False)}
    diagnostics = []
    for name, cfg in NETWORKS[info].items():
        sample = samples[cfg.clip]
        runs = [fit(cfg, sample['inner'], sample['valid'], seed) for seed in range(seeds)]
        forecasts = [predict(net, sample['test']) for net, _ in runs]
        total, ml, gate = (np.mean([f[i] for f in forecasts], 0) for i in range(3))
        out[name] = total * unit
        if cfg.gate:
            for f_total, f_ml, g in forecasts:  # Theorem 3.1, checked on every forecast
                low, high = np.minimum(f_ml, sample['test'].struct.numpy()), np.maximum(f_ml, sample['test'].struct.numpy())
                assert ((f_total >= low - 1e-5) & (f_total <= high + 1e-5)).all()
            if cfg.ml_loss:
                out[f'{name}, gate removed'] = ml * unit
        diagnostics.append({'model': name, 'epochs': np.mean([e for _, e in runs]), 'gate_mean': gate.mean(),
                            'gate_p5': np.quantile(gate, .05), 'gate_p95': np.quantile(gate, .95)})

    key = {'info': info, 'side': SIDES[test.cp.iloc[0]], 'month': str(month)}
    frame = pd.DataFrame(out, index=test.index).astype('float32')
    diagnostics = pd.DataFrame(diagnostics).assign(**key)
    penalties = pd.DataFrame([{**key, 'model': k, 'penalty': v} for k, v in chosen.items()])
    return key, frame, diagnostics, penalties


def walk_forward(panel, info, pool, seeds, months=None):
    # by calendar month: the extra features remove January 2010, so counting months would skip January 2013
    months = months if months is not None else pd.period_range(end=panel.YM.max(), periods=TEST_MONTHS, freq='M')
    keep = ['QUOTE_DATE', 'TARGET_DATE', 'YM', 'cp', 'DELTA', 'DTE', 'MOVE', TARGET] + FEATURES_EXT
    keep = list(dict.fromkeys(keep))
    jobs = []
    for month in months:
        near = panel[(panel.YM >= month - TRAIN_MONTHS) & (panel.YM <= month)]
        jobs += [(near.loc[near.cp == cp, keep], info, month, seeds) for cp in SIDES]
    results = list(pool.map(run_month, jobs))
    forecasts = pd.concat([r[1] for r in results]).sort_index()
    return forecasts, pd.concat([r[2] for r in results]), pd.concat([r[3] for r in results])


# ---------------------------------------------------------------- tables
def daily_t(error_model, error_benchmark, date, lags=5):
    """t-stat of the daily cut in squared error (Newey-West). Options of one day move together."""
    x = pd.Series(np.square(error_benchmark) - np.square(error_model)).groupby(np.asarray(date)).sum().to_numpy()
    e = x - x.mean()
    variance = e @ e + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) for k in range(1, lags + 1))
    return x.sum() / np.sqrt(variance) if variance > 0 else np.nan


def add_r_d(sse, benchmark):
    """R_D of eq. 8.48: mean monthly gain over the root mean square of the monthly losses."""
    gain = 1 - sse.drop(columns=benchmark).div(sse[benchmark], axis=0)
    return gain.mean() / np.sqrt(gain.clip(upper=0).pow(2).mean())


def score_all(panel, forecasts, info):
    """Five scores and a t-stat for every model, against no change and against the structural model."""
    d = panel.loc[forecasts.index]
    errors = forecasts.rsub(d[TARGET], axis=0)
    scores, monthly = [], []
    for cp, side in SIDES.items():
        mask = d.cp == cp
        sse = errors[mask].pow(2).groupby(d.YM[mask]).sum()
        monthly.append(sse.assign(info=info, side=side))
        for benchmark in (ZERO, STRUCT):
            table = score_table(sse, benchmark)
            table['R_D'] = add_r_d(sse, benchmark)
            table['t_stat'] = [daily_t(errors.loc[mask, m].to_numpy(), errors.loc[mask, benchmark].to_numpy(),
                                       d.QUOTE_DATE[mask]) for m in table.index]
            scores.append(table.rename_axis('model').reset_index().assign(info=info, side=side, benchmark=benchmark))
    first = ['info', 'side', 'benchmark', 'model']
    scores = pd.concat(scores)
    return scores[first + [c for c in scores if c not in first]], pd.concat(monthly).rename_axis('month').reset_index()


# ---------------------------------------------------------------- checks
def check_no_look_ahead(panel, pool, month='2016-03'):
    """Scramble every outcome of the test month: the forecasts for that month must not change.

    In the conditional set the move of SPY is an input by definition, so only dIV is scrambled there."""
    month, rng = pd.Period(month), np.random.default_rng(0)
    fake = panel.copy()
    later = (fake.TARGET_DATE >= month.start_time).to_numpy()
    fake.loc[later, TARGET] = rng.permutation(fake.loc[later, TARGET].to_numpy())
    # the previous day's outcome becomes a feature the day after, so features stay as observed
    for info in NETWORKS:
        if info == 'ex_ante':
            fake.loc[later, 'MOVE'] = rng.normal(size=later.sum())
        else:
            fake['MOVE'] = panel.MOVE
        a, b = (walk_forward(p, info, pool, 1, [month])[0] for p in (panel, fake))
        pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Task 3: forecast dIV and the structural residual')
    ap.add_argument('data', nargs='?', default=DATA)
    ap.add_argument('--out', type=Path, default=HERE / 'iv_forecast_output')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--seeds', type=int, default=3, help='networks per model, forecasts averaged')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = HERE / '_cache'
    cache.mkdir(exist_ok=True)

    panel = add_moves(load_extended_panel(args.data))
    with ProcessPoolExecutor(args.jobs) as pool:
        check_no_look_ahead(panel, pool)
        print('Look-ahead check passed', flush=True)
        parts = {info: walk_forward(panel, info, pool, args.seeds) for info in NETWORKS}
    scores, monthly = zip(*(score_all(panel, f, info) for info, (f, _, _) in parts.items()))
    scores = pd.concat(scores)
    scores.to_csv(args.out / 'scores.csv', index=False)
    pd.concat(monthly).to_csv(args.out / 'monthly_sse.csv', index=False)
    pd.concat([p[1] for p in parts.values()]).to_csv(args.out / 'network_diagnostics.csv', index=False)
    pd.concat([p[2] for p in parts.values()]).to_csv(args.out / 'penalties.csv', index=False)
    rows = panel[['QUOTE_DATE', 'option_id', 'cp', TARGET]]
    for info, (f, _, _) in parts.items():
        rows.join(f, how='inner').to_parquet(cache / f'iv_forecasts_{info}.parquet', index=False)

    pd.set_option('display.width', 220)
    percent = ['Gain_mean', 'Gain_HW', 'positive_rate', 'negative_rate', 'negative_avg']
    for key, t in scores.groupby(['info', 'side', 'benchmark'], sort=False):
        t = t.set_index('model')[percent + ['R_D', 't_stat']]
        t[percent] *= 100
        print('\n' + ' | '.join(key) + '  (%)\n' + t.round(2).to_string())


if __name__ == '__main__':
    main()
