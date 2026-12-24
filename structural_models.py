"""
Structural (Hull-White) model with the regularisation of Bloch-Jafarov, section 2.3.

    y = base * (a + b*delta + c*delta^2) + error,   calls and puts fitted separately

Three problems, never to be mixed in one table:
    forecast : y = dIV,              base = (known return, t-2 to t-1) / sqrt(T)   usable the day before
    reaction : y = dIV,              base = (return over the target day) / sqrt(T) given the stock move
    hedge    : y = BS hedging error, base = vega/S * (return over the target day) / sqrt(T)
In `hedge` only a, b, c are estimated, on past data, and they give the hedge ratio before the move.

Versions:
    OLS             no regularisation
    Ridge           penalty chosen on the last 20% of the days of each training window
    Ridge+smooth    a, b, c averaged with the previous window (alpha = 0.5, fixed beforehand; eq. 2.7)
    Huber+vov       Huber loss (1.35 robust standard deviations) and a penalty that rises with
                    vol-of-vol (eq. 2.8 to 2.10); quiet penalty = the Ridge one, turbulent = 10 times it

Sample: extended_features.py, further restricted to contracts also quoted the next day, so that
the three problems use the same rows. 36 months of training, next month as test, 84 times.

Usage: python structural_models.py [path_to_parquet] [--out DIR]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from extended_features import load_extended_panel, rolling_split
from hw_baseline import load_pairs
from scoring import score
from task1_preprocessing import DATA, HERE

SIDES = {'C': 'Calls', 'P': 'Puts'}
PROBLEMS = ['forecast', 'reaction', 'hedge']
MODELS = ['OLS', 'Ridge', 'Ridge+smooth', 'Huber+vov']
PENALTIES = [0, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3]    # relative to the mean square of each regressor
SMOOTH, HUBER, TURBULENT_FACTOR, VALIDATION = 0.5, 1.35, 10, 0.2
SPECIAL_DAY = pd.Timestamp('2018-12-24')
_data = {}


def load_sample(path=DATA):
    """Rows with the nine features and a quote on the next day, plus what the regressions need."""
    pairs = load_pairs(path)[['QUOTE_DATE', 'oid', 'dS_n', 'eps_bs', 'VEGA']].rename(columns={'oid': 'option_id'})
    d = load_extended_panel(path).merge(pairs, on=['QUOTE_DATE', 'option_id'], validate='1:1')
    root_t = np.sqrt(d.DTE / 365)
    d['base_forecast'] = d.SPY_LOG_RET / root_t
    d['base_reaction'] = d.dS_n / root_t
    d['base_hedge'] = d.VEGA / d.UNDERLYING_LAST * d.dS_n / root_t
    d['y_forecast'] = d['y_reaction'] = d.IV_DELTA
    d['y_hedge'] = d.eps_bs
    return d.sort_values(['QUOTE_DATE', 'option_id']).reset_index(drop=True)


def design(d, problem):
    base, x = d[f'base_{problem}'].to_numpy(), d.DELTA.to_numpy()
    return np.column_stack([base, base * x, base * x**2]), d[f'y_{problem}'].to_numpy()


def ridge(X, y, penalty, w=None):
    """Weighted ridge on regressors scaled to unit mean square; coefficients in original units."""
    w = np.ones(len(y)) if w is None else w
    scale = np.sqrt((X**2).mean(0))
    Z = X / scale
    A = Z.T @ (Z * w[:, None]) / len(y) + penalty * np.eye(X.shape[1])
    return np.linalg.solve(A, Z.T @ (y * w) / len(y)) / scale


def huber(X, y, penalty, steps=15):
    """Ridge with Huber loss, by iteratively reweighted least squares."""
    beta = ridge(X, y, penalty)
    for _ in range(steps):
        r = y - X @ beta
        limit = HUBER * 1.4826 * np.median(np.abs(r))
        new = ridge(X, y, penalty, np.minimum(1, limit / np.maximum(np.abs(r), 1e-12)))
        if np.allclose(new, beta, rtol=1e-4):
            break
        beta = new
    return beta


def split_validation(train):
    """True for the last 20% of the training days."""
    days = np.sort(train.QUOTE_DATE.unique())
    return (train.QUOTE_DATE >= days[int(len(days) * (1 - VALIDATION))]).to_numpy()


def choose_penalty(X, y, late):
    sse = [np.sum((y[late] - X[late] @ ridge(X[~late], y[~late], p))**2) for p in PENALTIES]
    return PENALTIES[int(np.argmin(sse))]


def vov_weight(train):
    """w in (0, 1): how high vol-of-vol is at the end of the window, against the window itself."""
    v = train.groupby('QUOTE_DATE').VOL_OF_VOL.first()
    return 1 / (1 + np.exp(-(v.iloc[-1] - v.median()) / v.std()))


def run(job):
    problem, side = job
    d = _data['sample']
    d = d[d.cp == side]
    rows, days, smooth = [], [], None
    for month, train, test in rolling_split(d):
        X, y = design(train, problem)
        Xt, yt = design(test, problem)
        penalty = choose_penalty(X, y, split_validation(train))
        w = vov_weight(train)
        raw = ridge(X, y, penalty)
        smooth = raw if smooth is None else SMOOTH * raw + (1 - SMOOTH) * smooth
        fits = {'OLS': ridge(X, y, 0), 'Ridge': raw, 'Ridge+smooth': smooth,
                'Huber+vov': huber(X, y, penalty * (1 + (TURBULENT_FACTOR - 1) * w))}
        errors = pd.DataFrame({'No model': yt} | {m: yt - Xt @ b for m, b in fits.items()})
        days.append((errors**2).groupby(test.QUOTE_DATE.to_numpy()).sum().assign(n=len(yt)))
        rows += [dict(problem=problem, side=SIDES[side], test_month=str(month), model=m,
                      penalty=penalty, vov_weight=w, a=b[0], b=b[1], c=b[2]) for m, b in fits.items()]
    return problem, side, pd.concat(days), pd.DataFrame(rows)


def tables(results):
    out = []
    for problem, side, daily, _ in results:
        for sample, x in (('all days', daily), ('without 24 Dec 2018', daily.drop(SPECIAL_DAY, errors='ignore'))):
            sse = x.drop(columns='n').groupby(x.index.to_period('M')).sum()
            for m in MODELS:
                out.append(dict(problem=problem, side=SIDES[side], sample=sample, model=m)
                           | score(sse[m], sse['No model']).to_dict())
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description='Regularised Hull-White models')
    ap.add_argument('data', nargs='?', default=DATA)
    ap.add_argument('--out', type=Path, default=HERE / 'structural_output')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _data['sample'] = load_sample(args.data)
    print('rows:', _data['sample'].cp.value_counts().to_dict())
    with Pool(4) as pool:                       # workers inherit the sample (fork)
        results = pool.map(run, [(p, s) for p in PROBLEMS for s in SIDES], chunksize=1)
    gains = tables(results)
    gains.to_csv(args.out / 'gains.csv', index=False)
    pd.concat([r[3] for r in results]).to_csv(args.out / 'coefficients.csv', index=False)
    print(gains.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
