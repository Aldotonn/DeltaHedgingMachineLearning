"""
Task 2, last step: blend a quiet and a turbulent estimator with the routing operator.

    forecast = (1 - rho_t) * M_Q + rho_t * M_T        rho_t = P(day t+1 turbulent), known at t

  rho      : from regime_classifier.py, trained only to predict the regime. Four versions: the
             sigmoid of the brief rho(v; tau, s) with v = vol-of-vol or VIX, and the network.
  M_Q, M_T : two Hull-White regressions, y = (vega/S)/sqrt(T) * (dS/S) * (a + b*d + c*d^2) with
             y = (df - d_BS*dS)/S, separately for calls and puts. Every training day enters M_Q with
             weight 1 - rho and M_T with weight rho.
Any other pair of estimators (for example the networks of Task 3) can take the place of M_Q and M_T.

This step shows what the router does; the regime forecast is judged in regime_classifier.py.
Protocol of Task 1: 36 training months, next month as test, 84 times.

Usage: python regime_blend.py [path_to_parquet] [--out DIR] [--jobs N]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from regime_classifier import daily_table, fit_window, header, rho, test_months, year_axis  # sets one thread

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from hw_baseline import load_pairs
from hw_forecast import AQUA, BLUE, GREY, INK2, ORANGE, SIDES, save
from regime_router import daily_moments, fit_hull_white, sse

HERE = Path(__file__).resolve().parent
ROUTERS = {'router_vov': 'ρ(vol-of-vol; τ, s)', 'router_vix': 'ρ(VIX; τ, s)',
           'network_vov': 'Network, vol-of-vol label', 'network_vix': 'Network, VIX label'}
BRIEF_TAU, BRIEF_S = 0.5, 0.1                   # 0.005 and 10 of the brief, for v in vol points


def run_month(args):
    table, moments, month = args
    torch.set_num_threads(1)
    days, XX, Xy, yy, n = moments
    train, test, _ = fit_window(table, month)

    def rows(d):
        """Days of the period that have option pairs, and their position in the moments."""
        d = d[d.index.isin(days.index)]
        return d, days.index.get_indexer(d.index)

    (train, i), (test, j) = rows(train), rows(test)
    assert days.outcome.iloc[i].max() < test.index.min()
    out = pd.DataFrame({'n': n[j].sum(1), 'y_vov': test.y_vov, 'y_vix': test.y_vix}, index=test.index)
    out['sse_bs'] = yy[j].sum(1)
    out['sse_single'] = sse(fit_hull_white(XX[i], Xy[i]), XX[j], Xy[j], yy[j]).sum(1)
    coefs = []
    for name in ROUTERS:
        w, r = (d[f'prob_{name}'].to_numpy()[:, None, None] for d in (train, test))
        quiet = fit_hull_white(XX[i] * (1 - w[..., None]), Xy[i] * (1 - w))
        turbulent = fit_hull_white(XX[i] * w[..., None], Xy[i] * w)
        out[f'rho_{name}'] = r[:, 0, 0]
        for label, theta in (('quiet', quiet), ('turbulent', turbulent), ('blend', (1 - r) * quiet + r * turbulent)):
            out[f'sse_{name}_{label}'] = sse(theta, XX[j], Xy[j], yy[j]).sum(1)
        for estimator, theta in (('Q', quiet), ('T', turbulent)):
            for side, (a, b, c) in zip(SIDES, theta):
                coefs.append({'test_month': str(month), 'router': name, 'estimator': estimator, 'side': side,
                              'a': a, 'b': b, 'c': c, 'effective_days': (w if estimator == 'T' else 1 - w).sum()})
    return out, coefs


def error_table(daily):
    """RMSE in basis points of S, on all days and by the regime that then occurred."""
    rows = []
    for name, title in ROUTERS.items():
        on = daily[f"y_{name.split('_')[1]}"] == 1
        for sample, d in (('all days', daily), ('calm', daily[~on]), ('turbulent', daily[on])):
            cols = {'Black-Scholes': 'bs', 'single': 'single', 'M_Q': f'{name}_quiet',
                    'M_T': f'{name}_turbulent', 'blend': f'{name}_blend'}
            rows.append({'router': title, 'days': sample, 'n_days': len(d),
                         **{k: np.sqrt(d[f'sse_{c}'].sum() / d.n.sum()) for k, c in cols.items()}})
    return pd.DataFrame(rows)


def plot_router(weights, path):
    """Left: the learned sigmoid against the one with the default numbers. Right: tau and s over time."""
    w = weights[weights.label == 'vov'].reset_index(drop=True)
    fig = plt.figure(figsize=(13, 6.8), layout='constrained')
    header(fig, 'The routing operator ρ(v; τ, s), v = vol-of-vol',
           'τ and s are learned on each 36-month window by a logistic regression on the regime of the next day.',
           top=0.88)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1])
    ax = fig.add_subplot(grid[:, 0])
    v = np.linspace(0, 1.2, 400)
    for tau, s in zip(w.tau, w.s):
        ax.plot(v, rho(v, tau, s), color=BLUE, lw=.8, alpha=.18)
    ax.plot([], [], color=BLUE, lw=1.8, label='Learned, 84 windows')
    ax.plot(v, rho(v, w.tau.median(), w.s.median()), color=ORANGE, lw=2.2, label='Learned, median τ and s')
    ax.plot(v, rho(v, BRIEF_TAU, BRIEF_S), color=INK2, lw=1.8, ls=(0, (5, 3)), label='Brief: τ = 0.005, s = 10')
    ax.set(title='Weight of the turbulent estimator', xlabel='Vol-of-vol at t0 (vol points)', ylabel='ρ',
           xlim=(0, 1.2), ylim=(-.02, 1.02))
    ax.legend(loc='lower right', bbox_to_anchor=(1, .06))
    x = pd.PeriodIndex(w.test_month, freq='M').to_timestamp()
    top, bottom = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    top.plot(x, w.tau, color=BLUE, lw=1.8)
    top.set(title='τ: vol-of-vol at which ρ = 0.5 (vol points)', ylim=(0, None))
    bottom.plot(x, w.s, color=BLUE, lw=1.8)
    bottom.set(title='s: steepness (per vol point)', ylim=(0, None))
    for a in (top, bottom):
        a.grid(axis='x', visible=False)
        year_axis(a, x)
    save(fig, path)


def plot_blend(daily, coefs, path, name='router_vov'):
    """rho over time, and the reaction of at-the-money options in the two estimators and in the blend."""
    c = coefs[(coefs.router == name) & (coefs.side == 'C')]
    c = c.assign(atm=c.a + .5 * c.b + .25 * c.c).pivot(index='test_month', columns='estimator', values='atm') / 1e4
    month = daily.index.strftime('%Y-%m')
    q, t, r = c.Q.loc[month].to_numpy(), c['T'].loc[month].to_numpy(), daily[f'rho_{name}']
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.6), sharex=True, layout='constrained')
    header(fig, 'How the router blends the two estimators', 'Out of sample, ρ(vol-of-vol; τ, s). '
           'Bottom: a + b/2 + c/4 for calls with delta 0.5, i.e. how strongly IV is expected to react to SPY.')
    axes[0].plot(daily.index, r, color=ORANGE, lw=1)
    axes[0].set(title='ρ: weight of the turbulent estimator', ylabel='ρ', ylim=(-.03, 1.03))
    axes[1].plot(daily.index, q, color=BLUE, lw=1.8, label='Quiet estimator M_Q')
    axes[1].plot(daily.index, t, color=AQUA, lw=1.8, label='Turbulent estimator M_T')
    axes[1].plot(daily.index, (1 - r) * q + r * t, color=INK2, lw=1, label='Blend')
    axes[1].axhline(0, color=GREY, lw=1)
    axes[1].set(title='Reaction of implied volatility to SPY', ylabel='a + b/2 + c/4')
    axes[1].legend(loc='best', ncols=3)
    for ax in axes:
        ax.grid(axis='x', visible=False)
    year_axis(axes[1], daily.index)
    save(fig, path)


def main():
    ap = argparse.ArgumentParser(description='Blend of a quiet and a turbulent estimator')
    ap.add_argument('data', nargs='?', default=HERE / 'option_dataset.parquet.gzip')
    ap.add_argument('--out', type=Path, default=HERE / 'classifier_output')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1), help='parallel processes')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(args.data)
    table, moments = daily_table(raw), daily_moments(raw, load_pairs(args.data))
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run_month, [(table, moments, m) for m in test_months(table)], chunksize=4))
    daily = pd.concat([d for d, _ in results]).rename_axis('date')
    coefs = pd.DataFrame([r for _, rows in results for r in rows])
    errors = error_table(daily)
    daily.to_csv(args.out / 'blend_daily.csv', float_format='%.5f')
    coefs.to_csv(args.out / 'blend_coefficients.csv', index=False, float_format='%.4f')
    errors.to_csv(args.out / 'blend_errors.csv', index=False, float_format='%.3f')
    weights = pd.read_csv(args.out / 'weights.csv')         # tau and s, written by regime_classifier.py
    plot_router(weights, args.out / '5_router.png')
    plot_blend(daily, coefs, args.out / '6_blend.png')
    pd.set_option('display.width', 220)
    print(errors.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
