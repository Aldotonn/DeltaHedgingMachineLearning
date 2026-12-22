"""
Walk-forward forecasts with the Hull & White (2017) model, and their errors.

Every trading day t, separately for calls and puts:
  1. fit a, b, c by OLS on the last WINDOW days whose outcome is already known at t;
  2. forecast the change from t to t+1 for every option quoted at t;
  3. compare with what happened; that day then enters the window used at t+1.

Two targets, each with its own OLS without intercept and the same parabola in delta:
  hedge : (df - d_BS*dS)/S = (vega/S)/sqrt(T) * (dS/S) * (a + b*d + c*d^2)   [eq. 6, as hw_baseline.py]
  iv    : IV(t+1) - IV(t)  =       1/sqrt(T)  * (dS/S) * (a + b*d + c*d^2)

The model is conditional on dS: it says how the option reacts to the move of the
underlying from t to t+1, it does not forecast that move. a, b, c only use data up to t.

error = realised - forecast. The benchmark is "no model", i.e. forecast = 0
(for `hedge` this is the plain Black-Scholes delta hedge).
gain  = 1 - SSE(model) / SSE(no model)

Usage: python hw_forecast.py [path_to_parquet] [--out DIR] [--window 756] [--expanding]
Without arguments it reads option_dataset.parquet.gzip next to this script
(read-only) and writes CSVs and PNGs to hw_forecast_output/.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hw_baseline import load_pairs

HERE = Path(__file__).resolve().parent
WINDOW = 756                                    # trading days, about 36 months
SIDES = {'C': 'Call', 'P': 'Put'}
# target -> (scale used in tables and charts, unit, name)
TARGETS = {
    'hedge': (1e4, 'bp di S', 'errore di copertura'),
    'iv': (100, 'punti di vol', 'variazione della IV'),
}


# ---------------------------------------------------------------- model
def add_targets(p):
    """Columns y_<target> and base_<target>; regressors are base * (1, d, d^2)."""
    p = p.sort_values(['di', 'oid']).reset_index(drop=True)
    p['y_hedge'], p['base_hedge'] = p.eps_bs, p.x0
    p['y_iv'] = p.IV_DELTA                      # vendor column: IV(t+1) - IV(t)
    p['base_iv'] = p.dS_n / np.sqrt(p['T'])
    return p


def walk_forward(p, target, window=WINDOW, expanding=False):
    """One-day-ahead forecasts. Returns (forecasts aligned to p.index, daily a, b, c)."""
    n_days = p.di.max() + 1
    pred = pd.Series(np.nan, index=p.index)
    coefs = []
    for cp in SIDES:
        q = p[p.cp == cp]
        base, d = q[f'base_{target}'].values, q.DELTA.values
        X, y, day = np.column_stack([base, base * d, base * d**2]), q[f'y_{target}'].values, q.di.values
        # X'X and X'y of each day: a window's OLS only needs their sums
        lo, hi = np.searchsorted(day, np.arange(n_days)), np.searchsorted(day, np.arange(n_days), 'right')
        XX = np.array([X[i:j].T @ X[i:j] for i, j in zip(lo, hi)])
        Xy = np.array([X[i:j].T @ y[i:j] for i, j in zip(lo, hi)])
        out = np.full(len(q), np.nan)
        for t in range(window, n_days):
            if lo[t] == hi[t]:
                continue
            # pairs (s, s+1) with s <= t-1: the last outcome used is the one observed at t
            s = slice(0 if expanding else t - window, t)
            beta = np.linalg.solve(XX[s].sum(0), Xy[s].sum(0))
            out[lo[t]:hi[t]] = X[lo[t]:hi[t]] @ beta
            coefs.append((target, cp, q.QUOTE_DATE.iloc[lo[t]], *beta))
        pred[q.index] = out
    return pred, pd.DataFrame(coefs, columns=['target', 'cp', 'date', 'a', 'b', 'c'])


# ---------------------------------------------------------------- errors
def daily_t_stat(d, lags=5):
    """t-stat of the daily loss reduction (Diebold-Mariano, Newey-West errors).

    Options quoted on the same day move together, so the unit is the day."""
    x = (d.y**2 - d.err**2).groupby(d.QUOTE_DATE).sum().values
    e = x - x.mean()
    lrv = e @ e + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) for k in range(1, lags + 1))
    return x.mean() * len(x) / np.sqrt(lrv)


def error_stats(d):
    """d has columns y (realised), pred, err, in the units of TARGETS."""
    return pd.Series({
        'n': len(d),
        'bias': d.err.mean(),
        'mae': d.err.abs().mean(), 'mae_no_model': d.y.abs().mean(),
        'rmse': np.sqrt((d.err**2).mean()), 'rmse_no_model': np.sqrt((d.y**2).mean()),
        'gain': 1 - (d.err**2).sum() / (d.y**2).sum(),
    })


def tidy(f, target):
    """Forecasts of one target, rescaled to its reporting unit."""
    d = f[['QUOTE_DATE', 'cp', 'DELTA', 'dS_n']].copy()
    d['y'], d['pred'] = f[f'y_{target}'] * TARGETS[target][0], f[f'pred_{target}'] * TARGETS[target][0]
    d['err'] = d.y - d.pred
    d['month'] = d.QUOTE_DATE.dt.to_period('M').dt.to_timestamp()
    d['year'] = d.QUOTE_DATE.dt.year
    d['abs_delta'] = pd.cut(d.DELTA.abs(), np.arange(0.1, 0.91, 0.1).round(1))
    d['move'] = pd.cut(d.dS_n * 100, [-np.inf, -2, -1, -0.5, 0, 0.5, 1, 2, np.inf],
                       labels=['< −2', '−2 a −1', '−1 a −0.5', '−0.5 a 0', '0 a 0.5', '0.5 a 1', '1 a 2', '> 2'])
    return d


# ---------------------------------------------------------------- charts
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID, GREY = '#191919', '#666666', '#e6e6e6', '#9a9a9a'
plt.rcParams.update({
    'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'lines.linewidth': 2, 'legend.frameon': False,
})


def grid_2x2(title, subtitle, sharey='row'):
    """Rows = targets, columns = calls / puts."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), sharey=sharey, layout='constrained')
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.91), h_pad=0.1, w_pad=0.1)
    fig.text(0.012, 0.968, title, fontsize=14, fontweight='bold')
    fig.text(0.012, 0.938, subtitle, fontsize=10, color=INK2)
    for row, target in zip(axes, TARGETS):
        for ax, cp in zip(row, SIDES):
            ax.set_title(f'{SIDES[cp]}: {TARGETS[target][2]}')
    return fig, axes


def plot_forecast_vs_actual(data, path):
    fig, axes = grid_2x2('Previsione e realtà',
                         'Ogni punto è la media di 1/20 delle osservazioni, ordinate per previsione. '
                         'Sulla diagonale la previsione è giusta in media; la banda contiene metà dei casi.',
                         sharey=False)
    for row, (target, (_, unit, _)) in zip(axes, TARGETS.items()):
        for ax, cp in zip(row, SIDES):
            d = data[target][data[target].cp == cp]
            g = d.groupby(pd.qcut(d.pred, 20))
            x, y = g.pred.mean(), g.y.mean()
            ax.fill_between(x, g.y.quantile(.25), g.y.quantile(.75), color=BLUE, alpha=.13, lw=0,
                            label='Metà centrale dei valori reali')
            ax.plot(x, x, color=INK2, lw=1.5, ls=(0, (6, 4)), label='Previsione perfetta')
            ax.plot(x, y, 'o', color=BLUE, ms=8, mec='white', mew=1.5, label='Media reale')
            ax.set(xlabel=f'Previsto ({unit})', ylabel=f'Reale ({unit})')
    axes[0, 0].legend(loc='upper left')
    save(fig, path)


def plot_error_over_time(data, path):
    fig, axes = grid_2x2('Errore mese per mese',
                         'RMSE mensile delle previsioni a un giorno. Dove la linea blu sta sotto la grigia, il modello aiuta.')
    for row, (target, (_, unit, _)) in zip(axes, TARGETS.items()):
        for ax, cp in zip(row, SIDES):
            d = data[target][data[target].cp == cp]
            m = np.sqrt((d[['y', 'err']]**2).groupby(d.month).mean())
            ax.plot(m.index, m.y, color=GREY, lw=2, label='Senza modello (previsione = 0)')
            ax.plot(m.index, m.err, color=BLUE, lw=2, label='Hull-White')
        row[0].set_ylim(bottom=0)               # after both sides are drawn: the y axis is shared
        row[0].set_ylabel(f'RMSE ({unit})')
    axes[0, 0].legend(loc='upper left')
    save(fig, path)


def plot_error_by_group(data, group, xlabel, title, path):
    fig, axes = grid_2x2(title, 'RMSE delle previsioni a un giorno. '
                         'Sopra le barre: riduzione dell\'errore quadratico rispetto a non usare il modello (Gain).')
    for row, (target, (_, unit, _)) in zip(axes, TARGETS.items()):
        for ax, cp in zip(row, SIDES):
            d = data[target][data[target].cp == cp]
            s = d.groupby(group, observed=True)[['y', 'err']].apply(error_stats)
            x = np.arange(len(s))
            ax.bar(x - .2, s.rmse_no_model, .36, color='#c4c4c4', label='Senza modello (previsione = 0)')
            ax.bar(x + .2, s.rmse, .36, color=BLUE, label='Hull-White')
            for i, r in enumerate(s.itertuples()):
                ax.text(i, max(r.rmse, r.rmse_no_model), f'{r.gain:+.0%}'.replace('-0%', '0%').replace('+0%', '0%').replace('-', '−'),
                        ha='center', va='bottom', fontsize=9)
            labels = [f'{v.left:.1f}–{v.right:.1f}' if isinstance(v, pd.Interval) else v
                      for v in s.index]
            ax.set_xticks(x, labels, fontsize=9)
            ax.grid(axis='x', visible=False)
            ax.margins(y=.12)
            ax.set_xlabel(xlabel)
        row[0].set_ylabel(f'RMSE ({unit})')
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', bbox_to_anchor=(0.995, 0.995), ncols=2)
    save(fig, path)


def plot_coefficients(coefs, path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True, layout='constrained')
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.91), h_pad=0.1)
    fig.text(0.012, 0.968, 'Come cambiano a, b, c quando la finestra avanza', fontsize=14, fontweight='bold')
    fig.text(0.012, 0.938, 'Coefficienti ristimati ogni giorno (regressione sull\'errore di copertura, eq. 6).',
             fontsize=10, color=INK2)
    c = coefs[coefs.target == 'hedge']
    for ax, k in zip(axes, 'abc'):
        ax.axhline(0, color=INK2, lw=1)
        for cp, color in zip(SIDES, (ORANGE, AQUA)):
            d = c[c.cp == cp]
            ax.plot(d.date, d[k], color=color, label=SIDES[cp])
        ax.set_title(k)
    axes[0].legend(loc='upper left', ncols=2)
    save(fig, path)


def save(fig, path):
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Hull-White walk-forward forecast errors')
    ap.add_argument('data', nargs='?', default=HERE / 'option_dataset.parquet.gzip')
    ap.add_argument('--out', type=Path, default=HERE / 'hw_forecast_output')
    ap.add_argument('--window', type=int, default=WINDOW, help='training window in trading days')
    ap.add_argument('--expanding', action='store_true', help='keep all past data instead of a fixed-length window')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    p = add_targets(load_pairs(args.data))
    coefs = []
    for target in TARGETS:
        p[f'pred_{target}'], c = walk_forward(p, target, args.window, args.expanding)
        coefs.append(c)
    coefs = pd.concat(coefs)
    f = p[p.pred_hedge.notna()]
    data = {target: tidy(f, target) for target in TARGETS}

    # error tables
    summary, groups = [], []
    for target, d in data.items():
        for cp, name in SIDES.items():
            s = d[d.cp == cp]
            row = error_stats(s)
            row['t_stat'] = daily_t_stat(s)
            summary.append({'target': target, 'unit': TARGETS[target][1], 'side': name, **row})
            for by in ['year', 'abs_delta', 'move']:
                g = s.groupby(by, observed=True)[['y', 'err']].apply(error_stats).reset_index(names='group')
                g.insert(0, 'by', by), g.insert(0, 'side', name), g.insert(0, 'target', target)
                groups.append(g)
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out / 'error_summary.csv', index=False)
    pd.concat(groups).to_csv(args.out / 'error_by_group.csv', index=False)
    coefs.to_csv(args.out / 'coefficients_daily.csv', index=False)

    plot_forecast_vs_actual(data, args.out / '1_previsione_vs_reale.png')
    plot_error_over_time(data, args.out / '2_errore_nel_tempo.png')
    plot_error_by_group(data, 'abs_delta', '|Delta| dell\'opzione', 'Errore per delta',
                        args.out / '3_errore_per_delta.png')
    plot_error_by_group(data, 'move', 'Movimento di SPY da t a t+1 (%)', 'Errore per movimento del sottostante',
                        args.out / '4_errore_per_movimento.png')
    plot_coefficients(coefs, args.out / '5_coefficienti.png')

    kind = 'expanding' if args.expanding else 'rolling'
    print(f'{kind} window, {args.window} days; {len(f):,} forecasts on {f.QUOTE_DATE.nunique():,} days, '
          f'{f.QUOTE_DATE.min():%Y-%m-%d} to {f.QUOTE_DATE.max():%Y-%m-%d}')
    print(summary.round(3).to_string(index=False))
    print(f'Tables and charts saved in {args.out}')


if __name__ == '__main__':
    main()
