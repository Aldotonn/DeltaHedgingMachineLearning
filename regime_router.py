"""
Task 2, step 2: a trained regime router that blends two Hull-White estimators.

    score  z_t   = w_vov * vov_t + w_vix * vix_t + w_rv * rv_t        (standardised signals)
    router rho_t = 1 / (1 + exp(-s * (z_t - tau)))                    0 = quiet, 1 = turbulent
    M_Q, M_T     : (vega/S)/sqrt(T) * (dS/S) * (a + b*d + c*d^2), each with its own a, b, c
    forecast     : (1 - rho_t) * M_Q + rho_t * M_T      of  y = (df - d_BS*dS)/S

Nothing is set by hand: the three weights, s, tau and the twelve Hull-White coefficients
(quiet / turbulent, calls / puts) are learned together.

WORKING ASSUMPTIONS
 1. End-to-end training. The router never sees a "turbulent day" label: its weights minimise
    the squared hedging error. A label would need a hand-made definition of turbulence, and
    the goal is a better hedge. How well rho predicts tomorrow's regime is measured afterwards.
 2. One router for calls and puts, because the regime belongs to the market, not to the option.
    a, b, c stay separate for calls and puts, as in Hull-White.
 3. s and the size of the weights cannot be told apart (doubling one and halving the other gives
    the same rho). The code learns s*w and -s*tau directly; s is reported as the length of the
    vector s*w, so the reported weights w have length 1.
 4. "Turbulent" is only a name: swapping the two estimators and flipping all signs gives the same
    forecasts. We call turbulent the side where plain Hull-White errs more, in training.
 5. Two penalties keep the router from chasing a few extreme days: one on the size of s*w, one on
    the distance between M_T and M_Q. Their strength is chosen, for each test month, on the last
    12 months of the training window; the model is then refitted on all 36 months.

PROTOCOL (Task 1): train on 36 months, test on the next one, 84 test months. Training pairs whose
outcome falls in the test month are dropped. Signals are standardised with the median and std of
the training window. Signals of day t are known at its close; the error is made from t to t+1.
Plain Hull-White is refitted on exactly the same training days.

Usage: python regime_router.py [path_to_parquet] [--out DIR] [--jobs N]
Without arguments it reads option_dataset.parquet.gzip next to this script and writes tables and
charts to router_output/.
"""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')              # small matrices: several threads per process only slow it down

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from hw_baseline import load_pairs
from hw_forecast import AQUA, BLUE, GREY, INK2, ORANGE, SIDES, save
from regime_detection import daily_signals, regimes

HERE = Path(__file__).resolve().parent
SIGNALS = {'vov': 'Vol-of-vol', 'vix': 'VIX', 'rv': 'Realised volatility'}
TRAIN_MONTHS, TEST_MONTHS, VALIDATION_MONTHS = 36, 84, 12
WEIGHT_PENALTY = (1e-4, 1e-3, 1e-2)             # on |s*w|^2
GAP_PENALTY = (1e-3, 1e-2, 1e-1)                # on the distance between M_T and M_Q
BP = 1e4                                        # errors in basis points of S


# ---------------------------------------------------------------- data
def daily_moments(raw, p):
    """Everything the squared error needs, one entry per day.

    Both models are linear in a, b, c, so a day's squared error only depends on X'X, X'y and y'y.
    Returns (days table with signals, XX [day, side, 3, 3], Xy [day, side, 3], yy, n [day, side])."""
    signals = daily_signals(raw).dropna()       # also drops closed-market days and the warm-up
    p = p[p.QUOTE_DATE.isin(signals.index)]
    days = pd.DatetimeIndex(np.sort(p.QUOTE_DATE.unique()))
    X, y = p[['x0', 'x1', 'x2']].to_numpy(), p.eps_bs.to_numpy() * BP
    key = days.get_indexer(p.QUOTE_DATE) * 2 + (p.cp == 'P').to_numpy()

    def total(v):
        return np.bincount(key, v, minlength=2 * len(days)).reshape(-1, 2)

    XX = np.stack([np.stack([total(X[:, i] * X[:, j]) for j in range(3)], -1) for i in range(3)], -2)
    Xy = np.stack([total(X[:, i] * y) for i in range(3)], -1)
    table = signals.loc[days, list(SIGNALS)].assign(
        month=days.to_period('M'), outcome=p.groupby('QUOTE_DATE').DATE1.first().loc[days])
    return table, XX, Xy, total(y * y), total(np.ones(len(p)))


def sse(theta, XX, Xy, yy):
    """Squared error per day and side; theta is [side, 3] or [day, side, 3]."""
    theta = np.broadcast_to(theta, Xy.shape)
    return yy - 2 * (theta * Xy).sum(-1) + np.einsum('dsi,dsij,dsj->ds', theta, XX, theta)


# ---------------------------------------------------------------- model
def fit_hull_white(XX, Xy):
    return np.linalg.solve(XX.sum(0), Xy.sum(0)[..., None])[..., 0]


def fit_estimators(rho, XX, Xy, gap_penalty):
    """Best a, b, c of M_Q and of the gap M_T - M_Q for a given rho (penalised least squares)."""
    sums = [np.einsum('d,dsij->sij', w, XX) for w in (np.ones_like(rho), rho, rho**2)]
    A = np.block([[sums[0], sums[1]], [sums[1], sums[2] + gap_penalty * sums[0]]])
    b = np.concatenate([Xy.sum(0), np.einsum('d,dsi->si', rho, Xy)], -1)
    sol = np.linalg.solve(A, b[..., None])[..., 0]
    return sol[:, :3], sol[:, 3:]


def fit_router(Z, XX, Xy, yy, n, weight_penalty, gap_penalty):
    """Minimise the squared hedging error over weights and Hull-White coefficients together.

    For any rho the best coefficients have a closed form, so the search only runs over the four
    router parameters. Several starts, because the problem is not convex."""
    hw_error = sse(fit_hull_white(XX, Xy), XX, Xy, yy).sum(1)
    unit = hw_error.sum()                       # plain Hull-White = 1
    G = XX.sum(0)

    def loss(par):
        rho = expit(Z @ par[:3] + par[3])
        quiet, gap = fit_estimators(rho, XX, Xy, gap_penalty)
        theta = quiet + rho[:, None, None] * gap
        value = (sse(theta, XX, Xy, yy).sum() + gap_penalty * np.einsum('si,sij,sj->', gap, G, gap)) / unit
        d_rho = 2 * ((np.einsum('dsij,dsj->dsi', XX, theta) - Xy) * gap).sum((1, 2)) / unit
        d_score = d_rho * rho * (1 - rho)
        grad = np.append(Z.T @ d_score + 2 * weight_penalty * par[:3], d_score.sum())
        return value + weight_penalty * par[:3] @ par[:3], grad

    starts = [[1, 0, 0, -1], [0, 1, 0, -1], [0, 0, 1, -1], [1, 1, 1, -2],
              [1, -1, 0, 0], [1, 0, -1, 0], [0, 1, -1, 0]]
    # -6 < bias < 6: beyond that one of the two estimators is never used
    best = min((minimize(loss, x0, jac=True, method='L-BFGS-B', bounds=[(None, None)] * 3 + [(-6, 6)],
                          options={'ftol': 1e-11, 'gtol': 1e-7, 'maxiter': 500})
                for x0 in starts), key=lambda r: r.fun)
    par = best.x
    quiet, gap = fit_estimators(expit(Z @ par[:3] + par[3]), XX, Xy, gap_penalty)
    turbulent = quiet + gap
    rho, size = expit(Z @ par[:3] + par[3]), n.sum(1)
    error_t = (rho * hw_error).sum() / (rho * size).sum()
    error_q = ((1 - rho) * hw_error).sum() / ((1 - rho) * size).sum()
    if error_t < error_q:                       # assumption 4: naming only
        par, quiet, turbulent = -par, turbulent, quiet
    return par, quiet, turbulent


def predict(par, quiet, turbulent, Z):
    rho = expit(Z @ par[:3] + par[3])
    return rho, quiet + rho[:, None, None] * (turbulent - quiet)


def standardise(values, train):
    return (values - np.median(values[train], 0)) / values[train].std(0, ddof=1)


# ---------------------------------------------------------------- rolling window
def run_month(args):
    """Choose the penalties inside the training window, refit, forecast the test month.

    With `fixed` penalties the choice is skipped."""
    data, month, fixed = args
    table, XX, Xy, yy, n = data
    raw_signals = table[list(SIGNALS)].to_numpy()

    def window(first, last):
        """Days from month `first` to the month before `last`, with the outcome known before `last`."""
        return ((table.month >= first) & (table.month < last) & (table.outcome < last.start_time)).to_numpy()

    split = month - VALIDATION_MONTHS
    inner, train = window(month - TRAIN_MONTHS, split), window(month - TRAIN_MONTHS, month)
    valid = train & (table.month >= split).to_numpy()
    test = (table.month == month).to_numpy()
    assert table.outcome[inner].max() < table.index[valid].min()
    assert table.outcome[train].max() < table.index[test].min()

    Z = standardise(raw_signals, inner)
    scores = {}
    for penalties in [fixed] if fixed else itertools.product(WEIGHT_PENALTY, GAP_PENALTY):
        fit = fit_router(Z[inner], XX[inner], Xy[inner], yy[inner], n[inner], *penalties)
        scores[penalties] = sse(predict(*fit, Z[valid])[1], XX[valid], Xy[valid], yy[valid]).sum()
    penalties = min(scores, key=scores.get)

    Z = standardise(raw_signals, train)
    par, quiet, turbulent = fit_router(Z[train], XX[train], Xy[train], yy[train], n[train], *penalties)
    hw = fit_hull_white(XX[train], Xy[train])
    rho, theta = predict(par, quiet, turbulent, Z[test])

    daily = pd.DataFrame({'rho': rho}, index=table.index[test])
    errors = {'bs': yy[test], 'hw': sse(hw, XX[test], Xy[test], yy[test]),
              'router': sse(theta, XX[test], Xy[test], yy[test])}
    for i, cp in enumerate(SIDES):
        daily[f'n_{cp}'] = n[test, i]
        for name, e in errors.items():
            daily[f'sse_{name}_{cp}'] = e[:, i]

    s = np.linalg.norm(par[:3])
    rho_train = expit(Z[train] @ par[:3] + par[3])
    in_sample = 1 - (sse(predict(par, quiet, turbulent, Z[train])[1], XX[train], Xy[train], yy[train]).sum()
                     / sse(hw, XX[train], Xy[train], yy[train]).sum())
    row = {'test_month': str(month), 'n_train_days': int(train.sum()),
           'weight_penalty': penalties[0], 'gap_penalty': penalties[1],
           **{f'w_{k}': v / s for k, v in zip(SIGNALS, par)}, 's': s, 'tau': -par[3] / s,
           **{f'sw_{k}': v for k, v in zip(SIGNALS, par)}, 'bias': par[3],
           'rho_train_mean': rho_train.mean(), 'rho_train_range': np.ptp(np.quantile(rho_train, [.05, .95])),
           'gain_vs_hw_train': in_sample}
    for name, theta_side in (('Q', quiet), ('T', turbulent), ('HW', hw)):
        for i, cp in enumerate(SIDES):
            row |= {f'{k}_{name}_{cp}': v for k, v in zip('abc', theta_side[i])}
    return daily, row


def walk_forward(data, pool, fixed=None):
    months = pd.period_range(data[0].month.max() - TEST_MONTHS + 1, periods=TEST_MONTHS, freq='M')
    results = list(pool.map(run_month, [(data, m, fixed) for m in months], chunksize=4))
    return pd.concat([d for d, _ in results]).rename_axis('date'), pd.DataFrame([r for _, r in results])


# ---------------------------------------------------------------- hedging tables
def total_sse(daily, model, sides=SIDES):
    return sum(daily[f'sse_{model}_{cp}'] for cp in sides)


def t_stat(x, lags=5):
    """Mean of a daily series over its Newey-West standard error (Diebold-Mariano test)."""
    x = np.asarray(x)
    e = x - x.mean()
    lrv = e @ e + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) for k in range(1, lags + 1))
    return x.mean() * len(x) / np.sqrt(lrv)


def hedging_table(daily):
    """RMSE of the three models. Also without the single most influential day, and by year."""
    diff = total_sse(daily, 'hw') - total_sse(daily, 'router')
    worst = diff.abs().idxmax()
    samples = {'all': daily, f'without {worst:%Y-%m-%d}': daily.drop(worst),
               **{str(y): d for y, d in daily.groupby(daily.index.year)}}
    rows = []
    for (name, d), (side, sides) in itertools.product(
            samples.items(), [('Call', 'C'), ('Put', 'P'), ('Both', 'CP')]):
        e = {m: total_sse(d, m, sides) for m in ('bs', 'hw', 'router')}
        n = sum(d[f'n_{cp}'].sum() for cp in sides)
        rows.append({'sample': name, 'side': side, 'n_options': int(n), 'n_days': len(d),
                     **{f'rmse_{m}': np.sqrt(v.sum() / n) for m, v in e.items()},
                     'gain_router_vs_bs': 1 - e['router'].sum() / e['bs'].sum(),
                     'gain_router_vs_hw': 1 - e['router'].sum() / e['hw'].sum(),
                     't_stat_vs_hw': t_stat(e['hw'] - e['router'])})
    return pd.DataFrame(rows), worst


def penalty_table(data, pool):
    """Same walk-forward with the penalties fixed: does the result depend on how they are chosen?"""
    rows = []
    for fixed in itertools.product(WEIGHT_PENALTY, GAP_PENALTY):
        table, _ = hedging_table(walk_forward(data, pool, fixed)[0])
        both = table[table.side == 'Both'].iloc[:2]
        rows.append({'weight_penalty': fixed[0], 'gap_penalty': fixed[1],
                     'gain_vs_hw': both.gain_router_vs_hw.iloc[0],
                     'gain_vs_hw_without_worst_day': both.gain_router_vs_hw.iloc[1]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- rho as a classifier of tomorrow
def classifier_table(daily, table, signals):
    """Does rho of day t predict the regime of day t+1, compared with 'tomorrow = today'?

    vix      : the VIX rule of regime_detection.py is on at t+1
    majority : at least two of its three rules are on at t+1
    error    : the plain Hull-White error made from t to t+1 is in the top 20% of the test
               period (for 'today': the error made from t-1 to t)
    Precision and recall call a day turbulent when rho > 0.5."""
    flags = regimes(signals)
    hw = np.sqrt(total_sse(daily, 'hw') / (daily.n_C + daily.n_P))
    big = hw > hw.quantile(0.8)
    tomorrow = table.outcome.loc[daily.index]
    level = {'vix': flags.vix, 'majority': flags.sum(axis=1) >= 2}
    today = {k: v.reindex(daily.index) for k, v in level.items()} | {'error': big.shift(1)}
    target = {k: v.reindex(tomorrow).set_axis(daily.index) for k, v in level.items()} | {'error': big}
    rows = []
    for label in target:
        ok = target[label].notna() & today[label].notna()
        y, now = target[label][ok].astype(bool), today[label][ok].astype(bool)
        rho = daily.rho[ok]
        for name, score, call in (('router', rho, rho > 0.5), ('tomorrow = today', now, now)):
            hit, switch = (call & y).sum(), y != now
            rows.append({'label': label, 'predictor': name, 'days': len(y), 'turbulent_days': y.mean(),
                         'auc': roc_auc_score(y, score.astype(float)),
                         'precision': hit / call.sum(), 'recall': hit / y.sum(),
                         'called_turbulent': call.mean(), 'switch_days': int(switch.sum()),
                         'switch_days_right': (call == y)[switch].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- checks
def check_optimum(data):
    """The search uses a hand-written gradient: moving away from its solution must not help."""
    table, XX, Xy, yy, n = data
    train = (table.month < table.month.min() + TRAIN_MONTHS).to_numpy()
    Z = standardise(table[list(SIGNALS)].to_numpy(), train)[train]
    args = (Z, XX[train], Xy[train], yy[train], n[train], 1e-3, 1e-2)

    def value(fit):
        par, quiet, turbulent = fit
        theta = predict(*fit, Z)[1]
        gap = turbulent - quiet
        return ((sse(theta, *args[1:4]).sum() + 1e-2 * np.einsum('si,sij,sj->', gap, args[1].sum(0), gap))
                / sse(fit_hull_white(*args[1:3]), *args[1:4]).sum() + 1e-3 * par[:3] @ par[:3])

    best = value(fit_router(*args))
    par = fit_router(*args)[0]
    for step in np.vstack([np.eye(4), -np.eye(4)]) * 0.05:
        rho = expit(Z @ (par + step)[:3] + (par + step)[3])
        quiet, gap = fit_estimators(rho, XX[train], Xy[train], 1e-2)
        assert value((par + step, quiet, quiet + gap)) >= best - 1e-9


def check_recovery(data):
    """Simulate errors from a known router on the real options: training must find it again."""
    table, XX, _, _, n = data
    train = (table.month < table.month.min() + TRAIN_MONTHS).to_numpy()
    Z, XX, n = standardise(table[list(SIGNALS)].to_numpy(), train)[train], XX[train], n[train]
    true = np.array([1.5, 2.0, -1.0, -1.0])
    quiet, turbulent = np.array([[-500., 0, 0], [-500, 0, 0]]), np.array([[-4000., 0, 0], [-4000, 0, 0]])
    rho, theta = predict(true, quiet, turbulent, Z)
    rng = np.random.default_rng(0)
    size, axes = np.linalg.eigh(XX)              # X'e for independent errors e of 5 bp
    noise = 5 * np.einsum('dsij,dsj->dsi', axes, np.sqrt(size.clip(0)) * rng.normal(size=theta.shape))
    Xy = np.einsum('dsij,dsj->dsi', XX, theta) + noise
    yy = np.einsum('dsi,dsij,dsj->ds', theta, XX, theta) + 2 * (theta * noise).sum(-1) + 25 * n
    par, *_ = fit = fit_router(Z, XX, Xy, yy, n, 1e-6, 1e-6)
    found = predict(*fit, Z)[0]
    assert max(np.corrcoef(found, rho)[0, 1], np.corrcoef(1 - found, rho)[0, 1]) > 0.99
    par = par if par @ true > 0 else -par
    assert np.abs(par / true - 1).max() < 0.2, par


def check_no_look_ahead(raw, pairs, data, month=pd.Period('2018-02')):
    """Scramble everything not yet known at the start of the test month: the fit must not change."""
    rng = np.random.default_rng(0)
    raw, pairs = raw.copy(), pairs.copy()
    future = (pd.to_datetime(raw.QUOTE_DATE) >= month.start_time).to_numpy()
    for col in ['VIX', 'SPY_LOG_RET']:
        raw.loc[future, col] = rng.permutation(raw.loc[future, col].to_numpy())
    late = (pairs.DATE1 >= month.start_time).to_numpy()
    pairs.loc[late, 'eps_bs'] = rng.normal(size=late.sum())
    unknown = pd.to_datetime(raw.QUOTE_DATE) >= pairs[pairs.DATE1 >= month.start_time].QUOTE_DATE.min()
    raw.loc[unknown, 'IV_DELTA'] = rng.normal(size=unknown.sum())
    fake = daily_moments(raw, pairs)
    (true_daily, true_row), (fake_daily, fake_row) = (run_month((d, month, None)) for d in (data, fake))
    assert true_row == fake_row
    assert not np.allclose(true_daily.sse_bs_C, fake_daily.sse_bs_C)    # the scramble did something


# ---------------------------------------------------------------- charts
def header(fig, title, subtitle, top=0.90):
    fig.get_layout_engine().set(rect=(0, 0, 1, top), h_pad=0.08, w_pad=0.08)
    fig.text(0.012, 0.965, title, fontsize=14, fontweight='bold')
    fig.text(0.012, 0.932, subtitle, fontsize=10, color=INK2)


def year_axis(ax, index):
    ax.set_xlim(index[0], index[-1])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))


def plot_rho_and_error(daily, worst, path):
    fig, axes = plt.subplots(3, 1, figsize=(13, 9.5), sharex=True, layout='constrained')
    header(fig, 'Router weight and hedging error',
           'Out of sample, calls and puts together. The weight is known at the close, before the error is made.')
    n = daily.n_C + daily.n_P
    axes[0].plot(daily.index, daily.rho, color=ORANGE, lw=1)
    axes[0].set(title='Router weight ρ (0 = quiet estimator, 1 = turbulent estimator)', ylabel='ρ', ylim=(-.03, 1.03))
    axes[1].plot(daily.index, np.sqrt(total_sse(daily, 'hw') / n), color=BLUE, lw=1)
    axes[1].set(title='Error of plain Hull-White', ylabel='Daily RMSE (bp of S)')
    axes[1].set_ylim(bottom=0)
    diff = (total_sse(daily, 'hw') - total_sse(daily, 'router')) / total_sse(daily, 'hw').sum() * 100
    axes[2].axhline(0, color=INK2, lw=1)
    axes[2].plot(daily.index, diff.cumsum(), color=AQUA, lw=2)
    axes[2].set(title='Squared error saved by the router, cumulated (above zero: better than Hull-White)',
                ylabel='% of total Hull-White error')
    axes[2].annotate(f'{worst:%d %b %Y}: {diff[worst]:+.1f}'.replace('-', '−'), (worst, diff.cumsum()[worst]),
                     xytext=(-12, 0), textcoords='offset points', ha='right', va='center', fontsize=10, color=INK2)
    for ax in axes:
        ax.grid(axis='x', visible=False)
    year_axis(axes[2], daily.index)
    save(fig, path)


def plot_weights(params, path):
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, sharey=True, layout='constrained')
    header(fig, 'What the router learned, one training per test month',
           'Effect of each signal on the log-odds of the turbulent estimator, per standard deviation (s × weight). '
           'Zero = ignored.')
    x = pd.PeriodIndex(params.test_month, freq='M').to_timestamp()
    for ax, (k, name), color in zip(axes, SIGNALS.items(), (ORANGE, BLUE, AQUA)):
        ax.axhline(0, color=INK2, lw=1)
        ax.bar(x, params[f'sw_{k}'], width=22, color=color, lw=0)
        ax.set(title=name, ylabel='s × weight')
        ax.grid(axis='x', visible=False)
    year_axis(axes[2], x)
    axes[2].set_xlim(x[0] - pd.Timedelta(days=20), x[-1] + pd.Timedelta(days=20))
    save(fig, path)


def plot_rmse(table, worst, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True, layout='constrained')
    header(fig, 'Hedging error of the three models', 'Out of sample, 84 test months. Lower is better.', top=0.87)
    fig.texts[1].set_y(0.915)
    models = {'bs': ('Black-Scholes', GREY), 'hw': ('Hull-White', BLUE), 'router': ('Trained router', ORANGE)}
    for ax, sample in zip(axes, table['sample'].unique()[:2]):
        d = table[table['sample'] == sample].set_index('side').loc[['Call', 'Put']]
        for i, (m, (name, color)) in enumerate(models.items()):
            x = np.arange(2) + (i - 1) * .27
            ax.bar(x, d[f'rmse_{m}'], .25, color=color, label=name)
            for xi, v in zip(x, d[f'rmse_{m}']):
                ax.text(xi, v + .1, f'{v:.2f}', ha='center', va='bottom', fontsize=10)
        ax.set_xticks([0, 1], ['Calls', 'Puts'])
        ax.set_title('All days' if sample == 'all' else f'Without {worst:%d %b %Y}')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('RMSE (bp of S)')
    axes[0].margins(y=.1)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', bbox_to_anchor=(0.995, 0.99), ncols=3)
    save(fig, path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Trained regime router over two Hull-White estimators')
    ap.add_argument('data', nargs='?', default=HERE / 'option_dataset.parquet.gzip')
    ap.add_argument('--out', type=Path, default=HERE / 'router_output')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1), help='parallel processes')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw, pairs = pd.read_parquet(args.data), load_pairs(args.data)
    data = daily_moments(raw, pairs)
    check_optimum(data)
    check_recovery(data)
    check_no_look_ahead(raw, pairs, data)

    with ProcessPoolExecutor(args.jobs) as pool:
        daily, params = walk_forward(data, pool)
        penalties = penalty_table(data, pool)
    table, worst = hedging_table(daily)
    classifier = classifier_table(daily, data[0], daily_signals(raw))

    daily.to_csv(args.out / 'daily.csv')
    params.to_csv(args.out / 'parameters.csv', index=False)
    table.to_csv(args.out / 'hedging_error.csv', index=False)
    classifier.to_csv(args.out / 'classifier.csv', index=False)
    penalties.to_csv(args.out / 'penalty_sensitivity.csv', index=False)
    plot_rho_and_error(daily, worst, args.out / '1_rho_and_error.png')
    plot_weights(params, args.out / '2_weights.png')
    plot_rmse(table, worst, args.out / '3_rmse.png')

    pd.set_option('display.width', 220, 'display.max_columns', 30)
    for t in (table, classifier, penalties):
        print(t.round(3).to_string(index=False), '\n')
    print(params[[f'sw_{k}' for k in SIGNALS] + ['s', 'rho_train_range', 'gain_vs_hw_train']].describe().round(3).to_string())
    print(f'Checks passed. Tables and charts saved in {args.out}')


if __name__ == '__main__':
    main()
