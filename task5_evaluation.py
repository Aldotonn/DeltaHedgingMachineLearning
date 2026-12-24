"""
Task 5, evaluation: does the joint network hedge better, in calm and in turbulent months?

Reads task5_output/predictions.parquet, written by task5_joint_network.py. All out of sample.

Gain over a benchmark, from the squared hedging errors (SSE) of the 84 test months:
    Gain_mean = average over months of 1 - SSE_model / SSE_benchmark       every month counts the same
    Gain_HW   = 1 - (sum of SSE_model) / (sum of SSE_benchmark)            months with big errors count more
Turbulent month: at least half of its days are turbulent under the VIX rule of regime_detection.py,
which uses past data only.

Usage: python task5_evaluation.py [path_to_parquet] [--out DIR]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hw_forecast import AQUA, BLUE, GREY, INK2, ORANGE, SIDES, save
from regime_detection import METHODS, daily_signals, regimes
from scoring import score
from structural_models import SPECIAL_DAY
from regime_router import header, t_stat, year_axis

HERE = Path(__file__).resolve().parent
BP = 1e4                                        # errors in basis points of S
MODELS = {'bs': 'Black-Scholes', 'hw': 'Hull-White', 'half': 'Half Hull-White', 'constant': 'Constant gate',
          'joint': 'Joint network', 'coupled': 'Coupled network', 'hedge_only': 'Hedge only',
          'no_gate': 'Coupled, no gate', 'joint_0.1': 'Joint, lambda 0.1', 'joint_10': 'Joint, lambda 10'}
SAMPLES = {'Calls': 'C', 'Puts': 'P', 'Both': 'CP'}


# ---------------------------------------------------------------- data
def load(out, raw):
    f = pd.read_parquet(out / 'predictions.parquet')
    f['month'] = f.QUOTE_DATE.dt.to_period('M')
    flags = regimes(daily_signals(raw))
    share = flags.groupby(flags.index.to_period('M')).mean().loc[f.month.min():f.month.max()]
    for name in MODELS:
        f[f'eps_{name}'] = f[f'eps_{name}'].astype('float64') * BP
    return f, share


def daily_sse(f):
    """Squared error and number of options per day and side: enough for every gain below."""
    cols = {f'eps_{m}': m for m in MODELS}
    sq = (f[list(cols)]**2).rename(columns=cols).assign(n=1)
    return sq.groupby([f.cp.rename('cp'), f.QUOTE_DATE.rename('day')], observed=True).sum()


def pick(daily, sides):
    return daily.loc[list(sides)].groupby('day').sum()


# ---------------------------------------------------------------- hedging tables
def gain_rows(d, model, benchmark):
    m = d.groupby(d.index.to_period('M'))[[model, benchmark]].sum()
    monthly = 1 - m[model] / m[benchmark]
    return {**score(m[model], m[benchmark]).drop('months'), 'gain_median': monthly.median(), 'worst_month': monthly.min(),
            't_stat': t_stat(d[benchmark] - d[model])}


def gain_table(daily, turbulent):
    rows = []
    for side, sides in SAMPLES.items():
        d = pick(daily, sides)
        on = pd.Series(d.index.to_period('M'), index=d.index).map(turbulent).astype(bool)
        for sample, s in {'all': d, 'calm': d[~on], 'turbulent': d[on],
                          'all without 24 Dec 2018': d.drop(SPECIAL_DAY)}.items():
            for bench in ('bs', 'hw'):
                for model in MODELS:
                    if model != bench:
                        rows.append({'side': side, 'months': sample, 'n_months': s.index.to_period('M').nunique(),
                                     'benchmark': MODELS[bench], 'model': MODELS[model],
                                     'rmse': np.sqrt(s[model].sum() / s.n.sum()),
                                     'rmse_benchmark': np.sqrt(s[bench].sum() / s.n.sum()),
                                     **gain_rows(s, model, bench)})
    return pd.DataFrame(rows)


def pairwise_table(daily):
    """Squared error saved by the first model over the second, with all days and without the one that counts most."""
    pairs = [('joint', 'hw'), ('joint', 'half'), ('joint', 'constant'), ('joint', 'hedge_only'),
             ('coupled', 'hw'), ('coupled', 'joint'), ('coupled', 'no_gate')]
    rows = []
    for (a, b), (side, sides) in ((x, y) for x in pairs for y in SAMPLES.items()):
        d = pick(daily, sides)
        diff = d[b] - d[a]
        worst = diff.abs().idxmax()
        rest = d.drop(worst)
        rows.append({'model': MODELS[a], 'against': MODELS[b], 'side': side,
                     'sse_saved': diff.sum() / d[b].sum(), 't_stat': t_stat(diff),
                     'main_day': worst.date(), 'saved_without_it': 1 - rest[a].sum() / rest[b].sum(),
                     't_stat_without_it': t_stat(diff.drop(worst))})
    return pd.DataFrame(rows)


def regime_rule_table(daily, share):
    """Gains of the joint network when turbulent months are defined in other ways."""
    rows, d = [], pick(daily, 'CP')
    month = pd.Series(d.index.to_period('M'), index=d.index)
    for (signal, info), level in ((x, y) for x in METHODS.items() for y in (0.25, 0.5, 0.75)):
        on = month.map(share[signal] >= level).astype(bool)
        for name, s in {'calm': d[~on], 'turbulent': d[on]}.items():
            rows.append({'signal': info[0], 'min_share_of_days': level, 'months': name,
                         'n_months': s.index.to_period('M').nunique(),
                         **{f'{m}_{k}': gain_rows(s, m, 'bs')[k] for m in ('hw', 'joint', 'coupled')
                            for k in ('Gain_mean', 'Gain_HW')}})
    return pd.DataFrame(rows)


def tail_table(f, turbulent):
    """Tail of the hedging error, in bp of S.

    es_99       : mean of the largest 1% of |error| over options
    worst_days  : RMSE on the 5% of days with the largest error (each model has its own)
    short_es_95 : mean loss on the worst 5% of days of a book short one of each quoted option,
                  hedged with the model (the option gains more than the hedge)"""
    on = f.month.map(turbulent).astype(bool)
    rows = []
    for (side, sides), (sample, mask) in ((x, y) for x in SAMPLES.items()
                                          for y in {'all': on | True, 'calm': ~on, 'turbulent': on}.items()):
        d = f[mask & f.cp.isin(list(sides))]
        for model, name in MODELS.items():
            e = d[f'eps_{model}'].to_numpy()
            size, g = np.abs(e), pd.Series(e).groupby(d.QUOTE_DATE.to_numpy())
            mse, book = pd.Series(e**2).groupby(d.QUOTE_DATE.to_numpy()).mean(), g.mean()
            rows.append({'side': side, 'months': sample, 'model': name,
                         'es_99': size[size >= np.quantile(size, .99)].mean(),
                         'worst_days': np.sqrt(mse[mse >= mse.quantile(.95)].mean()),
                         'short_es_95': book[book >= book.quantile(.95)].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- vol and gate tables
def vol_table(f, turbulent):
    """Forecasts of the change in IV, in vol points. Gains are against 'IV does not change'.

    'X only' is a forecast. 'X and dS' is conditional on the SPY move of the same day."""
    forecast = {'iv_last': 'Last IV change, one coefficient', 'iv_joint': 'Joint network', 'iv_vol_only': 'Vol only', 'iv_joint_0.1': 'Joint, lambda 0.1',
             'iv_joint_10': 'Joint, lambda 10'}
    given_ds = {'iv_hw': 'Hull-White', 'iv_coupled': 'Coupled network', 'iv_no_gate': 'Coupled, no gate'}
    on = f.month.map(turbulent).astype(bool)
    rows = []
    for (side, sides), (sample, mask) in ((x, y) for x in SAMPLES.items()
                                          for y in {'all': on | True, 'calm': ~on, 'turbulent': on}.items()):
        d = f[mask & f.cp.isin(list(sides))]
        y = d.IV_DELTA.astype('float64') * 100
        for col, name in (forecast | given_ds).items():
            e = y - d[col].astype('float64') * 100
            gain = (y**2 - e**2).groupby(d.QUOTE_DATE.to_numpy()).sum()
            m = pd.DataFrame({'e': e**2, 'y': y**2}).groupby(d.month.to_numpy()).sum()
            rows.append({'side': side, 'months': sample, 'uses': 'X and dS' if col in given_ds else 'X only',
                         'model': name, 'rmse': np.sqrt((e**2).mean()),
                         'rmse_no_change': np.sqrt((y**2).mean()), **score(m.e, m.y).drop('months'),
                         't_stat': t_stat(gain)})
    return pd.DataFrame(rows)


def gate_table(f, turbulent):
    regime = f.month.map(turbulent).map({True: 'turbulent', False: 'calm'})
    gates = [c for c in f if c.startswith('gate_') and c not in ('gate_vol_only', 'gate_no_gate')]
    g = f.groupby([f.cp.map(SIDES).rename('side'), regime.rename('months')])[gates].agg(['mean', 'std'])
    g.columns = [f'{MODELS[a[5:]]}, {b}' for a, b in g.columns]
    return g.reset_index()


def seed_table(out):
    """Total squared error of each seed alone: how much depends on the random start."""
    log = pd.read_csv(out / 'training_log.csv')
    log = log[log.model != 'vol_only']
    t = log.groupby(['model', 'side', 'seed']).agg(sse=('sse', 'sum'), mean_epochs=('epochs', 'mean')).reset_index()
    t['sse'] *= BP**2
    return t


# ---------------------------------------------------------------- charts
def pct(v):
    return f'{v:.1%}'.replace('-', '−')


def shade(ax, turbulent):
    for m in turbulent[turbulent].index:
        ax.axvspan(m.start_time, m.end_time, color=GREY, alpha=.22, lw=0)


def plot_gains(gains, path):
    shown = ['Hull-White', 'Half Hull-White', 'Joint network', 'Coupled network']
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.8), sharey=True, layout='constrained')
    header(fig, 'Squared hedging error saved compared with Black-Scholes',
           'Out of sample, calls and puts together. Gain_mean: every month counts the same. '
           'Gain_HW: months with big errors count more.', top=0.87)
    fig.texts[1].set_y(0.905)
    t = gains[(gains.side == 'Both') & (gains.benchmark == 'Black-Scholes')]
    for ax, sample in zip(axes, ('all', 'calm', 'turbulent')):
        d = t[t.months == sample].set_index('model').loc[shown]
        for i, (k, color) in enumerate({'Gain_mean': ORANGE, 'Gain_HW': BLUE}.items()):
            x = np.arange(len(shown)) + (i - .5) * .4
            ax.bar(x, d[k], .37, color=color, label=k)
            for xi, v in zip(x, d[k]):
                ax.annotate(pct(v), (xi, v), xytext=(0, 3 if v >= 0 else -3), textcoords='offset points',
                            ha='center', va='bottom' if v >= 0 else 'top', fontsize=9)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(len(shown)), [s.replace(' ', '\n', 1) for s in shown])
        ax.set_title(f'{sample.capitalize()} months ({d.n_months.iloc[0]})')
        ax.grid(axis='x', visible=False)
        ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}'.replace('-', '−'))
        ax.margins(y=.12)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', bbox_to_anchor=(0.995, 0.99), ncols=2)
    save(fig, path)


def plot_saved(daily, turbulent, path):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.2), sharex=True, layout='constrained')
    header(fig, 'Squared error saved compared with Hull-White, cumulated',
           'Above zero: better than Hull-White so far. Grey: turbulent months.')
    for ax, (cp, name) in zip(axes, SIDES.items()):
        d = pick(daily, cp)
        shade(ax, turbulent)
        ax.axhline(0, color=INK2, lw=1)
        for m, color in (('half', GREY), ('joint', BLUE), ('coupled', ORANGE)):
            ax.plot(d.index, ((d.hw - d[m]) / d.hw.sum() * 100).cumsum(), color=color, label=MODELS[m])
        ax.set(title=f'{name}s', ylabel='% of total Hull-White error')
        ax.grid(axis='x', visible=False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', bbox_to_anchor=(0.995, 0.985), ncols=3)
    year_axis(axes[1], d.index)
    save(fig, path)


def plot_gate(f, turbulent, path):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.2), sharex=True, sharey=True, layout='constrained')
    header(fig, 'What the gate does', 'Average gate of the day. Grey: turbulent months.')
    for ax, (m, text) in zip(axes, {'joint': 'Joint network: 0 = Black-Scholes, 1 = Hull-White',
                                    'coupled': 'Coupled network: 0 = Hull-White, 1 = hedge of the vol head'}.items()):
        shade(ax, turbulent)
        for (cp, name), color in zip(SIDES.items(), (ORANGE, AQUA)):
            g = f[f.cp == cp].groupby('QUOTE_DATE')[f'gate_{m}'].mean()
            ax.plot(g.index, g, color=color, lw=1.2, label=f'{name}s')
        ax.set(title=text, ylabel='Gate', ylim=(-.02, 1.02))
        ax.grid(axis='x', visible=False)
    axes[0].legend(loc='lower left', ncols=2)
    year_axis(axes[1], g.index)
    save(fig, path)


def plot_gain_by_size(daily, turbulent, path):
    """Why Gain_HW and Gain_mean differ: the gain of each month against how big its errors are."""
    d = pick(daily, 'CP')
    m = d.groupby(d.index.to_period('M')).sum()
    size, on = np.sqrt(m.bs / m.n), turbulent.reindex(m.index)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.8), sharex=True, sharey=True, layout='constrained')
    header(fig, 'Gain of each month against the size of its errors',
           'One dot per test month, calls and puts together. Gain_mean is the plain average of the dots; '
           'Gain_HW gives more weight to the dots on the right.', top=0.87)
    fig.texts[1].set_y(0.905)
    for ax, model in zip(axes, ('hw', 'half', 'joint')):
        gain = 1 - m[model] / m.bs
        ax.axhline(0, color=INK2, lw=1)
        for flag, color, name in ((False, BLUE, 'Calm month'), (True, ORANGE, 'Turbulent month')):
            ax.plot(size[on == flag], gain[on == flag], 'o', color=color, ms=8, mec='white', mew=1, label=name)
        s = score(m[model], m.bs)
        ax.set_title(f'{MODELS[model]}\nGain_mean {pct(s.Gain_mean)}, Gain_HW {pct(s.Gain_HW)}')
        ax.set_xlabel('Black-Scholes RMSE of the month (bp of S)')
        ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}'.replace('-', '−'))
    axes[0].set_ylabel('Gain over Black-Scholes')
    axes[0].legend(loc='lower right')
    save(fig, path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Evaluation of the joint network')
    ap.add_argument('data', nargs='?', default=HERE / 'option_dataset.parquet.gzip')
    ap.add_argument('--out', type=Path, default=HERE / 'task5_output')
    args = ap.parse_args()

    f, share = load(args.out, pd.read_parquet(args.data))
    turbulent = share.vix >= 0.5
    daily = daily_sse(f)
    tables = {'gains': gain_table(daily, turbulent), 'pairwise': pairwise_table(daily),
              'tail': tail_table(f, turbulent), 'vol_forecast': vol_table(f, turbulent),
              'gate': gate_table(f, turbulent), 'regime_rules': regime_rule_table(daily, share),
              'seeds': seed_table(args.out)}
    for name, t in tables.items():
        t.to_csv(args.out / f'{name}.csv', index=False)
    plot_gains(tables['gains'], args.out / '1_gains.png')
    plot_saved(daily, turbulent, args.out / '2_error_saved.png')
    plot_gate(f, turbulent, args.out / '3_gate.png')
    plot_gain_by_size(daily, turbulent, args.out / '4_gain_by_month_size.png')

    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 300)
    both = pick(daily, 'CP')
    share_of_error = both.bs.groupby(both.index.to_period('M')).sum()
    share_of_error /= share_of_error.sum()
    print('Turbulent months:', ', '.join(map(str, turbulent[turbulent].index)),
          f'\nThey hold {share_of_error[turbulent].sum():.0%} of the Black-Scholes squared error; '
          f'the 5 largest months hold {share_of_error.nlargest(5).sum():.0%}')
    for name, t in tables.items():
        print(f'\n{name}\n' + t.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
