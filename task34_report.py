"""
Charts of Tasks 3 and 4, and the gain by bid-ask spread. Trains nothing.

Run after iv_forecast.py and enhanced_hedge.py: python task34_report.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from extended_features import load_extended_panel
from hw_forecast import BLUE, INK2, ORANGE, save
from task1_preprocessing import HERE, TARGET

IV_OUT, HEDGE_OUT = HERE / 'iv_forecast_output', HERE / 'enhanced_hedge_output'
SIDES = ('Call', 'Put')


def head(fig, title, subtitle):
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.88), w_pad=0.1, h_pad=0.1)
    fig.text(0.012, 0.955, title, fontsize=14, fontweight='bold')
    fig.text(0.012, 0.912, subtitle, fontsize=10, color=INK2)


def plot_gains(scores, order, title, subtitle, path):
    """One row per model, Gain_mean and Gain_HW as two dots, calls and puts side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 1.9 + 0.42 * len(order)), sharey=True, sharex=True, layout='constrained')
    head(fig, title, subtitle)
    y = np.arange(len(order))[::-1]
    for ax, side in zip(axes, SIDES):
        s = scores[scores.side == side].set_index('model').loc[order, ['Gain_mean', 'Gain_HW']] * 100
        ax.axvline(0, color=INK2, lw=1)
        ax.hlines(y, s.Gain_mean, s.Gain_HW, color='#d0d0d0', lw=2, zorder=1)
        ax.scatter(s.Gain_mean, y, s=70, color=BLUE, ec='white', lw=1.5, zorder=3, label='Average monthly gain (Gain_mean)')
        ax.scatter(s.Gain_HW, y, s=70, color=ORANGE, marker='D', ec='white', lw=1.5, zorder=2, label='Pooled gain (Gain_HW)')
        ax.set_yticks(y, order)
        ax.set_title(f'{side}s')
        ax.set_xlabel('Gain (%)')
        ax.grid(axis='y', visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(0.995, 0.925), ncols=2)
    save(fig, path)


def plot_gate(monthly, name, path):
    """Monthly gain with the gate against the same network without it."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
    head(fig, 'What the gate does to the network it controls',
         'Each dot is a test month; gain in dIV forecast error against Hull-White. Above the line, the gate helped.')
    for ax, side in zip(axes, SIDES):
        m = monthly[monthly.side == side]
        with_gate, without = (100 * (1 - m[c] / m['Hull-White']) for c in (name, f'{name}, gate removed'))
        lim = [min(with_gate.min(), without.min()) - 3, max(with_gate.max(), without.max()) + 3]
        ax.axhline(0, color=INK2, lw=1), ax.axvline(0, color=INK2, lw=1)
        ax.plot(lim, lim, color=INK2, lw=1.5, ls=(0, (6, 4)))
        ax.scatter(without, with_gate, s=64, color=BLUE, ec='white', lw=1.5, zorder=3)
        ax.set(xlim=lim, ylim=lim, xlabel='Monthly gain without the gate (%)', title=f'{side}s')
    axes[0].set_ylabel('Monthly gain with the gate (%)')
    save(fig, path)


def plot_cumulative(daily, models, path):
    """Squared hedging error saved against Hull-White, summed over time."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True, layout='constrained')
    head(fig, 'Where each hedge gains on Hull-White, and where it gives it back',
         'Running total of squared error saved against Hull-White, in % of the Black-Scholes total. Rising = better than Hull-White.')
    for ax, cp, side in zip(axes, 'CP', SIDES):
        d = daily[daily.cp == cp].set_index('QUOTE_DATE')
        ax.axhline(0, color=INK2, lw=1)
        for (model, label), color in zip(models.items(), (BLUE, ORANGE)):
            ax.plot(d.index, 100 * (d['Hull-White'] - d[model]).cumsum() / d['Black-Scholes'].sum(), color=color, label=label)
        ax.set_title(f'{side}s')
    axes[0].set_ylabel('% of Black-Scholes squared error')
    axes[0].legend(loc='upper left')
    save(fig, path)


def gain_by_spread():
    """Is the forecast only quote noise? Then it should work best where quotes are widest."""
    f = pd.read_parquet(HERE / '_cache' / 'iv_forecasts_ex_ante.parquet')
    f = f.merge(load_extended_panel()[['QUOTE_DATE', 'option_id', 'BidAskSpread']], on=['QUOTE_DATE', 'option_id'])
    f['spread'] = pd.qcut(f.BidAskSpread, 3, labels=['tight', 'middle', 'wide'])
    models = ['Previous change', 'Huber ridge', 'Soft-MoE K=1', 'Gated residual K=1']
    rows = []
    for (cp, spread), g in f.groupby(['cp', 'spread'], observed=True):
        total = (g[TARGET]**2).sum()
        rows.append({'cp': cp, 'spread': spread, 'mean_spread': g.BidAskSpread.mean(), 'rows': len(g),
                     **{m: 1 - ((g[TARGET] - g[m])**2).sum() / total for m in models}})
    return pd.DataFrame(rows)


def main():
    s = pd.read_csv(IV_OUT / 'scores.csv')
    columns = ['side', 'model', 'Gain_mean', 'Gain_HW']
    for info, title in (('ex_ante', 'Forecasting the change in implied volatility'),
                        ('conditional', 'Explaining what is left once the move of SPY is given')):
        t = s[(s['info'] == info) & (s.benchmark == 'Hull-White')][columns]
        order = [m for m in t.model.unique() if m != 'No change' and 'removed' not in m and 'clipped' not in m]
        plot_gains(t, order, title, 'Cut in squared error against Hull-White, 84 test months.', IV_OUT / f'gains_{info}.png')
    monthly = pd.read_csv(IV_OUT / 'monthly_sse.csv')
    plot_gate(monthly[monthly['info'] == 'ex_ante'], 'Gated residual K=1', IV_OUT / 'gate_effect.png')
    gain_by_spread().to_csv(IV_OUT / 'gain_by_spread.csv', index=False)

    s = pd.read_csv(HEDGE_OUT / 'scores.csv')
    t = s[(s['sample'] == 'all days') & (s.benchmark == 'Black-Scholes')][columns]
    order = ['Hull-White', 'Half of Hull-White', 'Hull-White, ridge + smoothing', 'Hull-White + linear state',
             'Gated, trained on hedge', 'Gated 0-1, trained on hedge', 'Gated, trained on hedge, K=5']
    plot_gains(t, order, 'Hedging with a predicted volatility sensitivity',
               'Cut in squared hedging error against the Black-Scholes delta, 84 test months.', HEDGE_OUT / 'gains.png')
    daily = pd.read_csv(HEDGE_OUT / 'daily_sse.csv', parse_dates=['QUOTE_DATE'])
    plot_cumulative(daily, {'Gated, trained on hedge': 'Gated network, trained on hedge', 'Half of Hull-White': 'Half of Hull-White'},
                    HEDGE_OUT / 'cumulative_vs_hw.png')


if __name__ == '__main__':
    main()
