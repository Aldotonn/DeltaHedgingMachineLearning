"""
Task 4: improve the delta hedge with the Task 3 networks.

The hedge of the brief is  delta = delta_BS + vega * A_d,  where A_d is a change of volatility per unit
of stock move. A forecast of dIV is a change of volatility, so putting it in the place of A_d mixes
units, and dividing it by dS(t) would use a move nobody knows when the hedge is set. The networks here
therefore learn the sensitivity itself,

    dIV(t) = A(X(t-1)) * dS(t),     A(X) = A_d + G(X) * (A_ML(X) - A_d),
    delta  = delta_BS + vega * A(X),

which is known at the close of t-1. G * (A_ML - A_d) is the gated residual of Task 3, written as a
sensitivity. A is scaled as in Hull-White: A = theta(X) / (S * sqrt(T)), theta_HW = a + b*d + c*d^2.

Two ways to train theta, both compared:
    IV      explain dIV(t) given dS(t), then multiply by vega
    hedge   explain the Black-Scholes hedging error (df - delta_BS * dS) / S directly

For the record the formulas we reject are scored too (see `literal_formulas`).

Protocol, networks and penalties as in iv_forecast.py. Sample: structural_models.load_sample.

Usage: python enhanced_hedge.py [path_to_parquet] [--out DIR] [--jobs N] [--seeds N]
Needs _cache/iv_forecasts_ex_ante.parquet from iv_forecast.py for the rejected formulas.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import pandas as pd

from extended_features import FEATURES_EXT
from gated_network import Config, fit, predict, standardise, to_data
from iv_forecast import SIDES, add_r_d, daily_t, vov_weight, window
from scoring import score_table
from structural_models import SMOOTH, choose_penalty, design, load_sample, ridge, split_validation
from task1_preprocessing import DATA, HERE, TEST_MONTHS, TRAIN_MONTHS

BS, HW, HW_SMOOTH = 'Black-Scholes', 'Hull-White', 'Hull-White, ridge + smoothing'
HALF = 'Half of Hull-White'                     # fixed rival: a gate that never learned sits near 0.5
BOUNDED, PLAIN = Config(gate='bounded', residual=True), Config(gate='plain', residual=True)
NETWORKS = {                                    # name -> (training target, network)
    'Gated, trained on IV': ('reaction', BOUNDED),
    'Gated 0-1, trained on IV': ('reaction', PLAIN),
    'Gated, trained on hedge': ('hedge', BOUNDED),
    'Gated, trained on hedge, K=5': ('hedge', Config(gate='bounded', residual=True, batches=5)),
    'Gated 0-1, trained on hedge': ('hedge', PLAIN),
    'Gated, trained on hedge, inputs not clipped': ('hedge', Config(gate='bounded', residual=True, clip=False)),
}
BP = 1e4                                        # hedging errors in basis points of S
SPECIAL_DAY = pd.Timestamp('2018-12-24')        # decides the ranking of the Task 2 router


def theta_hw(d, coef):
    x = d.DELTA.to_numpy()
    return coef[0] + coef[1] * x + coef[2] * x**2


# ---------------------------------------------------------------- one month
def run_month(args):
    """theta of every model for one option type and one test month."""
    d, month, seeds = args
    train, inner, valid, test = window(d, month)
    X, y = design(train, 'hedge')
    late = split_validation(train)
    coef = {'hedge': ridge(X, y, 0), 'reaction': ridge(*design(train, 'reaction'), 0)}
    coef_ridge = ridge(X, y, choose_penalty(X, y, late))
    theta = {BS: np.zeros(len(test)), HW: theta_hw(test, coef['hedge']),
             HALF: theta_hw(test, coef['hedge']) / 2,
             'Hull-White fitted on IV': theta_hw(test, coef['reaction'])}

    # linear state dependence: theta = theta_HW + w.X, ridge penalty from the validation days
    def interactions(rows, ref):
        return standardise(rows, ref, FEATURES_EXT) * rows.base_hedge.to_numpy()[:, None]
    left = y - X @ coef['hedge']
    penalty = choose_penalty(interactions(train, train), left, late)
    w = ridge(interactions(train, train), left, penalty)
    theta['Hull-White + linear state'] = theta[HW] + standardise(test, train, FEATURES_EXT) @ w

    diagnostics = []
    for name, (target, cfg) in NETWORKS.items():
        X_in, y_in = design(inner, target)
        inner_coef = ridge(X_in, y_in, 0)       # the network trains against a structure fitted on the same days
        unit_y, unit_b = y_in.std(), np.sqrt(np.square(X_in[:, 0]).mean())
        tau, spread = inner.VOL_OF_VOL.quantile(0.8), inner.VOL_OF_VOL.std()

        def tensors(rows):
            X_r, y_r = design(rows, target)
            return to_data(standardise(rows, inner, FEATURES_EXT, cfg.clip), (rows.VOL_OF_VOL - tau) / spread, X_r @ inner_coef / unit_y,
                           X_r[:, 0] / unit_b, y_r / unit_y, vov_weight(rows))
        # with basis 1 and struct = theta_HW the network returns theta itself: no move of the test month enters
        ask = to_data(standardise(test, inner, FEATURES_EXT, cfg.clip), (test.VOL_OF_VOL - tau) / spread,
                      theta_hw(test, coef[target]) * unit_b / unit_y, np.ones(len(test)), np.zeros(len(test)), np.ones(len(test)))
        a, b = tensors(inner), tensors(valid)
        runs = [fit(cfg, a, b, seed) for seed in range(seeds)]
        gated, ml, gate = (np.mean(v, 0) for v in zip(*(predict(net, ask) for net, _ in runs)))
        theta[name], theta[f'{name}, gate removed'] = gated * unit_y / unit_b, ml * unit_y / unit_b
        diagnostics.append(dict(model=name, epochs=np.mean([e for _, e in runs]), gate_mean=gate.mean(),
                                gate_p5=np.quantile(gate, .05), gate_p95=np.quantile(gate, .95)))
    key = {'side': SIDES[test.cp.iloc[0]], 'month': str(month)}
    return key, pd.DataFrame(theta, index=test.index), pd.DataFrame(diagnostics).assign(**key), coef_ridge


def walk_forward(d, pool, seeds, months=None):
    months = months if months is not None else pd.period_range(end=d.YM.max(), periods=TEST_MONTHS, freq='M')
    jobs = [(d[(d.cp == cp) & (d.YM >= m - TRAIN_MONTHS) & (d.YM <= m)], m, seeds) for m in months for cp in SIDES]
    results = list(pool.map(run_month, jobs))
    thetas, state = [], {}
    for key, theta, _, coef in results:         # inter-temporal smoothing of a, b, c (eq. 2.7), in calendar order
        side = key['side']
        state[side] = coef if side not in state else SMOOTH * coef + (1 - SMOOTH) * state[side]
        thetas.append(theta.assign(**{HW_SMOOTH: theta_hw(d.loc[theta.index], state[side])}))
    return pd.concat(thetas).sort_index(), pd.concat([r[2] for r in results])


# ---------------------------------------------------------------- hedging errors
def literal_formulas(d, model='Gated residual K=1'):
    """Hedging errors of the brief's formula with the dIV forecast in the place of A_d.

    in dollars     delta_BS + vega * dIV_hat with vega in dollars: the correction grows with the price level
    with S = 1     the same formula after dividing prices by S: another hedge, so the formula has no fixed meaning
    divided by dS  dIV_hat / dS(t) in the place of A_d: right units, but dS(t) is unknown when hedging"""
    path = HERE / '_cache' / 'iv_forecasts_ex_ante.parquet'
    if not path.exists():
        raise SystemExit('Run iv_forecast.py first: the rejected formulas need its forecasts')
    f = pd.read_parquet(path, columns=['QUOTE_DATE', 'option_id', model])
    f = d[['QUOTE_DATE', 'option_id']].merge(f, on=['QUOTE_DATE', 'option_id'], how='left', validate='1:1')[model]
    # Task 3 skips 4 December 2018: SPY has no price on the next date, a day of mourning. No correction there
    assert f[d.QUOTE_DATE.to_numpy() != np.datetime64('2018-12-04')].notna().all()
    f, y = f.fillna(0).to_numpy(), d.eps_bs.to_numpy()
    vega, S, move = d.VEGA.to_numpy(), d.UNDERLYING_LAST.to_numpy(), d.dS_n.to_numpy()
    return {'Brief formula, in dollars': y - vega * f * move,
            'Brief formula, with S = 1': y - vega / S * f * move,
            'Forecast divided by realised dS (look-ahead)': y - vega / S * f}


def score_all(d, errors):
    scores, monthly = [], []
    for sample, days in (('all days', d.QUOTE_DATE.notna()), ('without 24 Dec 2018', d.QUOTE_DATE != SPECIAL_DAY)):
        for cp, side in SIDES.items():
            mask = days & (d.cp == cp)
            sse = errors[mask].pow(2).groupby(d.YM[mask]).sum()
            if sample == 'all days':
                monthly.append(sse.assign(side=side))
            for benchmark in (BS, HW, HALF):
                t = score_table(sse, benchmark)
                t['R_D'] = add_r_d(sse, benchmark)
                t['rmse_bp'] = np.sqrt(errors.loc[mask, t.index].pow(2).mean())
                t['t_stat'] = [daily_t(errors.loc[mask, m].to_numpy(), errors.loc[mask, benchmark].to_numpy(),
                                       d.QUOTE_DATE[mask]) for m in t.index]
                scores.append(t.rename_axis('model').reset_index().assign(side=side, benchmark=benchmark, sample=sample))
    first = ['sample', 'side', 'benchmark', 'model']
    scores = pd.concat(scores)
    return scores[first + [c for c in scores if c not in first]], pd.concat(monthly).rename_axis('month').reset_index()


def check_no_look_ahead(d, pool, month='2016-03'):
    """The hedge ratios of a month must not move when everything that happens during it is scrambled."""
    month, rng = pd.Period(month), np.random.default_rng(0)
    fake, later = d.copy(), (d.TARGET_DATE >= pd.Period(month).start_time).to_numpy()
    outcomes = ['dS_n', 'eps_bs', 'base_reaction', 'base_hedge', 'y_reaction', 'y_hedge', 'IV_DELTA']
    for c in outcomes:
        fake.loc[later, c] = rng.permutation(fake.loc[later, c].to_numpy())
    a, b = (walk_forward(x, pool, 1, [month])[0] for x in (d, fake))
    pd.testing.assert_frame_equal(a, b)


def main():
    ap = argparse.ArgumentParser(description='Task 4: enhanced delta hedge')
    ap.add_argument('data', nargs='?', default=DATA)
    ap.add_argument('--out', type=Path, default=HERE / 'enhanced_hedge_output')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    d = load_sample(args.data)
    with ProcessPoolExecutor(args.jobs) as pool:
        check_no_look_ahead(d, pool)
        print('Look-ahead check passed', flush=True)
        theta, diagnostics = walk_forward(d, pool, args.seeds)
    theta.to_parquet(HERE / '_cache' / 'hedge_theta.parquet')
    d = d.loc[theta.index]
    # the move of the day enters only here, when the hedge fixed the day before is scored
    errors = pd.DataFrame({m: d.eps_bs - theta[m] * d.base_hedge for m in theta} | literal_formulas(d)) * BP
    scores, monthly = score_all(d, errors)
    scores.to_csv(args.out / 'scores.csv', index=False)
    monthly.to_csv(args.out / 'monthly_sse.csv', index=False)
    diagnostics.to_csv(args.out / 'network_diagnostics.csv', index=False)
    errors.groupby([d.QUOTE_DATE, d.cp]).agg(lambda e: (e**2).sum()).round(4).to_csv(args.out / 'daily_sse.csv')

    pd.set_option('display.width', 240)
    percent = ['Gain_mean', 'Gain_HW', 'positive_rate', 'negative_rate', 'negative_avg']
    for key, t in scores.groupby(['sample', 'side', 'benchmark'], sort=False):
        t = t.set_index('model')[percent + ['R_D', 'rmse_bp', 't_stat']]
        t[percent] *= 100
        print('\n' + ' | '.join(key) + '  (%)\n' + t.round(2).to_string())


if __name__ == '__main__':
    main()
