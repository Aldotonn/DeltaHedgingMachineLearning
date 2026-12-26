"""
Task 2 additions: a classifier trained to predict turbulent days, and the vol-of-vol-only router.

A. Classifier. Label of day t: is the signal of day t+1 above the 80th percentile of the training
   window? Two labels, as the brief allows: vol-of-vol and VIX. A logistic regression uses nine
   daily market signals known at the close of t. Rivals:
     tomorrow = today   the label of day t itself
     today's level      today's value of the signal, used as a score (one variable, no training)
   Also scored on the days whose current state is calm: can it see a switch coming?

B. Router of the brief: rho(v; tau, s) = 1 / (1 + exp(-s (v - tau))), blending a quiet and a
   turbulent Hull-White hedge. tau (a percentile of v) and s (per standard deviation of v) are
   chosen on the last 20% of the training days. Rival: one Hull-White with the same penalty.

36 months of training, next month as test, 84 times. No test data in thresholds, scaling or tuning.

Usage: python regime_classifier_logistic.py [path_to_parquet] [--out DIR]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score

from extended_features import FIRST_TEST, return_features, rolling_split
from scoring import score
from structural_models import SIDES, SPECIAL_DAY, design, load_sample, split_validation
from task1_preprocessing import DATA, HERE, TEST_MONTHS, TRAIN_MONTHS, load_panel

PERCENTILE = 0.80
LABELS = {'vol-of-vol': 'vov', 'VIX': 'vix'}
SIGNALS = ['vov', 'vix', 'ret', 'abs_ret', 'rv', 'downside', 'skew', 'd_vix', 'd_vov']
TAUS, SHARPNESS = [0.5, 0.7, 0.8, 0.9], [1, 3, 10]
GAP_PENALTY = [0.01, 0.1, 1]                    # shrinks the turbulent estimator towards the quiet one
RIDGE = 0.01
_data = {}


# ---------------------------------------------------------------- A. classifier
def daily_signals(panel):
    g = panel.groupby('QUOTE_DATE')
    d = pd.DataFrame({'vov': g.VOL_OF_VOL.first(), 'vix': g.VIX.first(), 'ret': g.SPY_LOG_RET.first()})
    d['abs_ret'] = d.ret.abs()
    d['rv'] = d.ret.rolling(21, min_periods=10).std()
    d[['downside', 'skew']] = return_features(panel)
    d['d_vix'], d['d_vov'] = d.vix.diff(), d.vov.diff()
    return d.dropna()


def classify(d, signal):
    """Out-of-sample probabilities and rivals, one row per test day."""
    out = []
    month = d.index.to_period('M')
    following = d[signal].shift(-1)             # the signal of t+1
    known = pd.Series(d.index, index=d.index).shift(-1)
    for m in pd.period_range(FIRST_TEST, periods=TEST_MONTHS, freq='M'):
        train = (month >= m - TRAIN_MONTHS) & (month < m) & (known < m.start_time).to_numpy()
        test = (month == m) & following.notna().to_numpy()
        a, b = d[train], d[test]
        limit = a[signal].quantile(PERCENTILE)
        centre, scale = a[SIGNALS].median(), a[SIGNALS].std()
        model = LogisticRegression(C=0.1, max_iter=1000).fit(((a[SIGNALS] - centre) / scale).to_numpy(),
                                                            following[train] > limit)
        out.append(pd.DataFrame({
            'month': str(m), 'turbulent_tomorrow': following[test] > limit, 'turbulent_today': b[signal] > limit,
            'level': b[signal] / limit,
            'probability': model.predict_proba(((b[SIGNALS] - centre) / scale).to_numpy())[:, 1]}, index=b.index))
    return pd.concat(out)


def classifier_table(pred, label):
    y, today = pred.turbulent_tomorrow, pred.turbulent_today
    rows = []
    for name, p, call in [('Logistic regression', pred.probability, pred.probability > 0.5),
                          ('Tomorrow = today', today.astype(float), today),
                          ("Today's level", pred.level, today)]:
        r = dict(label=label, predictor=name, days=len(y), turbulent_share=y.mean(), auc=roc_auc_score(y, p),
                 precision=precision_score(y, call), recall=recall_score(y, call), wrong_days=int((call != y).sum()))
        r['brier'] = brier_score_loss(y, p) if name != "Today's level" else np.nan
        calm = ~today
        r['switches_up'] = int(y[calm].sum())
        r['auc_switch_up'] = roc_auc_score(y[calm], p[calm])
        rows.append(r)
    return rows


# ---------------------------------------------------------------- B. router
def moments(X, y, day):
    """X'X, X'y, y'y per day: all that least squares needs, since rho is constant within a day."""
    days, start = np.unique(day, return_index=True)
    add = lambda v: np.add.reduceat(v, start, axis=0)
    return days, add(X[:, :, None] * X[:, None, :]), add(X * y[:, None]), add(y**2)


def fit(XX, Xy, rho, gap):
    """Coefficients of [quiet, turbulent - quiet]; rho = 0 everywhere gives one ridge Hull-White."""
    basis = np.column_stack([np.ones_like(rho), rho])
    A = np.einsum('di,dj,dkl->ikjl', basis, basis, XX).reshape(6, 6)
    b = np.einsum('di,dk->ik', basis, Xy).ravel()
    level = np.diag(XX.sum(0))
    A += np.diag(np.concatenate([RIDGE * level, gap * level]))
    return np.linalg.solve(A, b).reshape(2, 3)


def day_sse(beta, rho, XX, Xy, yy):
    c = beta[0] + rho[:, None] * beta[1]
    return yy - 2 * (c * Xy).sum(1) + np.einsum('di,dij,dj->d', c, XX, c)


def route(v, centre, tau, s):
    return 1 / (1 + np.exp(np.clip(-s * (v - tau) / centre, -50, 50)))


def run_router(side):
    d = _data['sample']
    d = d[d.cp == side]
    daily, params = [], []
    for month, train, test in rolling_split(d):
        v = train.groupby('QUOTE_DATE').VOL_OF_VOL.first().to_numpy()
        vt = test.groupby('QUOTE_DATE').VOL_OF_VOL.first().to_numpy()
        days, *M = moments(*design(train, 'hedge'), train.QUOTE_DATE.to_numpy())
        test_days, *Mt = moments(*design(test, 'hedge'), test.QUOTE_DATE.to_numpy())
        late = np.arange(len(days)) >= int(len(days) * 0.8)
        early_v = v[~late]                      # tuning sees the first 80% only, for tau and scale too
        best = min(((day_sse(fit(M[0][~late], M[1][~late], r[~late], gap), r[late], *(x[late] for x in M)).sum(), q, s, gap)
                    for q in TAUS for s in SHARPNESS
                    for r in [route(v, early_v.std(), np.quantile(early_v, q), s)] for gap in GAP_PENALTY))
        _, q, s, gap = best
        tau, scale = np.quantile(v, q), v.std()
        zero, zero_t = np.zeros(len(v)), np.zeros(len(vt))
        rho, rho_t = route(v, scale, tau, s), route(vt, scale, tau, s)
        literal = 1 / (1 + np.exp(-10 * (vt - 0.005)))      # tau and sharpness of the brief's snippet
        daily.append(pd.DataFrame({
            'No model': Mt[2],
            'Hull-White': day_sse(fit(M[0], M[1], zero, 1), zero_t, *Mt),
            'Vol-of-vol router': day_sse(fit(M[0], M[1], rho, gap), rho_t, *Mt),
            'rho': rho_t, 'rho_brief': literal}, index=pd.DatetimeIndex(test_days)))
        params.append(dict(side=SIDES[side], test_month=str(month), tau_percentile=q, tau=tau, s=s, gap_penalty=gap))
    return side, pd.concat(daily), pd.DataFrame(params)


def t_stat(x, lags=5):
    e = x - x.mean()
    var = e @ e + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) for k in range(1, lags + 1))
    return x.sum() / np.sqrt(var)


def router_table(results):
    rows = []
    for side, daily, _ in results:
        for sample, x in (('all days', daily), ('without 24 Dec 2018', daily.drop(SPECIAL_DAY, errors='ignore'))):
            sse = x[['No model', 'Hull-White', 'Vol-of-vol router']].groupby(x.index.to_period('M')).sum()
            t = t_stat((x['Hull-White'] - x['Vol-of-vol router']).to_numpy())
            for m in ('Hull-White', 'Vol-of-vol router'):
                rows.append(dict(side=SIDES[side], sample=sample, model=m, benchmark='Black-Scholes')
                            | score(sse[m], sse['No model']).to_dict())
            rows.append(dict(side=SIDES[side], sample=sample, model='Vol-of-vol router', benchmark='Hull-White')
                        | score(sse['Vol-of-vol router'], sse['Hull-White']).to_dict() | dict(t_stat=t))
    return pd.DataFrame(rows)


def check_router(sample):
    """The day-moment shortcut must equal a row-by-row least squares; the future must not matter."""
    d = sample[(sample.cp == 'P') & sample.YM.between(pd.Period('2016-01'), pd.Period('2016-06'))]
    X, y = design(d, 'hedge')
    _, XX, Xy, yy = moments(X, y, d.QUOTE_DATE.to_numpy())
    v = d.groupby('QUOTE_DATE').VOL_OF_VOL.first()
    rho = route(v.to_numpy(), v.std(), v.median(), 3)
    beta = fit(XX, Xy, rho, 0.1)
    row_rho = d.QUOTE_DATE.map(pd.Series(rho, index=v.index)).to_numpy()
    c = beta[0] + row_rho[:, None] * beta[1]
    assert np.isclose(((y - (X * c).sum(1))**2).sum(), day_sse(beta, rho, XX, Xy, yy).sum(), rtol=1e-8)


def check_classifier(d, signal, pred, cutoff='2016-06-24'):
    """Scramble the signals after the cutoff: probabilities up to it must not change."""
    fake = d.copy()
    future = fake.index > cutoff
    fake.loc[future] = np.random.default_rng(0).permutation(fake.loc[future].to_numpy())
    pd.testing.assert_series_equal(pred.probability.loc[:cutoff], classify(fake, signal).probability.loc[:cutoff])


def main():
    ap = argparse.ArgumentParser(description='Turbulent-day classifier and vol-of-vol router')
    ap.add_argument('data', nargs='?', default=DATA)
    ap.add_argument('--out', type=Path, default=HERE / 'classifier_logistic_output')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    signals = daily_signals(load_panel(args.data))
    rows = []
    for label, signal in LABELS.items():
        pred = classify(signals, signal)
        check_classifier(signals, signal, pred)
        pred.to_csv(args.out / f'daily_{signal}.csv', index_label='date')
        rows += classifier_table(pred, label)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / 'classifier.csv', index=False)
    print(table.round(3).to_string(index=False))

    _data['sample'] = load_sample(args.data)
    check_router(_data['sample'])
    with Pool(2) as pool:
        results = pool.map(run_router, SIDES)
    gains = router_table(results)
    gains.to_csv(args.out / 'router_gains.csv', index=False)
    pd.concat([r[2] for r in results]).to_csv(args.out / 'router_parameters.csv', index=False)
    print(gains.round(4).to_string(index=False))
    rho = results[0][1]
    print('rho, tuned: %.3f to %.3f; with the brief\'s tau and sharpness: %.4f to %.4f'
          % (rho.rho.min(), rho.rho.max(), rho.rho_brief.min(), rho.rho_brief.max()))
    print(pd.concat([r[2] for r in results]).groupby('side')[['tau_percentile', 's', 'gap_penalty']].agg(lambda x: x.value_counts().to_dict()).to_string())


if __name__ == '__main__':
    main()
