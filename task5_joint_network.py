"""
Task 5: one network trained at the same time on the hedging error and on the change in implied vol.

    trunk  h     = T(X)                             two ReLU layers of 32, shared by the two heads
    head 1 vol   = Linear(h)                        change in IV from t to t+1
    head 2 gate  = sigmoid(Linear(h))               between 0 and 1
    hedge  delta = d_struct + gate * (d_mv - d_struct)
    loss         = MSE(hedging error) + LAMBDA * Huber(change in IV)

Hedging error of one option, as in hw_baseline.py:  (df - delta*dS) / S.
Both parts of the loss are divided by the size of their target in training, so that LAMBDA = 1
gives them the same weight.

TWO VERSIONS
 joint   : the network of the brief. d_struct = Black-Scholes delta, d_mv = Hull-White delta
           (Task 4: d_mv = d_BS + vega * A_d). The gate says how much of the Hull-White correction
           to use. X is known at t and dS is not, so the vol head is a true forecast.
           The vol head acts on the hedge only through the shared trunk.
 coupled : the vol head also builds the hedge. It gives r(X), the reaction of IV to the move of SPY,
               change in IV = (dS/S) / sqrt(T) * r(X)            (Hull-White: r = a + b*d + c*d^2)
           so its hedge is d_net = d_BS + (vega/S) / sqrt(T) * r(X). Here d_struct = Hull-White
           delta and d_mv = d_net: the hedge always stays between Hull-White and the network.
           Like Hull-White, its vol head is conditional on dS.
CONTROLS, same trunk and heads
 no_gate    : coupled with the gate fixed at 1  does the gate help? (joint with gate 1 is Hull-White)
 hedge_only : joint with LAMBDA = 0             does the vol task help the hedge?
 vol_only   : joint without the hedging loss    does the hedging task help the vol forecast?
CONTROLS without a network, because an untrained gate is already close to 0.5
 half       : gate = 0.5 for every option       d_BS + 0.5 * (d_HW - d_BS)
 constant   : one gate for all options, the best one on the 7 validation months

PROTOCOL (Task 1): 36 training months, next month as test, 84 times, calls and puts apart. Pairs
whose outcome falls in the test month are dropped. X is the nine features of
extended_features.py (Task 1 plus eq. 6.39), standardised on the training window.
The first 29 months fit the weights, the last 7 (20%) decide when to stop. While training, the
Hull-White a, b, c come from the 29 months, so the 7 months are new for them too; for the test
month they are refitted on all 36. Forecasts are the average of SEEDS trainings.

Usage: python task5_joint_network.py [path_to_parquet] [--out DIR] [--jobs N] [--models a,b]
Writes predictions.parquet (one row per option and day), then run task5_evaluation.py.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')              # one process per month, one thread per process

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from extended_features import FEATURES_EXT as FEATURES, load_extended_panel
from hw_baseline import load_pairs, ols
from task1_preprocessing import DATA

HERE = Path(__file__).resolve().parent
TRAIN_MONTHS, TEST_MONTHS, VALIDATION_MONTHS = 36, 84, 7
SEEDS = 3
# learning rate chosen on the first window only (2010 to 2012), before any test month
EPOCHS, PATIENCE, BATCH, LEARNING_RATE, WEIGHT_DECAY = 40, 5, 1024, 3e-4, 1e-4
HUBER = 1.35                                    # in units of the target's std (Bloch-Jafarov, 2.3)

# name -> (network, weight of the hedging loss, LAMBDA)
MODELS = {
    'joint': ('joint', 1, 1),
    'coupled': ('coupled', 1, 1),
    'no_gate': ('no_gate', 1, 1),
    'hedge_only': ('joint', 1, 0),
    'vol_only': ('joint', 0, 1),
    'joint_0.1': ('joint', 1, 0.1),             # sensitivity to LAMBDA, not used to choose it
    'joint_10': ('joint', 1, 10),
}


# ---------------------------------------------------------------- data
def load_data(path=DATA):
    """One-day pairs of hw_baseline.py with the nine features of extended_features.py."""
    panel = load_extended_panel(path)
    new = [c for c in FEATURES if c not in ('SPY_LOG_RET', 'DTE', 'VIX')]
    p = load_pairs(path)
    p['option_id'] = p.option_id.astype(str)
    p = p.merge(panel[['QUOTE_DATE', 'option_id'] + new], on=['QUOTE_DATE', 'option_id'], validate='1:1')
    p['base_iv'] = p.dS_n / np.sqrt(p['T'])     # Hull-White regressor for the change in IV
    p['lever'] = p.VEGA / p.UNDERLYING_LAST / np.sqrt(p['T'])
    return p.sort_values(['QUOTE_DATE', 'option_id']).reset_index(drop=True)


def windows(p, month):
    """Fit, validation, full training window and test month, with no outcome beyond each border."""
    split = month - VALIDATION_MONTHS
    in_window = (p.YM >= month - TRAIN_MONTHS) & (p.YM < month) & (p.YM1 < month)
    fit, valid = in_window & (p.YM < split) & (p.YM1 < split), in_window & (p.YM >= split)
    out = p[fit], p[valid], p[in_window], p[p.YM == month]
    assert out[0].DATE1.max() < out[1].QUOTE_DATE.min()
    assert out[2].DATE1.max() < out[3].QUOTE_DATE.min()
    return out


def parabola(d):
    return np.column_stack([np.ones(len(d)), d.DELTA, d.DELTA**2])


def fit_hull_white(d):
    """a, b, c for the hedging error (eq. 6) and for the change in IV."""
    X = parabola(d)
    return (ols(X * d[['x0']].to_numpy(), d.eps_bs.to_numpy())[0],
            ols(X * d[['base_iv']].to_numpy(), d.IV_DELTA.to_numpy())[0])


def tensors(d, hw, centre, scale):
    cols = {'d_bs': d.DELTA, 'd_hw': d.DELTA + d.lever * (parabola(d) @ hw[0]), 'lever': d.lever,
            'dS': d.dS_n, 'base_iv': d.base_iv, 'eps_bs': d.eps_bs, 'iv': d.IV_DELTA}
    out = {k: torch.tensor(v.to_numpy('float32')) for k, v in cols.items()}
    out['X'] = torch.tensor(((d[FEATURES] - centre) / scale).to_numpy('float32'))
    return out


# ---------------------------------------------------------------- networks
class JointMultiTaskHedgingNetwork(nn.Module):
    """The network of the brief (its `forward` is printed outside the class, by mistake)."""

    def __init__(self, input_dim):
        super().__init__()
        self.shared_trunk = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.vol_head = nn.Linear(32, 1)
        self.gate_head = nn.Sequential(nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x, delta_struct, delta_mv):
        h = self.shared_trunk(x)
        vol_pred, gate = self.vol_head(h).squeeze(-1), self.gate_head(h).squeeze(-1)
        return delta_struct + gate * (delta_mv - delta_struct), vol_pred, gate


class CoupledNetwork(JointMultiTaskHedgingNetwork):
    """Same parameters, but the vol head is the reaction r(X) and also builds the hedge."""

    def forward(self, x, delta_bs, delta_hw, lever):
        h = self.shared_trunk(x)
        reaction, gate = self.vol_head(h).squeeze(-1), self.gate_head(h).squeeze(-1)
        delta_net = delta_bs + lever * reaction
        return delta_hw + gate * (delta_net - delta_hw), reaction, gate


class UngatedNetwork(CoupledNetwork):
    """The hedge of the vol head, with nothing to hold it near Hull-White."""

    def forward(self, x, delta_bs, delta_hw, lever):
        reaction = self.vol_head(self.shared_trunk(x)).squeeze(-1)
        return delta_bs + lever * reaction, reaction, torch.ones_like(reaction)


NETWORKS = {'joint': JointMultiTaskHedgingNetwork, 'coupled': CoupledNetwork, 'no_gate': UngatedNetwork}


def outputs(net, d, vol_scale):
    """(hedge ratio, change in IV, gate). The joint vol head works in units of vol_scale."""
    if isinstance(net, CoupledNetwork):
        delta, reaction, gate = net(d['X'], d['d_bs'], d['d_hw'], d['lever'])
        return delta, reaction * d['base_iv'], gate
    delta, vol, gate = net(d['X'], d['d_bs'], d['d_hw'])
    return delta, vol * vol_scale, gate


def joint_loss(net, d, scales, hedge_weight, lam):
    """MSE of the hedging error + LAMBDA * Huber of the change in IV, both in training units."""
    hedge_scale, vol_scale = scales
    delta, vol, _ = outputs(net, d, vol_scale)
    error = d['eps_bs'] - (delta - d['d_bs']) * d['dS']      # (df - delta*dS) / S
    hedge = ((error / hedge_scale)**2).mean()
    huber = nn.functional.huber_loss(vol / vol_scale, d['iv'] / vol_scale, delta=HUBER)
    return hedge_weight * hedge + lam * huber


def train_network(kind, fit, valid, scales, hedge_weight, lam, seed):
    """Adam with early stopping: keeps the weights of the best epoch on the validation months."""
    torch.manual_seed(seed)
    net = NETWORKS[kind](fit['X'].shape[1])
    optimiser = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best, best_epoch, best_weights = np.inf, 0, None
    for epoch in range(EPOCHS):
        order = torch.randperm(len(fit['X']))
        shuffled = {k: v[order] for k, v in fit.items()}
        for i in range(0, len(order), BATCH):
            optimiser.zero_grad()
            joint_loss(net, {k: v[i:i + BATCH] for k, v in shuffled.items()}, scales, hedge_weight, lam).backward()
            optimiser.step()
        with torch.no_grad():
            value = joint_loss(net, valid, scales, hedge_weight, lam).item()
        if value < best:
            best, best_epoch = value, epoch
            best_weights = {k: v.clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    net.load_state_dict(best_weights)
    return net, best_epoch + 1, best


def constant_gate(d):
    """The single gate between Black-Scholes and Hull-White with the lowest squared error on d."""
    correction = (d['d_hw'] - d['d_bs']) * d['dS']
    return float(((correction @ d['eps_bs']) / (correction @ correction)).clip(0, 1))


# ---------------------------------------------------------------- rolling window
def run_month(p, month, models=tuple(MODELS), seeds=SEEDS):
    """Train every model on the window of one test month and one side; forecast that month."""
    fit, valid, train, test = windows(p, month)
    centre, scale = train[FEATURES].median(), train[FEATURES].std()
    hw_fit, hw = fit_hull_white(fit), fit_hull_white(train)
    fit, valid = (tensors(d, hw_fit, centre, scale) for d in (fit, valid))
    scales = fit['eps_bs'].square().mean().sqrt().item(), fit['iv'].std().item()

    out = test[['QUOTE_DATE', 'option_id', 'cp', 'DELTA', 'dS_n', 'eps_bs', 'IV_DELTA']].copy()
    x = tensors(test, hw, centre, scale)
    out['eps_hw'] = out.eps_bs - (x['d_hw'] - x['d_bs']).numpy() * out.dS_n
    out['eps_half'] = (out.eps_bs + out.eps_hw) / 2
    out['gate_constant'] = constant_gate(valid)
    out['eps_constant'] = out.eps_bs + out.gate_constant * (out.eps_hw - out.eps_bs)
    # one coefficient: today's IV change times a constant (IV partly reverses the next day)
    last = train.IV_DELTA_LAST.to_numpy()
    out['iv_last'] = test.IV_DELTA_LAST * (last @ train.IV_DELTA.to_numpy() / (last @ last))
    out['iv_hw'] = test.base_iv * (parabola(test) @ hw[1])
    log = []
    for name in models:
        kind, hedge_weight, lam = MODELS[name]
        runs = []
        for seed in range(seeds):
            net, epochs, loss = train_network(kind, fit, valid, scales, hedge_weight, lam, seed)
            with torch.no_grad():
                runs.append([v.numpy() for v in outputs(net, x, scales[1])])
            log.append({'model': name, 'side': p.cp.iloc[0], 'test_month': str(month), 'seed': seed,
                        'epochs': epochs, 'validation_loss': loss,
                        'sse': ((out.eps_bs - (runs[-1][0] - test.DELTA) * out.dS_n)**2).sum()})
        delta, vol, gate = (np.mean(v, 0) for v in zip(*runs))
        out[f'eps_{name}'] = out.eps_bs - (delta - test.DELTA) * out.dS_n
        out[f'iv_{name}'], out[f'gate_{name}'] = vol, gate
    return out, log


def _start(path):
    global DATASET
    torch.set_num_threads(1)
    data = load_data(path)
    DATASET = {cp: d for cp, d in data.groupby('cp')}


def _job(args):
    cp, month, models = args
    return run_month(DATASET[cp], month, models)


# ---------------------------------------------------------------- checks
def check_network():
    """The gate at 0 and 1 gives back the two hedges, and the hedge never leaves their interval."""
    torch.manual_seed(0)
    x, bs, hw, lever = torch.randn(500, len(FEATURES)), torch.rand(500), torch.rand(500), torch.rand(500)
    for net, args in ((JointMultiTaskHedgingNetwork(x.shape[1]), (x, bs, hw)), (CoupledNetwork(x.shape[1]), (x, bs, hw, lever))):
        delta, vol, gate = net(*args)
        low, high = (bs, hw) if len(args) == 3 else (hw, bs + lever * vol)
        assert ((gate >= 0) & (gate <= 1)).all()
        assert (delta >= torch.minimum(low, high) - 1e-6).all() and (delta <= torch.maximum(low, high) + 1e-6).all()
        with torch.no_grad():
            net.gate_head[0].weight.zero_()
            for bias, target in ((-50., low), (50., high)):
                net.gate_head[0].bias.fill_(bias)
                assert torch.allclose(net(*args)[0], target, atol=1e-5)


def check_no_look_ahead(path, month=pd.Period('2018-02')):
    """Scramble every outcome known only in the test month: gates and forecasts must not change."""
    p = load_data(path)
    p = p[(p.cp == 'C') & (p.YM <= month)].copy()
    fake, late = p.copy(), (p.DATE1 >= month.start_time).to_numpy()
    rng = np.random.default_rng(0)
    for col in ('eps_bs', 'IV_DELTA'):
        fake.loc[late, col] = rng.normal(size=late.sum())
    a, b = (run_month(d, month, ('joint', 'coupled'), seeds=1)[0] for d in (p, fake))
    known = ['gate_joint', 'iv_joint', 'gate_coupled', 'iv_coupled', 'iv_hw', 'iv_last']
    pd.testing.assert_frame_equal(a[known], b[known])
    assert not np.allclose(a.eps_joint, b.eps_joint)         # the scramble did something


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Joint network for the hedge and the change in implied vol')
    ap.add_argument('data', nargs='?', default=DATA)
    ap.add_argument('--out', type=Path, default=HERE / 'task5_output')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1), help='parallel processes')
    ap.add_argument('--models', default=','.join(MODELS), help='comma-separated subset')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    check_network()
    check_no_look_ahead(args.data)
    print('Checks passed', flush=True)

    months = pd.period_range('2013-01', periods=TEST_MONTHS, freq='M')
    jobs = [(cp, m, tuple(args.models.split(','))) for m in months for cp in 'CP']
    parts, logs = [], []
    with ProcessPoolExecutor(args.jobs, initializer=_start, initargs=(args.data,)) as pool:
        for i, (part, log) in enumerate(pool.map(_job, jobs), 1):
            parts.append(part)
            logs += log
            if i % 14 == 0:
                print(f'{i} of {len(jobs)} trainings done', flush=True)
    predictions = pd.concat(parts, ignore_index=True)
    floats = predictions.select_dtypes('float').columns
    predictions[floats] = predictions[floats].astype('float32')
    predictions.to_parquet(args.out / 'predictions.parquet', compression='zstd')
    pd.DataFrame(logs).to_csv(args.out / 'training_log.csv', index=False)
    print(f'{len(predictions):,} forecasts saved in {args.out}')


if __name__ == '__main__':
    main()
