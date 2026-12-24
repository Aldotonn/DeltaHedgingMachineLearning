"""
Networks of Tasks 3 and 4: shared trunk, quiet / turbulent heads, router and bounded gate.

    trunk     h     = T(X)                                 ELU layers, Kaiming uniform start
    experts   M_Q   = w_Q.h + b_Q,   M_T = w_T.h + b_T     (one head only for the single network)
    router    rho   = sigmoid(w_R.h + b_R)                 'network' router, eq. 4.31
              rho   = sigmoid(S * (v - tau))               'vov' router, eq. 4.32, nothing to learn
    ML part   F     = (1 - rho) * M_Q + rho * M_T
    ML model  ml    = struct + F * basis   (residual=True, section 3.5)   or   F * basis
    gate      G     = sigmoid(A),  A = w_G.h + b_G         'plain', anywhere in (0, 1)
              G     = sigmoid(a + (b-a) * sigmoid(w_G.h + b_G)),  a=-0.1, b=1.4   'bounded', eq. 6.43-6.44
    output    y_hat = struct + G * (ml - struct)           always between struct and ml (Theorem 3.1)

`basis` is 1 when the network forecasts dIV directly (Task 3). In Task 4 the network outputs a
sensitivity, so basis carries the move of the underlying.

Loss: Huber, weighted by 1 / vol-of-vol (eq. 6.42 and 6.45). With a gate, the ML model also gets its
own Huber loss. Without it only the product G * F would be trained, and `ml` would not be a forecast.
"""
import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

GATE_A, GATE_B = -0.1, 1.4                      # eq. 6.43: the bounded gate lives in (0.475, 0.802)
VOV_SHARPNESS = 4.0                             # per standard deviation of vol-of-vol
MAX_EPOCHS, PATIENCE, LEARNING_RATE, WEIGHT_DECAY = 200, 20, 3e-3, 1e-4


@dataclass(frozen=True)
class Config:
    layers: int = 5
    width: int = 32
    experts: int = 2                            # 1 = single network, 2 = quiet / turbulent
    router: str = 'network'                     # 'network' or 'vov'
    gate: str | None = None                     # None, 'plain' or 'bounded'
    residual: bool = False                      # ML part is added to the structural forecast
    ml_loss: bool = True                        # with a gate, also train ml as a forecast of its own
    batches: int = 1                            # K of the paper: K=1 is full batch
    clip: bool = True                           # hold inputs inside the range seen in training


def standardise(d, ref, features, clip=True):
    """(X - median) / std of the training rows `ref`. With `clip`, values beyond the training range are
    set to its edge: an ELU network is linear outside the data and can extrapolate without limit."""
    X, seen = d[features], ref[features]
    if clip:
        X = X.clip(seen.min(), seen.max(), axis=1)
    return ((X - seen.median()) / seen.std()).to_numpy()


@dataclass
class Data:
    """Tensors of one sample; every array has one entry per option-day."""
    X: torch.Tensor
    vov: torch.Tensor                           # (v - tau) / std of the training window
    struct: torch.Tensor
    basis: torch.Tensor
    y: torch.Tensor
    w: torch.Tensor                             # sums to 1 over the sample

    def __getitem__(self, i):
        return Data(*(getattr(self, k)[i] for k in ('X', 'vov', 'struct', 'basis', 'y', 'w')))


def to_data(X, vov, struct, basis, y, weight):
    weight = np.asarray(weight, float)
    return Data(*(torch.tensor(np.array(a), dtype=torch.float32)
                  for a in (X, vov, struct, basis, y, weight / weight.sum())))


class GatedNetwork(nn.Module):
    def __init__(self, n_features, cfg):
        super().__init__()
        self.cfg = cfg
        sizes = [n_features] + [cfg.width] * cfg.layers
        blocks = []
        for i, j in zip(sizes[:-1], sizes[1:]):
            linear = nn.Linear(i, j)
            nn.init.kaiming_uniform_(linear.weight, nonlinearity='relu')
            nn.init.zeros_(linear.bias)
            blocks += [linear, nn.ELU()]
        self.trunk = nn.Sequential(*blocks)
        self.heads = nn.Linear(cfg.width, cfg.experts)
        nn.init.normal_(self.heads.weight, std=1e-2)    # start close to "no ML adjustment"
        nn.init.zeros_(self.heads.bias)
        self.route = nn.Linear(cfg.width, 1) if cfg.experts == 2 and cfg.router == 'network' else None
        self.gate = nn.Linear(cfg.width, 1) if cfg.gate else None

    def forward(self, d):
        h = self.trunk(d.X)
        m = self.heads(h)
        if self.cfg.experts == 2:
            rho = torch.sigmoid(self.route(h)[:, 0] if self.route is not None else VOV_SHARPNESS * d.vov)
            f = (1 - rho) * m[:, 0] + rho * m[:, 1]
        else:
            f = m[:, 0]
        ml = f * d.basis + (d.struct if self.cfg.residual else 0)
        if self.gate is None:
            return ml, ml, torch.ones_like(ml)
        a = self.gate(h)[:, 0]
        if self.cfg.gate == 'bounded':
            a = GATE_A + (GATE_B - GATE_A) * torch.sigmoid(a)
        g = torch.sigmoid(a)
        return d.struct + g * (ml - d.struct), ml, g

    def loss(self, d):
        out, ml, _ = self(d)
        huber = nn.functional.huber_loss
        value = (d.w * huber(out, d.y, reduction='none')).sum()
        if self.gate is not None and self.cfg.ml_loss:
            value = value + (d.w * huber(ml, d.y, reduction='none')).sum()
        return value / d.w.sum()


def fit(cfg, train, valid, seed=0):
    """Adam, early stopping on the validation loss, best weights restored. Returns (network, best epoch)."""
    torch.manual_seed(seed)
    net = GatedNetwork(train.X.shape[1], cfg)
    optimiser = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=PATIENCE // 3)
    best, best_epoch, best_state = np.inf, 0, copy.deepcopy(net.state_dict())
    for epoch in range(1, MAX_EPOCHS + 1):
        order = torch.randperm(len(train.y)) if cfg.batches > 1 else None
        for k in range(cfg.batches):
            batch = train if order is None else train[order[k::cfg.batches]]
            optimiser.zero_grad()
            net.loss(batch).backward()
            optimiser.step()
        with torch.no_grad():
            value = net.loss(valid).item()
        schedule.step(value)
        if value < best - 1e-6:
            best, best_epoch, best_state = value, epoch, copy.deepcopy(net.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break
    net.load_state_dict(best_state)
    return net, best_epoch


@torch.no_grad()
def predict(net, d):
    """(gated forecast, ML forecast, gate) as numpy arrays."""
    return tuple(a.numpy().astype(float) for a in net(d))
