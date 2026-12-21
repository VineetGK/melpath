"""Survival models. Each takes training rows and returns a function that scores new rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from lifelines import CoxPHFitter

PENALTY = 0.1
CLINICAL = ["age_at_sampling", "male", "stage_ord", "log_breslow", "ulcerated",
            "metastatic_sample", "log_days_dx_to_sample"]


class RidgeCox:
    """Cox model with median imputation, missing flags and scaling, all learned on training rows."""

    def __init__(self, penalty: float = PENALTY):
        self.penalty = penalty

    def _prepare(self, x: pd.DataFrame) -> pd.DataFrame:
        z = x.fillna(self.median)
        for c in self.flags:
            z[f"{c}_missing"] = x[c].isna().astype(float)
        return ((z[self.cols] - self.mean) / self.sd) if hasattr(self, "cols") else z

    def fit(self, x: pd.DataFrame, time, event):
        self.median, self.flags = x.median(), [c for c in x if x[c].isna().any()]
        z = self._prepare(x)
        cols = [c for c in z if z[c].std() > 1e-8]
        self.mean, self.sd, self.cols = z[cols].mean(), z[cols].std(), cols
        d = self._prepare(x).assign(_t=np.asarray(time), _e=np.asarray(event))
        self.cox = CoxPHFitter(penalizer=self.penalty).fit(d, "_t", "_e")
        return self

    def risk(self, x: pd.DataFrame) -> np.ndarray:
        """Linear predictor (log relative hazard)."""
        return self.cox.predict_log_partial_hazard(self._prepare(x)).to_numpy()

    def survival(self, x: pd.DataFrame, day: float) -> np.ndarray:
        return self.cox.predict_survival_function(self._prepare(x), times=[day]).to_numpy()[0]


def cox_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Negative Breslow partial log-likelihood per event; tied times share one risk set."""
    order = torch.argsort(time, descending=True)
    r, t, e = risk[order], time[order], event[order]
    cum = torch.logcumsumexp(r, 0)
    last = torch.searchsorted(-t, -t, right=True) - 1
    return -((r - cum[last]) * e).sum() / e.sum().clamp(min=1)


class AttentionMIL(torch.nn.Module):
    """Gated attention pooling over patches (Ilse et al., 2018), then a linear risk."""

    def __init__(self, dim: int, hidden: int = 64, drop: float = 0.5):
        super().__init__()
        self.embed = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(dim, hidden),
                                         torch.nn.ReLU(), torch.nn.Dropout(drop))
        self.v, self.u = torch.nn.Linear(hidden, 32), torch.nn.Linear(hidden, 32)
        self.w = torch.nn.Linear(32, 1)
        self.out = torch.nn.Linear(hidden, 1)

    def forward(self, x, mask):
        h = self.embed(x)
        a = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1)
        a = a.masked_fill(~mask, float("-inf")).softmax(-1)
        return self.out((a.unsqueeze(-1) * h).sum(1)).squeeze(-1), a


class SlideMIL:
    """AttentionMIL averaged over seeds. Fixed epochs: no early stopping on held-out patients."""

    def __init__(self, epochs: int = 40, seeds: int = 3, lr: float = 5e-4, wd: float = 1e-2):
        self.epochs, self.seeds, self.lr, self.wd = epochs, seeds, lr, wd

    def fit(self, bags, mask, time, event):
        dev = bags.device
        t = torch.as_tensor(np.asarray(time), dtype=torch.float32, device=dev)
        e = torch.as_tensor(np.asarray(event), dtype=torch.float32, device=dev)
        m = mask.unsqueeze(-1)
        n = m.sum()
        self.mean = (bags * m).sum((0, 1)) / n
        self.sd = ((((bags - self.mean) ** 2) * m).sum((0, 1)) / n).sqrt().clamp(min=1e-3)
        x = (bags - self.mean) / self.sd
        self.nets = []
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            net = AttentionMIL(bags.shape[-1]).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            for _ in range(self.epochs):
                net.train()
                perm = torch.randperm(len(x), device=dev)
                for b in perm.chunk(max(1, len(x) // 96)):  # large batches: Cox needs risk sets
                    opt.zero_grad()
                    cox_loss(net(x[b], mask[b])[0], t[b], e[b]).backward()
                    opt.step()
            self.nets.append(net.eval())
        with torch.inference_mode():
            r = torch.stack([net(x, mask)[0] for net in self.nets])
            self.loc, self.scale = r.mean(1, keepdim=True), r.std(1, keepdim=True).clamp(min=1e-6)
        return self

    @torch.inference_mode()
    def risk(self, bags, mask) -> np.ndarray:
        x = (bags - self.mean) / self.sd
        r = torch.stack([net(x, mask)[0] for net in self.nets])
        return ((r - self.loc) / self.scale).mean(0).cpu().numpy()

    @torch.inference_mode()
    def attention(self, bags, mask) -> np.ndarray:
        x = (bags - self.mean) / self.sd
        return torch.stack([net(x, mask)[1] for net in self.nets]).mean(0).cpu().numpy()


class MeanSlideCox:
    """Simple slide baseline: average patch features, principal components, ridge Cox."""

    def __init__(self, k: int = 16):
        self.k = k

    def fit(self, mean_features: np.ndarray, time, event):
        self.mu, self.sd = mean_features.mean(0), mean_features.std(0) + 1e-6
        z = (mean_features - self.mu) / self.sd  # already centred, so the SVD gives the components
        self.axes = np.linalg.svd(z, full_matrices=False)[2][: self.k]
        self.cox = RidgeCox().fit(self._x(mean_features), time, event)
        return self

    def _x(self, f):
        return pd.DataFrame((f - self.mu) / self.sd @ self.axes.T).add_prefix("pc")

    def risk(self, f):
        return self.cox.risk(self._x(f))
