"""Three small PyTorch GNNs. No PyG or precomputed distance labels.

edges is [2,E] containing each undirected pair once. K=beta*J is [B,E],
observations are [B,N] with zero meaning hidden. Outputs are logits for +1.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn


def reduce_sum(values, dst, n):
    shape = list(values.shape)
    shape[1] = n
    return values.new_zeros(shape).index_add_(1, dst, values)


def directed(edges, K):
    i, j = edges
    return torch.cat((i, j)), torch.cat((j, i)), torch.cat((K, K), 1)


class OddUpdate(nn.Module):
    """Odd spin channel, gated by even structural features."""

    def __init__(self, width):
        super().__init__()
        self.mix = nn.Linear(width * 2 + 1, width, bias=False)
        self.gate = nn.Linear(4, width)

    def forward(self, x, m, obs, context):
        return torch.tanh(self.mix(torch.cat((x, m, obs[..., None]), -1))) * torch.sigmoid(
            self.gate(context)
        )


class SpinGNN(nn.Module):
    def __init__(self, width=24, steps=12, shared=True):
        super().__init__()
        self.steps, self.shared = steps, shared
        self.encoder = nn.Linear(1, width, bias=False)
        self.layers = nn.ModuleList(OddUpdate(width) for _ in range(1 if shared else steps))
        self.out = nn.Linear(width, 1, bias=False)

    def forward(self, edges, K, obs, steps=None):
        n = obs.shape[1]
        src, dst, k = directed(edges, K)
        w = k.tanh()
        degree = reduce_sum((k != 0).to(k.dtype), dst, n)
        strength = reduce_sum(w.abs(), dst, n)
        fixed = reduce_sum(obs.abs().index_select(1, src) * w.abs(), dst, n)
        context = torch.stack((degree * 0.25, strength * 0.5, obs.abs(), fixed * 0.5), -1)
        x0 = self.encoder(obs[..., None])
        x = x0
        for step in range((steps or self.steps) if self.shared else self.steps):
            messages = x.index_select(1, src) * w.unsqueeze(-1)
            m = reduce_sum(messages, dst, n)
            new = self.layers[0 if self.shared else step](x, m, obs, context)
            x = 0.20 * x + 0.80 * new + x0 * 0.35
        return self.out(x).squeeze(-1) * 2


class NeuralBP(nn.Module):
    """Learn a correction to cavity messages while excluding immediate backtracking.

    The scalar factor is shared across iterations and edges. It uses no position
    or site id. The sign is carried by the physical cavity field. Zero weights
    send exactly zero, and an observed source uses its exact local potential.
    """

    def __init__(self, width=24, steps=12):
        super().__init__()
        self.steps = steps
        self.gate = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -0.10)
        self.readout = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, edges, K, obs, steps=None):
        n = obs.shape[1]
        src, dst, k = directed(edges, K)
        observed = obs.index_select(1, src)
        fixed = observed != 0
        deg = reduce_sum((k != 0).to(k.dtype), dst, n) / 4
        strength = reduce_sum(k.abs(), dst, n) / 2
        known = reduce_sum(observed.abs() * (k != 0), dst, n) / 4
        features = torch.stack(
            (
                k.abs(),
                deg[:, src],
                deg[:, dst],
                strength[:, src],
                strength[:, dst],
                known[:, src],
                known[:, dst],
            ),
            -1,
        )
        correction = torch.exp(0.8 * torch.tanh(self.gate(features).squeeze(-1)))
        weight = (k * correction).tanh()
        u = observed * k
        # m_{i->j}=atanh[tanh(K_{ij}) tanh(H_i-m_{j->i})].
        for _ in range(1, steps or self.steps):
            total = reduce_sum(u, dst, n)
            rev = torch.cat(u.chunk(2, dim=1)[::-1], dim=1)
            incoming = total.index_select(1, src) - rev
            z = weight * incoming.tanh()
            u = torch.where(fixed, observed * k, torch.atanh(z.clamp(-0.99999, 0.99999)))
        f = reduce_sum(u, dst, n)
        context = torch.stack((deg, strength, known, f.abs(), reduce_sum(u.abs(), dst, n)), dim=-1)
        scale = torch.exp(0.9 * torch.tanh(self.readout(context).squeeze(-1)))
        # When all neighbours are observed, the Markov blanket is exact.
        return 2 * f * torch.where(known == deg, 1.0, scale)


def create(kind, width=24, steps=12):
    if kind == "neuralbp":
        return NeuralBP(width, steps)
    if kind not in ("plain", "recurrent"):
        raise ValueError(kind)
    return SpinGNN(width, steps, kind == "recurrent")


def load_model(path, device="cpu"):
    payload = torch.load(Path(path), weights_only=True, map_location=device)
    model = create(**payload["arch"]).to(device)
    model.load_state_dict(payload["state"])
    return model.eval()


def tensors(g, T, device="cpu"):
    from .physics import check_temperature

    check_temperature(T)
    if np.any(g.h):
        raise ValueError("the learned models were trained at zero field")
    return (
        torch.tensor(g.edges.T.copy(), device=device, dtype=torch.long),
        torch.tensor(g.J[None, :] / T, device=device, dtype=torch.float32),
    )


@torch.inference_mode()
def predict(model, g, T, observed, steps=None):
    device = next(model.parameters()).device
    obs = np.asarray(observed)
    if obs.ndim not in (1, 2) or obs.shape[-1] != g.n or not np.isin(obs, [-1, 0, 1]).all():
        raise ValueError("use observations of shape (...,n) with values -1,0,+1")
    e, k = tensors(g, T, device)
    x = torch.as_tensor(obs.reshape(-1, g.n), dtype=torch.float32, device=device)
    logits = model(e, k.expand(len(x), -1), x, steps)
    return torch.where(x != 0, x, torch.tanh(logits / 2)).cpu().numpy().reshape(obs.shape)
