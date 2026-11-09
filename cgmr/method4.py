"""Method 4: kinetic surface profiles on the tumour mesh, a DGCNN inside the Method 1 frame (protocol 5.4).

Run (Kaggle GPU): python -m cgmr.method4 --geometry <dir holding surface_profiles/>
Writes <output-dir>/runs/M4/<analysis>/{config.json, inner_predictions.csv, predictions.csv, selection.json}.
"""
import numpy as np
import torch
import torch.nn as nn

from . import fusion
from .geometry import CHANNELS

POINTS, K, VIEWS, JITTER_MM = 1024, 16, 8, 0.2
NORMAL = slice(CHANNELS.index('n_z'), CHANNELS.index('n_z') + 3)
POSITION = slice(CHANNELS.index('p_z'), CHANNELS.index('p_z') + 3)
SCALED = [i for i, c in enumerate(CHANNELS) if not c.startswith(('valid_', 'n_', 'p_'))]  # kinetics, shape index, curvedness


def orthogonal(rng, n):
    """n Haar-random 3 x 3 orthogonal matrices: uniform rotations, half of them with a reflection."""
    q, r = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    return (q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]).astype(np.float32)


def knn(x, k):
    return torch.cdist(x, x).topk(k, largest=False).indices  # includes the point itself


def edge_features(x, idx):
    b, n, c = x.shape
    flat = (idx + torch.arange(b, device=x.device).view(b, 1, 1) * n).reshape(-1)
    nbr = x.reshape(b * n, c)[flat].view(b, n, -1, c)
    centre = x.unsqueeze(2).expand_as(nbr)
    return torch.cat([centre, nbr - centre], -1)


class EdgeConv(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        # LayerNorm, not BatchNorm: every batch mixes only 2 strata
        self.mlp = nn.Sequential(nn.Linear(2 * n_in, n_out), nn.LayerNorm(n_out), nn.LeakyReLU(0.2))

    def forward(self, x, idx):
        return self.mlp(edge_features(x, idx)).amax(2)


class DGCNN(nn.Module):
    """EdgeConv 64-64-128 with FiLM after each; the first graph comes from point positions, later ones from features."""

    def __init__(self, dropout):
        super().__init__()
        self.convs = nn.ModuleList([EdgeConv(len(CHANNELS), 64), EdgeConv(64, 64), EdgeConv(64, 128)])
        self.films = nn.ModuleList([fusion.FiLM(64), fusion.FiLM(64), fusion.FiLM(128)])
        self.mix = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128), nn.LeakyReLU(0.2))
        self.pool = fusion.GatedAttention(128)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(128, 1)

    def forward(self, x, code):
        idx, h, feats = knn(x[..., POSITION], K), x, []
        for i, (conv, film) in enumerate(zip(self.convs, self.films)):
            if i:
                idx = knn(h, K)
            h = film(conv(h, idx), code)
            feats.append(h)
        z, _ = self.pool(self.mix(torch.cat(feats, -1)))
        return self.out(self.drop(z)).squeeze(-1)


class Clouds:
    """Scaling fit on the training part; training draws 1,024 of 2,048 points, a random rotation or reflection
    (positions and normals together) and 0.2 mm position jitter; inference uses 8 fixed views."""

    def __init__(self, x, train, seed):
        tr = x[torch.as_tensor(train, device=x.device)].float()
        self.scaled = torch.as_tensor(SCALED, device=x.device)
        self.mean, self.std = tr[..., self.scaled].mean((0, 1)), tr[..., self.scaled].std((0, 1)) + 1e-6
        self.radius = tr[..., POSITION].pow(2).sum(-1).mean().sqrt()  # training RMS radius in mm
        self.x, self.rng = x, np.random.default_rng(seed)
        fixed = np.random.default_rng(12345)  # the same 8 views for every run and model
        self.view_rot = torch.as_tensor(orthogonal(fixed, VIEWS), device=x.device)
        self.view_pick = [torch.as_tensor(fixed.permutation(x.shape[1])[:POINTS], device=x.device) for _ in range(VIEWS)]

    def _transform(self, x, rot, jitter=None):
        x = x.float()
        out = x.clone()
        out[..., self.scaled] = (x[..., self.scaled] - self.mean) / self.std
        pos = x[..., POSITION] if jitter is None else x[..., POSITION] + jitter
        out[..., NORMAL] = x[..., NORMAL] @ rot.transpose(-1, -2)
        out[..., POSITION] = pos @ rot.transpose(-1, -2) / self.radius
        return out

    def batch(self, idx):
        n, dev = len(idx), self.x.device
        pick = torch.as_tensor(np.argsort(self.rng.random((n, self.x.shape[1])), 1)[:, :POINTS], device=dev)
        x = torch.gather(self.x[idx], 1, pick.unsqueeze(-1).expand(-1, -1, self.x.shape[-1]))
        rot = torch.as_tensor(orthogonal(self.rng, n), device=dev)
        jitter = torch.as_tensor(self.rng.normal(0, JITTER_MM, (n, POINTS, 3)), dtype=torch.float32, device=dev)
        return self._transform(x, rot, jitter)

    def views(self, idx):
        x = self.x[idx]
        return [self._transform(x[:, p], r.expand(len(idx), 3, 3)) for p, r in zip(self.view_pick, self.view_rot)]


class Method:
    """Method 4: kinetic surface profiles on the tumour mesh, a DGCNN inside the Method 1 frame (protocol 5.4)."""
    name = 'M4'
    defaults = {'lr': 1e-3, 'epochs': 60, 'patience': 10, 'dropout': 0.3}
    grid = {f'lam{lam:g}': {'lam': lam} for lam in fusion.LAMBDAS}

    def __init__(self):
        self.on_device = {}

    def load(self, keys, geometry):
        self.feats = fusion.load_npz(geometry / 'surface_profiles', keys, 'features')  # float16 [patients, 2048, 31]
        assert self.feats.shape[1:] == (2048, len(CHANNELS)), self.feats.shape

    def prepare(self, train, cfg, seed, device):
        if device not in self.on_device:  # move the float16 bundle once, not once per run
            self.on_device = {device: torch.as_tensor(self.feats, device=device)}
        return Clouds(self.on_device[device], train, seed)

    def encoder(self, cfg):
        return DGCNN(cfg['dropout'])


if __name__ == '__main__':
    fusion.main(Method())
