"""B6: a plain 3D CNN (protocol 5.1). A 3D ResNet-10 trained from scratch on a 64 mm cube at 1 mm around the
tumour, with the three phases as channels. Image only: the shared loop runs without B1's offset and without the
ranking loss. GroupNorm replaces BatchNorm because every batch holds only 2 strata.

Run (Kaggle GPU): python -m cgmr.b6_resnet3d --geometry <bundle>/image_crops --tables-root <bundle>
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fusion


class BasicBlock(nn.Module):
    def __init__(self, n_in, n_out, stride):
        super().__init__()
        self.conv1 = nn.Conv3d(n_in, n_out, 3, stride, 1, bias=False)
        self.conv2 = nn.Conv3d(n_out, n_out, 3, 1, 1, bias=False)
        self.n1, self.n2 = nn.GroupNorm(8, n_out), nn.GroupNorm(8, n_out)
        self.skip = (nn.Identity() if stride == 1 and n_in == n_out else
                     nn.Sequential(nn.Conv3d(n_in, n_out, 1, stride, bias=False), nn.GroupNorm(8, n_out)))

    def forward(self, x):
        return F.relu(self.n2(self.conv2(F.relu(self.n1(self.conv1(x))))) + self.skip(x))


class ResNet10(nn.Module):
    """A 7^3 stride-2 stem and one basic block per stage (64-128-256-512): 9 convolutions and a linear head."""

    def __init__(self, dropout, width=64):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv3d(3, w, 7, 2, 3, bias=False), nn.GroupNorm(8, w), nn.ReLU(),
                                  nn.MaxPool3d(3, 2, 1))
        self.stages = nn.Sequential(BasicBlock(w, w, 1), BasicBlock(w, 2 * w, 2),
                                    BasicBlock(2 * w, 4 * w, 2), BasicBlock(4 * w, 8 * w, 2))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(8 * w, 1)

    def forward(self, x, code):
        return self.out(self.drop(self.stages(self.stem(x)).mean((2, 3, 4)))).squeeze(-1)


class Cubes:
    """Training flips each cube on all three axes and scales its intensity by 0.9 to 1.1."""

    def __init__(self, x, seed):
        self.x, self.rng = x, np.random.default_rng(seed)

    def batch(self, idx):
        x = self.x[idx].float()
        for dim in (2, 3, 4):
            flip = torch.as_tensor(self.rng.random(len(idx)) < 0.5, device=x.device).view(-1, 1, 1, 1, 1)
            x = torch.where(flip, x.flip(dim), x)
        gain = self.rng.uniform(0.9, 1.1, (len(idx), 1, 1, 1, 1))
        return x * torch.as_tensor(gain, dtype=torch.float32, device=x.device)

    def views(self, idx):
        return [self.x[idx].float()]


class Method:
    """B6: a 3D ResNet-10 on the tumour cube (protocol 5.1)."""
    name = 'B6'
    residual = False
    defaults = {'lr': 3e-4, 'epochs': 60, 'patience': 10, 'dropout': 0.3, 'amp': True}
    grid = {'lam0': {'lam': 0.0}}

    def __init__(self):
        self.on_device = {}

    def load(self, keys, crops):
        self.x = fusion.load_npz(crops, keys, 'cube')  # float16 [patients, 3 phases, 64, 64, 64]

    def prepare(self, train, cfg, seed, device):
        if device not in self.on_device:  # move the bundle once, not once per run
            self.on_device = {device: torch.as_tensor(self.x, device=device)}
        return Cubes(self.on_device[device], seed)

    def encoder(self, cfg):
        return ResNet10(cfg['dropout'])


if __name__ == '__main__':
    fusion.main(Method())
