"""Both: Method 2's and Method 4's encoders side by side inside the Method 1 frame; their pooled patient embeddings
(64 + 128 values) are concatenated and one linear layer gives f_img (protocol 5.5). The two encoders train jointly.
Each half reads its own main run's inputs: Method 2's habitat inputs from its geometry (--habitat-geometry, the unclosed
expert geometry) and Method 4's surface profiles from the closed one (--geometry).

Run (Kaggle GPU): python -m cgmr.both --geometry <dir holding surface_profiles/> --habitat-geometry <dir holding
habitat_inputs/> [--outers 0 1 2]
Writes <output-dir>/runs/Both/<analysis>/{config.json, inner_predictions.csv, predictions.csv, selection.json}; with
--outers, into a part-<outers> subfolder that cgmr.fusion.merge_parts joins with the others.
"""
import torch
import torch.nn as nn

from . import fusion, method2, method4


class BothEncoder(nn.Module):
    """Each half keeps its own dropout on its embedding before the shared linear layer."""

    def __init__(self, m2, m4):
        super().__init__()
        self.m2, self.m4 = m2, m4
        self.out = nn.Linear(m2.out.in_features + m4.out.in_features, 1)
        del m2.out, m4.out  # the halves' own score layers are replaced by the shared one

    def embed(self, x, code):
        bags, clouds = x
        return torch.cat([self.m2.embed(bags, code), self.m4.embed(clouds, code)], -1)

    def forward(self, x, code):
        bags, clouds = x
        z = torch.cat([self.m2.drop(self.m2.embed(bags, code)), self.m4.drop(self.m4.embed(clouds, code))], -1)
        return self.out(z).squeeze(-1)


class Inputs:
    """Each patient's Method 2 bag with Method 4's point cloud: a fresh cloud draw per training batch, and Method 4's
    8 fixed views at inference (the bag is the same in every view)."""

    def __init__(self, bags, clouds):
        self.bags, self.clouds = bags, clouds

    def batch(self, idx):
        return self.bags.batch(idx), self.clouds.batch(idx)

    def views(self, idx):
        bags = self.bags.batch(idx)
        return [(bags, view) for view in self.clouds.views(idx)]


class Method:
    """Both: Method 2's and Method 4's patient embeddings concatenated inside the Method 1 frame (protocol 5.5)."""
    name = 'Both'
    ablations = 'A'  # protocol 6 runs A1-A5 on the final representation, which may be Both
    habitats = True  # Method 2's half reads --habitat-geometry
    # Method 4's schedule: the DGCNN is the costly half, and no Method 2 fit passed 40 epochs
    defaults = {'lr': 1e-3, 'epochs': 60, 'patience': 10,
                'dropout_m2': method2.Method.defaults['dropout'], 'dropout_m4': method4.Method.defaults['dropout']}
    grid = method2.Method.grid  # Method 2's k x lambda, chosen by inner CV in each outer split like every model

    def __init__(self):
        self.m2, self.m4 = method2.Method(), method4.Method()

    def load(self, keys, geometry, habitat_geometry):
        self.m4.load(keys, geometry)
        self.m2.load(keys, habitat_geometry)

    def prepare(self, train, cfg, seed, device):
        return Inputs(self.m2.prepare(train, cfg, seed, device), self.m4.prepare(train, cfg, seed, device))

    def encoder(self, cfg):
        return BothEncoder(self.m2.encoder(dict(cfg, dropout=cfg['dropout_m2'])),
                           self.m4.encoder(dict(cfg, dropout=cfg['dropout_m4'])))


if __name__ == '__main__':
    fusion.main(Method())
