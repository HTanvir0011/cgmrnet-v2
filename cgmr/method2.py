"""Method 2: kinetic habitats and 3D shells as MIL instances inside the Method 1 frame (protocol 5.3).

Run: python -m cgmr.method2 --geometry <output-dir>/geometry/<source>_<setting>
Writes <output-dir>/runs/M2/<analysis>/{config.json, inner_predictions.csv, predictions.csv, selection.json}.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans

from . import fusion
from .geometry import SHELLS_MM, normalise_kinetics, normalise_shells, region_descriptor

PER_PATIENT = 512  # equal voxels per training patient for k-means, so large tumours do not dominate the habitats
N_SHELLS = len(SHELLS_MM)


class InstanceMIL(nn.Module):
    """Per-instance MLP (16 + type -> 64 -> 64) with FiLM on each layer, then gated attention pooling -> f_img."""

    def __init__(self, n_in, dropout):
        super().__init__()
        self.l1, self.l2 = nn.Linear(n_in, 64), nn.Linear(64, 64)
        self.f1, self.f2 = fusion.FiLM(64), fusion.FiLM(64)
        self.pool = fusion.GatedAttention(64)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(64, 1)

    def embed(self, x, code):
        """The pooled patient embedding (64 values), which Both concatenates with Method 4's."""
        h = torch.relu(self.f1(self.l1(x), code))
        h = torch.relu(self.f2(self.l2(self.drop(h)), code))
        return self.pool(h)[0]

    def forward(self, x, code):
        return self.out(self.drop(self.embed(x, code))).squeeze(-1)


def habitats(voxels, train, k, seed):
    """[patients, k, 16] habitat descriptors from k-means fit on the training patients' voxels only."""
    rng = np.random.default_rng(seed)
    sample = np.concatenate([voxels[i][rng.choice(len(voxels[i]), PER_PATIENT, replace=len(voxels[i]) < PER_PATIENT)]
                             for i in train])
    mu, sd = sample.mean(0), sample.std(0) + 1e-9  # standardised maps, so wash-in does not dominate the distances
    km = KMeans(k, n_init=4, random_state=seed).fit((sample - mu) / sd)
    rank = np.argsort(np.argsort(km.cluster_centers_[:, 0]))  # habitat 0 has the lowest wash-in
    out = []
    for v in voxels:
        label = rank[km.predict((v - mu) / sd)]
        out.append([region_descriptor(v[label == j], np.mean(label == j)) for j in range(k)])
    return np.asarray(out, np.float32)


class Bags:
    """k habitat instances + 3 shell instances per patient (H2 keeps only habitats, H3 only shells); k-means and
    scaling are fit on the training part only."""

    def __init__(self, voxels, shells, train, k, seed, device, parts='both'):
        blocks = []
        if parts != 'shells':
            blocks.append(habitats(voxels, train, k, seed))
        if parts != 'habitats':
            blocks.append(np.asarray(shells, np.float32))
        inst = np.concatenate(blocks, 1)
        flat = inst[train].reshape(-1, inst.shape[-1])
        inst = (inst - flat.mean(0)) / (flat.std(0) + 1e-6)
        n = inst.shape[1]
        kind = np.broadcast_to(np.eye(n, dtype=np.float32), inst.shape[:2] + (n,))
        self.x = torch.as_tensor(np.concatenate([inst, kind], -1), device=device)

    def batch(self, idx):
        return self.x[idx]

    def views(self, idx):
        return [self.x[idx]]


class Method:
    """Method 2: kinetic habitats and 3D shells as MIL instances inside the Method 1 frame (protocol 5.3)."""
    name = 'M2'
    ablations = 'AHR'  # first letters of the variants it runs: A1-A5, H2-H6, and REF (protocol 7.5)
    defaults = {'lr': 1e-3, 'epochs': 100, 'patience': 15, 'dropout': 0.2}
    grid = {f'k{k}_lam{lam:g}': {'k': k, 'lam': lam} for k in (2, 3, 4) for lam in fusion.LAMBDAS}

    def __init__(self):
        self.cache = {}

    def load(self, keys, geometry):
        files = [geometry / 'habitat_inputs' / f'{k}.npz' for k in keys]
        missing = [f.stem for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} patients have no habitat inputs, e.g. keys {missing[:5]}')
        self.voxels, self.shells = [], []
        for f in files:
            with np.load(f) as z:
                self.voxels.append(z['kinetics'].astype(np.float32))
                self.shells.append(z['shells'].astype(np.float32))

    def reference(self, centre, scale):
        """REF: tumour voxels and shell descriptors as if built from the reference-normalised maps."""
        self.voxels = [normalise_kinetics(v, c, s) for v, c, s in zip(self.voxels, centre, scale)]
        self.shells = [normalise_shells(sh, c, s) for sh, c, s in zip(self.shells, centre, scale)]

    def prepare(self, train, cfg, seed, device):
        # habitats depend on k and the run, not on lambda, so the grid's lambda values share one k-means fit
        parts = cfg.get('parts', 'both')
        key = (cfg['k'], parts, seed, train.tobytes())
        if key not in self.cache:
            self.cache[key] = Bags(self.voxels, self.shells, train, cfg['k'], seed, device, parts)
        return self.cache[key]

    def encoder(self, cfg):
        parts = cfg.get('parts', 'both')
        n = (cfg['k'] if parts != 'shells' else 0) + (N_SHELLS if parts != 'habitats' else 0)
        return InstanceMIL(16 + n, cfg['dropout'])


if __name__ == '__main__':
    fusion.main(Method())
