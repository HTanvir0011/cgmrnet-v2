"""Method 1: residual subtype-conditioned fusion, the frame every image representation trains in (protocol 5.2).

logit = g_clin(x) + alpha * f_img(bag | HR, HER2). g_clin is B1 refit on each run's training part with the C that
B1 chose for that outer split, so B1's predictions and these are exactly paired (p_b1 in every output).
Training scripts write outer-fold predictions but never summarise them: they stay sealed until gate 3 (section 9).
"""
import contextlib
import copy
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .b1_clinical import ClinicalModel, choose_C
from .common import base_args, lock_run, save_json, seed_all
from .data import load_tables, split_plan
from .metrics import strata_key, stratified_auc

LAMBDAS = (0.0, 0.5, 1.0)
STRATA_PER_BATCH, PER_CLASS = 2, 4  # 16 bags: 4 pCR + 4 non-pCR from each of 2 strata


class FiLM(nn.Module):
    """Scale and shift from the four HR x HER2 combinations; zero-initialised, so it starts as the identity."""

    def __init__(self, channels):
        super().__init__()
        self.map = nn.Linear(4, 2 * channels)
        nn.init.zeros_(self.map.weight)
        nn.init.zeros_(self.map.bias)

    def forward(self, h, code):
        gamma, beta = self.map(code).chunk(2, -1)
        shape = (len(h),) + (1,) * (h.dim() - 2) + (h.shape[-1],)
        return h * (1 + gamma.view(shape)) + beta.view(shape)


class GatedAttention(nn.Module):
    """Gated attention pooling (Ilse et al. 2018): one softmax weight per instance of a bag."""

    def __init__(self, dim, hidden=64):
        super().__init__()
        self.v, self.u, self.w = nn.Linear(dim, hidden), nn.Linear(dim, hidden), nn.Linear(hidden, 1)

    def forward(self, h):
        a = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1).softmax(-1)
        return (a.unsqueeze(-1) * h).sum(1), a


class Residual(nn.Module):
    """alpha starts at 0, so training starts exactly at B1; alpha still gets gradient (sigma - y) * f_img (ReZero)."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x, code, offset):
        f = self.encoder(x, code)
        return offset + self.alpha * f, f


def rank_loss(f, y, stratum):
    """Mean log(1 + exp(-(f_i - f_j))) over pCR i / non-pCR j pairs of the same trial x subtype stratum."""
    pairs = (y[:, None] == 1) & (y[None, :] == 0) & (stratum[:, None] == stratum[None, :])
    if not pairs.any():
        return f.sum() * 0
    return F.softplus(f[None, :] - f[:, None])[pairs].mean()


def objective(logit, f, y, stratum, lam, weight=None):
    bce = F.binary_cross_entropy_with_logits(logit, y.float(), weight=weight)
    return bce + lam * rank_loss(f, y, stratum) if lam else bce


class StratumBatches:
    """Draws 2 strata in proportion to their pCR x non-pCR pairs (C_strat's own weights), then 4 + 4 bags from each.

    Strata lacking either outcome are never drawn; a class with fewer than 4 patients is sampled with replacement.
    """

    def __init__(self, y, stratum, seed):
        self.rng = np.random.default_rng(seed)
        self.groups, pairs = [], []
        for s in np.unique(stratum):
            pos, neg = np.flatnonzero((stratum == s) & (y == 1)), np.flatnonzero((stratum == s) & (y == 0))
            if len(pos) and len(neg):
                self.groups.append((pos, neg))
                pairs.append(len(pos) * len(neg))
        if not self.groups:
            raise ValueError('no training stratum holds both outcomes')
        self.p = np.asarray(pairs, float) / sum(pairs)

    def __call__(self):
        n = min(STRATA_PER_BATCH, len(self.groups))
        picked = self.rng.choice(len(self.groups), n, replace=False, p=self.p)
        return np.concatenate([self.rng.choice(g, PER_CLASS, replace=len(g) < PER_CLASS)
                               for s in picked for g in self.groups[s]])


def load_npz(folder, keys, field):
    """One array per patient from <folder>/<key>.npz, stacked; stops if any patient's file is missing."""
    files = [Path(folder) / f'{k}.npz' for k in keys]
    missing = [f.stem for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} patients have no {field} in {folder}, e.g. keys {missing[:5]}')
    arrays = []
    for f in files:
        with np.load(f) as z:
            arrays.append(z[field])
    return np.stack(arrays)


def receptor_code(cohort, fill):
    """One-hot of the four HR x HER2 combinations; missing receptors take the training mode, as in g_clin."""
    hr = cohort.hr.fillna(fill['hr']).to_numpy().astype(int)
    her2 = cohort.her2.fillna(fill['her2']).to_numpy().astype(int)
    return np.eye(4, dtype=np.float32)[2 * hr + her2]


def autocast(amp):
    return torch.autocast('cuda', dtype=torch.float16) if amp else contextlib.nullcontext()


def predict(model, data, idx, t, chunk=32, amp=False):
    """Fused logits and f_img for patients idx, averaging f_img over the data's inference views."""
    model.eval()
    fs = []
    with torch.no_grad(), autocast(amp):
        for start in range(0, len(idx), chunk):
            b = idx[start:start + chunk]
            fs.append(torch.stack([model.encoder(v, t.code[b]).float() for v in data.views(b)]).mean(0))
    f = torch.cat(fs)
    return t.offset[idx] + model.alpha.detach() * f, f


def fit(model, data, tr, va, t, cfg, seed):
    """Stratum-balanced batches with prevalence-weighted BCE; early stopping on the validation objective.
    cfg['amp'] turns on float16 autocast on CUDA (B5, B6)."""
    sampler = StratumBatches(t.y_np[tr.cpu().numpy()], t.stratum_np[tr.cpu().numpy()], seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    amp = bool(cfg.get('amp')) and tr.device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    steps = math.ceil(len(tr) / (STRATA_PER_BATCH * 2 * PER_CLASS))
    best, best_state, wait = math.inf, None, 0
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        for _ in range(steps):
            b = tr[torch.as_tensor(sampler(), device=tr.device)]
            with autocast(amp):
                logit, f = model(data.batch(b), t.code[b], t.offset[b])
            loss = objective(logit.float(), f.float(), t.y[b], t.stratum[b], cfg['lam'], t.weight[b])
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        logit, f = predict(model, data, va, t, amp=amp)
        val = objective(logit, f, t.y[va], t.stratum[va], cfg['lam']).item()
        if not math.isfinite(val):
            raise FloatingPointError(f'validation objective is {val} at epoch {epoch}')
        if val < best - 1e-4:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg['patience']:
                break
    model.load_state_dict(best_state)
    return {'epochs': epoch, 'best_val_objective': best}


def run_tensors(cohort, clin, y, stratum, tr, device):
    """Per-run inputs: B1's logit as the offset, the receptor code, and BCE weights that map each stratum's
    50:50 batch back to its training prevalence."""
    n_pos = np.bincount(stratum[tr], weights=y[tr], minlength=stratum.max() + 1)
    n = np.bincount(stratum[tr], minlength=stratum.max() + 1)
    prev = np.divide(n_pos, n, out=np.full(len(n), 0.5), where=n > 0)
    weight = np.where(y == 1, 2 * prev[stratum], 2 * (1 - prev[stratum]))
    def as_t(a, dtype=torch.float32):
        return torch.tensor(a, dtype=dtype, device=device)  # a copy: pandas 3 hands out read-only arrays

    b1 = as_t(clin.logit(cohort))
    return SimpleNamespace(y=as_t(y, torch.long), stratum=as_t(stratum, torch.long), y_np=y, stratum_np=stratum,
                           offset=b1, b1=b1, code=as_t(receptor_code(cohort, clin.fill)), weight=as_t(weight))


def run_nested(method, cohort, folds, analysis, grid, device, epochs=None, log=print):
    """Every grid config trains on each inner run of an outer split; the config with the best pooled
    inner-validation C_strat is chosen, and the mean of its inner runs' test probabilities is the prediction."""
    y = cohort.pcr.to_numpy()
    stratum = np.unique(strata_key(cohort.trial, cohort.subtype), return_inverse=True)[1]
    base = cohort[['pid', 'key', 'trial', 'subtype', 'pcr']]
    plan = list(split_plan(folds, analysis))
    inner, tests, selection = [], [], {}
    for outer in dict.fromkeys(o for o, *_ in plan):
        runs = [(r, tr, va, te) for o, r, tr, va, te in plan if o == outer]
        C, _ = choose_C(cohort, runs)
        scores, test_runs = {}, {}
        for name, cfg in grid.items():
            cfg = dict(method.defaults, **cfg, **({'epochs': epochs} if epochs else {}))
            parts, test_runs[name] = [], []
            for r, tr, va, te in runs:
                started = time.time()
                seed_all(r)
                clin = ClinicalModel(C).fit(cohort[tr])
                t = run_tensors(cohort, clin, y, stratum, tr, device)
                if not getattr(method, 'residual', True):  # image-only models (B5, B6): B1 is only the paired reference
                    t.offset = torch.zeros_like(t.b1)
                amp = bool(cfg.get('amp')) and str(device).startswith('cuda')
                tr_i, va_i = (torch.as_tensor(np.flatnonzero(m), device=device) for m in (tr, va))
                data = method.prepare(np.flatnonzero(tr), cfg, seed=r, device=device)
                model = Residual(method.encoder(cfg)).to(device)
                info = fit(model, data, tr_i, va_i, t, cfg, seed=r)
                p_val = torch.sigmoid(predict(model, data, va_i, t, amp=amp)[0]).cpu().numpy()
                parts.append(base[va].assign(p=p_val, p_b1=torch.sigmoid(t.b1[va_i]).cpu().numpy(),
                                             config=name, outer=outer, run=r, **info))
                if te is not None:
                    te_i = torch.as_tensor(np.flatnonzero(te), device=device)
                    test_runs[name].append((torch.sigmoid(predict(model, data, te_i, t, amp=amp)[0]).cpu().numpy(),
                                            torch.sigmoid(t.b1[te_i]).cpu().numpy()))
                log(f'{analysis} outer {outer} {name} run {r}: {info["epochs"]} epochs, {time.time() - started:.1f} s')
            pooled = pd.concat(parts)
            scores[name] = stratified_auc(pooled.pcr, pooled.p, strata_key(pooled.trial, pooled.subtype))
            inner.append(pooled)
        best = max(scores, key=lambda n: -math.inf if math.isnan(scores[n]) else scores[n])  # ties keep grid order
        selection[str(outer)] = {'C': C, 'chosen': best, 'inner_c_strat': scores}
        if runs[0][3] is not None:
            p, p_b1 = (np.mean([run[i] for run in test_runs[best]], axis=0) for i in (0, 1))
            tests.append(base[runs[0][3]].assign(p=p, p_b1=p_b1, analysis=analysis, outer=outer, config=best))
    predictions = pd.concat(tests).sort_values('pid').reset_index(drop=True) if tests else None
    return predictions, pd.concat(inner).reset_index(drop=True), selection


def main(method):
    """Command line shared by Methods 2 and 4."""
    parser = base_args(method.__doc__)
    parser.add_argument('--geometry', type=Path, required=True, help='folder holding the per-patient input npz files')
    parser.add_argument('--tables-root', type=Path, default=None, help='folder holding tables/ (default: --output-dir)')
    parser.add_argument('--analysis', default='primary', choices=['primary', 'loto', 'external'])
    parser.add_argument('--trials', nargs='+', default=None, help='restrict to these trials (code tests only)')
    parser.add_argument('--configs', nargs='+', default=None, help='subset of the grid (code tests only)')
    parser.add_argument('--max-epochs', type=int, default=None, help='override the epoch ceiling (code tests only)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    cohort, folds = load_tables(args.tables_root or args.output_dir)
    if args.trials:
        keep = cohort.trial.isin(args.trials).to_numpy()
        cohort, folds = cohort[keep].reset_index(drop=True), folds[keep].reset_index(drop=True)
    method.load(cohort.key.to_numpy(), args.geometry)
    grid = {n: c for n, c in method.grid.items() if not args.configs or n in args.configs}
    out = args.output_dir / 'runs' / method.name / args.analysis
    lock_run(out, {'model': method.name, 'analysis': args.analysis, 'geometry': str(args.geometry),
                   'patients': len(cohort), 'trials': args.trials, 'grid': grid, 'defaults': method.defaults,
                   'max_epochs_override': args.max_epochs, 'device': args.device, 'torch': torch.__version__})
    predictions, inner, selection = run_nested(method, cohort, folds, args.analysis, grid, args.device, args.max_epochs)
    if predictions is not None:
        predictions.to_csv(out / 'predictions.csv', index=False)  # sealed: not summarised before gate 3
    inner.to_csv(out / 'inner_predictions.csv', index=False)
    save_json(out / 'selection.json', selection)
    print(f'wrote {out}')
