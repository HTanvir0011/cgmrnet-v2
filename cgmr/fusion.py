"""Method 1: residual subtype-conditioned fusion, the frame every image representation trains in (protocol 5.2).

logit = g_clin(x) + alpha * f_img(bag | HR, HER2). g_clin is B1 refit on each run's training part with the C that
B1 chose for that outer split, so B1's predictions and these are exactly paired (p_b1 in every output).
Training scripts write outer-fold predictions but never summarise them: they stay sealed until gate 3 (section 9).
"""
import contextlib
import copy
import json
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
from .geometry import reference_centre_scale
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
    """alpha starts at 0, so training starts exactly at B1; alpha still gets gradient (sigma - y) * f_img (ReZero).
    `side` is B1's logit, or zeros for image-only models."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.alpha = nn.Parameter(torch.zeros(()))

    def combine(self, f, side):
        return side + self.alpha * f, f

    def forward(self, x, code, side):
        return self.combine(self.encoder(x, code), side)


class Joint(Residual):
    """A5: B1's linear model starts from its fitted coefficients but trains with the image part.
    `side` is the standardised clinical design matrix."""

    def __init__(self, encoder, coef, intercept):
        super().__init__(encoder)
        self.clin = nn.Linear(len(coef), 1)
        with torch.no_grad():
            self.clin.weight.copy_(torch.as_tensor(coef, dtype=torch.float32).view(1, -1))
            self.clin.bias.fill_(float(intercept))

    def combine(self, f, side):
        return self.clin(side).squeeze(-1) + self.alpha * f, f


class Concat(nn.Module):
    """A1: a classic fusion head (one hidden layer) on the image embedding and the standardised clinical inputs,
    trained from scratch. With no separate image score, the ranking loss applies to the fused logit."""

    def __init__(self, encoder, n_clin):
        super().__init__()
        dim = encoder.out.in_features
        encoder.out = nn.Identity()  # the encoder now returns its pooled embedding
        self.encoder = encoder
        self.head = nn.Sequential(nn.Linear(dim + n_clin, 32), nn.ReLU(), nn.Linear(32, 1))

    def combine(self, z, side):
        logit = self.head(torch.cat([z, side], -1)).squeeze(-1)
        return logit, logit

    def forward(self, x, code, side):
        return self.combine(self.encoder(x, code), side)


def build_model(frame, encoder, clin):
    if frame == 'joint':
        return Joint(encoder, clin.model.coef_[0], clin.model.intercept_[0])
    if frame == 'concat':
        return Concat(encoder, len(clin.columns))
    return Residual(encoder)


# Ablations (protocol section 6): switches merged into every config, and an optional grid filter.
VARIANTS = {
    'A1': ({'frame': 'concat'}, None),
    'A2': ({'film': False}, None),
    'A3': ({}, lambda c: c['lam'] == 0),
    'A4': ({'frame': 'image'}, None),
    'A5': ({'frame': 'joint'}, None),
    'H2': ({'parts': 'habitats'}, None),
    'H3': ({'parts': 'shells'}, lambda c: c['k'] == 2),  # k is unused without habitats; one k avoids repeat fits
    'H5-k2': ({}, lambda c: c['k'] == 2),
    'H5-k4': ({}, lambda c: c['k'] == 4),
    'H6': ({}, None),
    'S1': ({'channels': 'geometry'}, None),
    'S2': ({'channels': 'surface'}, None),
    'S3': ({'channels': 'inner'}, None),
    'S4': ({'channels': 'outer'}, None),
    'S6': ({}, None),
    'S7': ({}, None),
    # the trial-leakage sensitivity analyses (protocol 7.5): geometry from 1 mm voxels (--geometry), and kinetic maps
    # normalised to each patient's non-tumour tissue (--kinetic-reference)
    'ISO': ({}, None),
    'REF': ({}, None),
}
INPUT_VARIANTS = {'H6', 'S6', 'S7', 'ISO'}  # these change only the inputs (masks, mesh setting) given by --geometry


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
        logit, f = model.combine(torch.cat(fs), t.side[idx])
    return logit.float(), f.float()


def embed(model, data, idx, t, chunk=32, amp=False):
    """The encoder's pooled embeddings for patients idx, averaged over the inference views, as float16."""
    model.eval()
    zs = []
    with torch.no_grad(), autocast(amp):
        for start in range(0, len(idx), chunk):
            b = idx[start:start + chunk]
            zs.append(torch.stack([model.encoder.embed(v, t.code[b]).float() for v in data.views(b)]).mean(0))
    return torch.cat(zs).cpu().numpy().astype(np.float16)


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
                logit, f = model(data.batch(b), t.code[b], t.side[b])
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

    return SimpleNamespace(y=as_t(y, torch.long), stratum=as_t(stratum, torch.long), y_np=y, stratum_np=stratum,
                           b1=as_t(clin.logit(cohort)), clin_x=as_t((clin._matrix(cohort) - clin.mean) / clin.std),
                           code=as_t(receptor_code(cohort, clin.fill)), weight=as_t(weight))


def run_nested(method, cohort, folds, analysis, grid, device, epochs=None, log=print, switches=None, outers=None,
               embeddings=None):
    """Every grid config trains on each inner run of an outer split; the config with the best pooled
    inner-validation C_strat is chosen, and the mean of its inner runs' test probabilities is the prediction.
    `switches` (an ablation's) are merged into every config; `outers` restricts the run to those outer splits.
    A list passed as `embeddings` receives every fit's validation and test embeddings (Method 4)."""
    y = cohort.pcr.fillna(-1).to_numpy()  # external patients (NACT-Pilot) have no label; only train and val rows read y
    stratum = np.unique(strata_key(cohort.trial, cohort.subtype), return_inverse=True)[1]
    base = cohort[['pid', 'key', 'trial', 'subtype', 'pcr']]
    plan = [step for step in split_plan(folds, analysis) if outers is None or str(step[0]) in outers]
    inner, tests, selection = [], [], {}
    for outer in dict.fromkeys(o for o, *_ in plan):
        runs = [(r, tr, va, te) for o, r, tr, va, te in plan if o == outer]
        C, _ = choose_C(cohort, runs)
        scores, test_runs = {}, {}
        for name, cfg in grid.items():
            cfg = dict(method.defaults, **(switches or {}), **cfg, **({'epochs': epochs} if epochs else {}))
            # image-only models (B5, B6, ablation A4) keep B1 only as the paired reference
            frame = cfg.get('frame', 'residual' if getattr(method, 'residual', True) else 'image')
            parts, test_runs[name] = [], []
            for r, tr, va, te in runs:
                started = time.time()
                seed_all(r)
                clin = ClinicalModel(C).fit(cohort[tr])
                t = run_tensors(cohort, clin, y, stratum, tr, device)
                t.side = {'residual': t.b1, 'image': torch.zeros_like(t.b1)}.get(frame, t.clin_x)
                if cfg.get('film') is False:  # A2: a zeroed receptor code leaves FiLM nothing to condition on
                    t.code = torch.zeros_like(t.code)
                amp = bool(cfg.get('amp')) and str(device).startswith('cuda')
                tr_i, va_i = (torch.as_tensor(np.flatnonzero(m), device=device) for m in (tr, va))
                data = method.prepare(np.flatnonzero(tr), cfg, seed=r, device=device)
                model = build_model(frame, method.encoder(cfg), clin).to(device)
                info = fit(model, data, tr_i, va_i, t, cfg, seed=r)
                p_val = torch.sigmoid(predict(model, data, va_i, t, amp=amp)[0]).cpu().numpy()
                parts.append(base[va].assign(p=p_val, p_b1=torch.sigmoid(t.b1[va_i]).cpu().numpy(),
                                             config=name, outer=outer, run=r, **info))
                if te is not None:
                    te_i = torch.as_tensor(np.flatnonzero(te), device=device)
                    test_runs[name].append((torch.sigmoid(predict(model, data, te_i, t, amp=amp)[0]).cpu().numpy(),
                                            torch.sigmoid(t.b1[te_i]).cpu().numpy()))
                if embeddings is not None:
                    for part, mask in (('val', va), ('test', te)):
                        if mask is not None:
                            z = embed(model, data, torch.as_tensor(np.flatnonzero(mask), device=device), t, amp=amp)
                            embeddings.append({'key': base.key.to_numpy()[mask], 'z': z, 'part': part,
                                               'config': name, 'outer': outer, 'run': r})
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


def without_inputs(cohort, folds, geometry):
    """For an input ablation (automatic masks): leaves out patients whose geometry run failed, i.e. whose automatic
    mask found no tumour; the comparison with the expert-mask model then uses the same patients (DECISIONS)."""
    qa = pd.read_csv(Path(geometry) / 'mesh_qa.csv')
    failed = set(qa.key[qa.error.astype('string').fillna('').ne('')].astype(int))
    keep = ~cohort.key.isin(failed).to_numpy()
    return (cohort[keep].reset_index(drop=True), folds[keep].reset_index(drop=True),
            sorted(cohort.key[~keep].astype(int).tolist()))


def save_embeddings(path, rows):
    """One row per patient and fit: key, z (float16) and the fit's part ('val' or 'test'), config, outer and run."""
    n = [len(r['key']) for r in rows]
    np.savez_compressed(path, key=np.concatenate([r['key'] for r in rows]), z=np.concatenate([r['z'] for r in rows]),
                        **{c: np.repeat([str(r[c]) for r in rows], n) for c in ('part', 'config', 'outer', 'run')})


SAME = ('model', 'variant', 'analysis', 'grid', 'geometry', 'patients', 'all_outers', 'code_sha256', 'protocol_sha256')


def merge_parts(run_dir):
    """Joins the part-<outers> folders that --outers runs wrote (e.g. one per GPU) into the run folder itself."""
    run_dir = Path(run_dir)
    if (run_dir / 'inner_predictions.csv').exists():
        raise FileExistsError(f'{run_dir} already holds a run')
    parts = sorted(run_dir.glob('part-*'))
    configs = [json.loads((p / 'config.json').read_text()) for p in parts]
    outers = sorted(o for c in configs for o in c['outers'])
    if not configs or any(c[k] != configs[0][k] for c in configs for k in SAME) or outers != sorted(configs[0]['all_outers']):
        raise ValueError(f"{run_dir}: the parts are not one run split by outer splits: {[c['outers'] for c in configs]}")
    for name in ('inner_predictions.csv', 'predictions.csv'):
        if (parts[0] / name).exists():  # no predictions.csv when a plan has no test patients
            merged = pd.concat([pd.read_csv(p / name) for p in parts], ignore_index=True)
            if name == 'predictions.csv':
                merged = merged.sort_values('pid', kind='stable')
            merged.to_csv(run_dir / name, index=False)
    save_json(run_dir / 'selection.json', {k: v for p in parts for k, v in json.loads((p / 'selection.json').read_text()).items()})
    if (parts[0] / 'embeddings.npz').exists():
        arrays = []
        for p in parts:
            with np.load(p / 'embeddings.npz') as z:
                arrays.append({f: z[f] for f in z.files})
        np.savez_compressed(run_dir / 'embeddings.npz', **{f: np.concatenate([a[f] for a in arrays]) for f in arrays[0]})
    record = {k: v for k, v in configs[0].items() if k not in ('outers', 'device', 'started')}
    save_json(run_dir / 'config.json', dict(record, parts={p.name: {k: c[k] for k in ('outers', 'device', 'started')}
                                                           for p, c in zip(parts, configs)}))


def main(method):
    """Command line shared by Methods 2 and 4 and Both."""
    parser = base_args(method.__doc__)
    parser.add_argument('--geometry', type=Path, required=True, help='folder holding the per-patient input npz files')
    parser.add_argument('--habitat-geometry', type=Path, default=None,
                        help="Both only: Method 2's geometry folder (habitat_inputs/); --geometry then gives Method 4's")
    parser.add_argument('--tables-root', type=Path, default=None, help='folder holding tables/ (default: --output-dir)')
    parser.add_argument('--analysis', default='primary', choices=['primary', 'loto', 'external'])
    parser.add_argument('--trials', nargs='+', default=None, help='restrict to these trials (code tests only)')
    parser.add_argument('--configs', nargs='+', default=None,
                        help="subset of the grid (code tests; ablations reuse the main run's most-chosen config)")
    parser.add_argument('--variant', choices=sorted(VARIANTS), default=None,
                        help='ablation from protocol section 6 (or 7.5); outputs go to runs/<model>-<variant>')
    parser.add_argument('--kinetic-reference', type=Path, default=None,
                        help='REF only: kinetic_reference.csv from cgmr.build_reference')
    parser.add_argument('--max-epochs', type=int, default=None, help='override the epoch ceiling (code tests only)')
    parser.add_argument('--outers', nargs='+', default=None,
                        help='only these outer splits, into runs/<model>/<analysis>/part-<outers> (merge_parts joins them)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    switches, keep_config = VARIANTS[args.variant] if args.variant else ({}, None)
    if args.variant and args.variant[0] not in getattr(method, 'ablations', ''):
        parser.error(f'{args.variant} is not an ablation of {method.name}')
    habitats = getattr(method, 'habitats', False)  # Both: Method 2's half reads its own geometry
    if habitats != (args.habitat_geometry is not None):
        parser.error('--habitat-geometry is needed by Both and only by Both')
    if (args.variant == 'REF') != (args.kinetic_reference is not None):
        parser.error('--kinetic-reference is needed by the REF variant and only by it')
    grid = {n: c for n, c in method.grid.items()
            if (not args.configs or n in args.configs) and (keep_config is None or keep_config(c))}
    if not grid:
        parser.error('no grid config left after --configs and --variant')
    cohort, folds = load_tables(args.tables_root or args.output_dir, external=args.analysis == 'external')
    if args.trials:
        keep = cohort.trial.isin(args.trials).to_numpy()
        cohort, folds = cohort[keep].reset_index(drop=True), folds[keep].reset_index(drop=True)
    left_out = []
    if args.variant in INPUT_VARIANTS:
        cohort, folds, left_out = without_inputs(cohort, folds, args.geometry)
    all_outers = list(dict.fromkeys(str(o) for o, *_ in split_plan(folds, args.analysis)))
    if args.outers and not set(args.outers) <= set(all_outers):
        parser.error(f'--outers must be among {all_outers}')
    method.load(cohort.key.to_numpy(), args.geometry, *([args.habitat_geometry] if habitats else []))
    if args.kinetic_reference:  # REF: the loaded inputs as if built from the reference-normalised kinetic maps
        reference = pd.read_csv(args.kinetic_reference).set_index('key')
        missing = sorted(set(cohort.key) - set(reference.index))
        if missing:
            raise ValueError(f'{len(missing)} patients have no reference statistics, e.g. keys {missing[:5]}')
        method.reference(*reference_centre_scale(reference.loc[cohort.key]))
    name = method.name if not args.variant else f'{method.name}-{args.variant}'
    if args.variant in INPUT_VARIANTS:
        name += f'-{args.geometry.name}'
    out = args.output_dir / 'runs' / name / args.analysis
    if args.outers:
        out = out / f"part-{'-'.join(args.outers)}"
    lock_run(out, {'model': method.name, 'variant': args.variant, 'switches': switches, 'analysis': args.analysis,
                   'geometry': str(args.geometry),
                   **({'habitat_geometry': str(args.habitat_geometry)} if habitats else {}),
                   **({'kinetic_reference': str(args.kinetic_reference)} if args.kinetic_reference else {}),
                   'patients': len(cohort), 'left_out_no_input': left_out,
                   'trials': args.trials, 'grid': grid, 'outers': args.outers, 'all_outers': all_outers,
                   'defaults': method.defaults, 'max_epochs_override': args.max_epochs, 'device': args.device,
                   'torch': torch.__version__})
    embeddings = [] if getattr(method, 'embeds', False) else None
    predictions, inner, selection = run_nested(method, cohort, folds, args.analysis, grid, args.device, args.max_epochs,
                                               switches=switches, outers=args.outers, embeddings=embeddings)
    if predictions is not None:
        predictions.to_csv(out / 'predictions.csv', index=False)  # sealed: not summarised before gate 3
    inner.to_csv(out / 'inner_predictions.csv', index=False)
    save_json(out / 'selection.json', selection)
    if embeddings:
        save_embeddings(out / 'embeddings.npz', embeddings)
    print(f'wrote {out}')
