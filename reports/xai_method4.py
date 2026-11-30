"""Post-freeze explanation of Method 4 (descriptive; written after gate 3, outside cgmr/ so the frozen code hash stays).

The frozen runs kept predictions and embeddings, not network weights, so one Method 4 network is retrained here with
the frozen code path (cgmr.fusion.fit) for one inner run of the primary analysis: outer split 0, inner run 1, the
config that outer split chose (lambda = 0), on the CPU. It is not used for any reported metric. Its agreement with
the frozen run is checked on that run's validation fold, then on the outer split's test fold (fold 0) it gives:
  - per-point gated-attention weights (the protocol's "attention painted on meshes" figure);
  - per-point gradient x input of the image score f_img, by channel group (kinetics, validity flags, curvature,
    normals, positions), averaged over the 8 fixed inference views;
  - occlusion: f_img and the test C_strat when a channel group is set to its training mean, or when each tumour is
    rescaled to the training RMS radius (absolute size removed; curvedness rescaled with it).

Run: python reports/xai_method4.py [--out C:/BDCL/outputs/paper/xai] [--threads 10]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgmr import method4 as m4
from cgmr.b1_clinical import ClinicalModel, choose_C
from cgmr.common import seed_all
from cgmr.data import load_tables, split_plan
from cgmr.fusion import build_model, fit, predict, run_tensors
from cgmr.geometry import CHANNELS
from cgmr.metrics import strata_key, stratified_auc

OUTER, RUN, CONFIG = 0, 1, 'lam0'
GROUPS = {  # channel indices per group, in the stored (unscaled) channel order
    'kinetics': [i for i, c in enumerate(CHANNELS) if c.split('_')[0] in m4.MAPS],
    'flags': [i for i, c in enumerate(CHANNELS) if c.startswith('valid_')],
    'curvature': [CHANNELS.index('shape_index'), CHANNELS.index('curvedness')],
    'normals': list(range(m4.NORMAL.start, m4.NORMAL.stop)),
    'positions': list(range(m4.POSITION.start, m4.POSITION.stop)),
}
CURVEDNESS = CHANNELS.index('curvedness')


def views_with_index(clouds, idx, x=None):
    """The 8 fixed inference views of patients idx, with the stored point index of each view's 1,024 points."""
    x = clouds.x[idx] if x is None else x
    return [(clouds._transform(x[:, p], r.expand(len(idx), 3, 3)), p) for p, r in zip(clouds.view_pick, clouds.view_rot)]


def image_scores(model, clouds, idx, t, x=None, chunk=16):
    """f_img averaged over the 8 views (as cgmr.fusion.predict), optionally from modified raw inputs x."""
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), chunk):
            b = idx[s:s + chunk]
            xb = None if x is None else x[s:s + chunk]
            out.append(torch.stack([model.encoder(v, t.code[b]) for v, _ in views_with_index(clouds, b, xb)]).mean(0))
    return torch.cat(out)


def attributions(model, clouds, idx, t, chunk=8):
    """Per patient and stored point: gated-attention weight x 1,024 (1 = uniform) and gradient x input of f_img per
    channel group (summed over the group's channels; for normals and positions this is a dot product, so the random
    view rotation cancels), each averaged over the views that hold the point."""
    seen = {}
    model.encoder.pool.register_forward_hook(lambda mod, inp, out: seen.__setitem__('a', out[1].detach()))
    n_pts = clouds.x.shape[1]
    att = np.zeros((len(idx), n_pts), np.float32)
    grads = {g: np.zeros((len(idx), n_pts), np.float32) for g in GROUPS}
    count = np.zeros((len(idx), n_pts), np.float32)
    model.eval()
    for s in range(0, len(idx), chunk):
        b = idx[s:s + chunk]
        for v, pick in views_with_index(clouds, b):
            v = v.clone().requires_grad_(True)
            f = model.encoder(v, t.code[b])
            (g,) = torch.autograd.grad(f.sum(), v)
            gx = (g * v).detach().cpu().numpy()  # baseline 0 = training mean of the scaled channels
            p = pick.cpu().numpy()
            rows = slice(s, s + len(b))
            att[rows, p] += seen['a'].cpu().numpy() * len(p)
            for name, cols in GROUPS.items():
                grads[name][rows][:, p] += gx[..., cols].sum(-1)
            count[rows][:, p] += 1
    count = np.maximum(count, 1)
    return att / count, {g: a / count for g, a in grads.items()}


def occluded_inputs(clouds, idx, group):
    """Raw inputs of patients idx with one channel group at its training mean (scaled channels) or 0, or, for
    'size', every tumour rescaled to the training RMS radius (positions, and curvedness by the inverse factor)."""
    x = clouds.x[idx].float().clone()
    if group == 'size':
        radius = x[..., m4.POSITION].pow(2).sum(-1).mean(1).sqrt()  # each patient's RMS radius, mm
        factor = (clouds.radius / radius).view(-1, 1)
        x[..., m4.POSITION] = x[..., m4.POSITION] * factor.unsqueeze(-1)
        x[..., CURVEDNESS] = x[..., CURVEDNESS] / factor
        return x
    for i in GROUPS[group]:
        if i in clouds.scaled.tolist():
            x[..., i] = clouds.mean[clouds.scaled.tolist().index(i)]
        else:
            x[..., i] = 0
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, default=Path('C:/BDCL/outputs'))
    parser.add_argument('--geometry', type=Path, default=Path('C:/BDCL/outputs/geometry/mamamia-expert_default_close2'))
    parser.add_argument('--out', type=Path, default=Path('C:/BDCL/outputs/paper/xai'))
    parser.add_argument('--threads', type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)

    cohort, folds = load_tables(args.root)
    y = cohort.pcr.fillna(-1).to_numpy()
    stratum = np.unique(strata_key(cohort.trial, cohort.subtype), return_inverse=True)[1]
    runs = [(r, tr, va, te) for o, r, tr, va, te in split_plan(folds, 'primary') if o == OUTER]
    C, _ = choose_C(cohort, runs)
    selection = json.loads((args.root / 'runs' / 'M4' / 'primary' / 'selection.json').read_text())[str(OUTER)]
    assert selection['chosen'] == CONFIG and math.isclose(selection['C'], C), (selection, C)
    _, tr, va, te = next(run for run in runs if run[0] == RUN)

    method = m4.Method()
    method.load(cohort.key.to_numpy(), args.geometry)
    cfg = dict(method.defaults, lam=0.0)
    seed_all(RUN)
    clin = ClinicalModel(C).fit(cohort[tr])
    t = run_tensors(cohort, clin, y, stratum, tr, 'cpu')
    t.side = t.b1
    tr_i, va_i, te_i = (torch.as_tensor(np.flatnonzero(m)) for m in (tr, va, te))
    clouds = method.prepare(np.flatnonzero(tr), cfg, seed=RUN, device='cpu')
    model = build_model('residual', method.encoder(cfg), clin)
    weights = args.out / f'm4_outer{OUTER}_run{RUN}.pt'
    if weights.exists():
        model.load_state_dict(torch.load(weights))
        info = json.loads((args.out / 'training.json').read_text())
    else:
        started = time.time()
        info = fit(model, clouds, tr_i, va_i, t, cfg, seed=RUN)
        info['minutes'] = round((time.time() - started) / 60, 1)
        torch.save(model.state_dict(), weights)
        (args.out / 'training.json').write_text(json.dumps(info, indent=2))
    print('trained:', info, flush=True)

    # agreement with the frozen run on its own validation fold
    frozen = pd.read_csv(args.root / 'runs' / 'M4' / 'primary' / 'inner_predictions.csv')
    frozen = frozen[(frozen.outer == OUTER) & (frozen.run == RUN) & (frozen.config == CONFIG)].set_index('pid')
    p_val = torch.sigmoid(predict(model, clouds, va_i, t)[0]).numpy()
    val = cohort[va][['pid', 'trial', 'subtype', 'pcr']].assign(p=p_val, p_frozen=frozen.loc[cohort.pid[va], 'p'].to_numpy())
    logit = lambda p: np.log(p / (1 - p))
    agreement = {
        'validation_patients': int(len(val)),
        'pearson_logit': float(np.corrcoef(logit(val.p), logit(val.p_frozen))[0, 1]),
        'c_strat_retrained': stratified_auc(val.pcr, val.p, strata_key(val.trial, val.subtype)),
        'c_strat_frozen': stratified_auc(val.pcr, val.p_frozen, strata_key(val.trial, val.subtype)),
        'frozen_epochs': int(frozen.epochs.iloc[0]), 'retrained_epochs': int(info['epochs']),
    }
    print('agreement:', agreement, flush=True)

    # test fold: scores, occlusion, attention and attributions
    test = cohort[te][['pid', 'key', 'trial', 'subtype', 'pcr']].reset_index(drop=True)
    alpha = float(model.alpha)
    f_full = image_scores(model, clouds, te_i, t).numpy()
    b1 = t.b1[te_i].numpy()
    strata = strata_key(test.trial, test.subtype)
    occlusion = {'full': {'c_strat': stratified_auc(test.pcr, b1 + alpha * f_full, strata), 'mean_abs_delta_f': 0.0}}
    columns = {'f_full': f_full, 'b1_logit': b1}
    for group in ('kinetics', 'flags', 'curvature', 'normals', 'size'):
        x = occluded_inputs(clouds, te_i, group)
        f = image_scores(model, clouds, te_i, t, x=x).numpy()
        columns[f'f_no_{group}'] = f
        occlusion[group] = {'c_strat': stratified_auc(test.pcr, b1 + alpha * f, strata),
                            'mean_abs_delta_f': float(np.abs(f - f_full).mean())}
        print(group, occlusion[group], flush=True)
    occlusion['b1_only'] = {'c_strat': stratified_auc(test.pcr, b1, strata)}
    occlusion['sd_f_full'] = float(f_full.std())
    test.assign(**columns).to_csv(args.out / 'test_scores.csv', index=False)
    att, grads = attributions(model, clouds, te_i, t)
    np.savez_compressed(args.out / 'test_points.npz', key=test.key.to_numpy(), attention=att.astype(np.float16),
                        **{f'gx_{g}': a.astype(np.float16) for g, a in grads.items()})
    summary = {'outer': OUTER, 'run': RUN, 'config': CONFIG, 'C': C, 'alpha': alpha, 'training': info,
               'agreement': agreement, 'occlusion': occlusion, 'test_patients': int(len(test)),
               'torch': torch.__version__, 'device': 'cpu'}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
