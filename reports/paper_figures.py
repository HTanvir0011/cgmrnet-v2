"""The paper's figures (protocol section 10), from the frozen analyses' outputs; nothing is refitted.

  1 pipeline              the study design as a block diagram
  2 geometry              the 3D pipeline, with one example tumour's surface profiles (Method 4's input)
  3 icc                   ICC(3,1) of the 20 shape features under the seven robustness settings
  4 calibration_decision  calibration (deciles) and decision curves, final pipeline against B1, outer folds

Not made: attention painted on meshes. Method 4's runs kept predictions and embeddings, not network weights or
per-point attention, so it would need a model retrained for the figure (DECISIONS).
Run: python reports/paper_figures.py  -> <output-dir>/paper/figures/<name>.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgmr.common import base_args  # noqa: E402
from cgmr.geometry import CHANNELS, MAPS  # noqa: E402

# the dataviz skill's validated light palette: series in fixed order, text tokens, one sequential blue ramp
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, RULE, FILL = '#0b0b0b', '#52514e', '#8a8984', '#d9d8d3', '#f0efec'
RAMP = LinearSegmentedColormap.from_list('blue', ['#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'savefig.dpi': 300,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white'})
SETTINGS = {'mamamia-expert_remesh07_close2': 'Remesh 0.7 mm', 'mamamia-expert_remesh15_close2': 'Remesh 1.5 mm',
            'mamamia-expert_smooth0_close2': 'No smoothing', 'mamamia-expert_smooth30_close2': '30 smoothing steps',
            'mamamia-expert_erode1_close2': 'Mask eroded 1 voxel', 'mamamia-expert_dilate1_close2': 'Mask dilated 1 voxel',
            'mamamia-auto_default_close2': 'Automatic mask'}


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)


def box(ax, x, y, w, h, text, edge=MUTED, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012', fc=FILL, ec=edge,
                                lw=1.6 if edge != MUTED else 0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=6.6, color=INK,
            fontweight='bold' if bold else 'normal', linespacing=1.3)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8, color=INK2, lw=0.8))


def pipeline(out):
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    h = 0.13
    representations = [(0.02, 'Baselines B2-B9\nsize, radiomics,\nshape, 2D ViT,\n3D CNN, MRI-CORE', MUTED),
                       (0.21, 'Method 2\nhabitats and\n3D shells', MUTED),
                       (0.40, 'Method 4\nkinetic profiles\nacross the surface', BLUE),
                       (0.59, 'Both\nMethods 2 and 4\ntrained together', MUTED)]
    box(ax, 0.02, 0.86, 0.74, h, 'Pretreatment DCE-MRI (pre-contrast, early and late phases)\n'
                                 'with the expert tumour mask (MAMA-MIA)')
    box(ax, 0.80, 0.86, 0.18, h, 'Clinical model B1\nage, race, HR, HER2,\nchemotherapy class')
    for x, text, edge in representations:
        box(ax, x, 0.64, 0.17, h, text, edge)
        arrow(ax, x + 0.085, 0.86, x + 0.085, 0.64 + h)
        arrow(ax, x + 0.085, 0.64, x + 0.085, 0.43 + h)
    arrow(ax, 0.89, 0.86, 0.89, 0.43 + h)
    box(ax, 0.02, 0.43, 0.96, h, "Each image model adds an image score to B1's frozen logit (FiLM on HR and HER2; B5 and B6 "
                                 'image only).\nE1 stacks the seven image models (non-negative weights, an offset per '
                                 'trial and subtype).')
    box(ax, 0.15, 0.23, 0.70, h, 'Final pipeline, chosen in each split from inner validation:\n'
                                 'the best C_strat among Method 2, Method 4, Both and E1')
    arrow(ax, 0.5, 0.43, 0.5, 0.23 + h)
    for x, text in ((0.02, 'Primary test (H1)\nnested CV (5 outer x 4 inner),\n1,427 patients, C_strat vs B1'),
                    (0.35, 'Leave one trial out (H2)\ntrain on two trials,\ntest on the third'),
                    (0.68, 'External test (H2)\nNACT-Pilot, 64 patients,\nopened once')):
        box(ax, x, 0.02, 0.30, h, text)
        arrow(ax, 0.5, 0.23, x + 0.15, 0.02 + h)
    save(fig, out, 'fig1_pipeline')


def example_key(root):
    """An I-SPY2 tumour of median volume with a clean mesh (no patient ID is shown)."""
    shape = pd.read_csv(root / 'geometry' / 'mamamia-expert_default_close2' / 'shape_features.csv')
    cohort = pd.read_csv(root / 'tables' / 'cohort.csv')
    shape = shape.merge(cohort[['key', 'trial']], on='key')
    part = shape[(shape.trial == 'ispy2')].dropna(subset=['volume_mm3'])
    return int(part.iloc[(part.volume_mm3 - part.volume_mm3.median()).abs().argsort().iloc[0]].key)


def geometry(root, out):
    feats = np.load(root / 'geometry' / 'mamamia-expert_default_close2' / 'surface_profiles' /
                    f'{example_key(root)}.npz')['features'].astype(float)
    col = {c: i for i, c in enumerate(CHANNELS)}
    fig = plt.figure(figsize=(7.2, 4.4))
    grid = fig.add_gridspec(3, 3, width_ratios=[1.0, 1.4, 1.0], hspace=0.65, wspace=0.45)
    ax = fig.add_subplot(grid[:, 0]); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    steps = ['Expert mask\n(header spacing, mm)', 'Largest component,\ncavities filled,\n2 mm closing',
             'Marching cubes,\nrepair, 1 mm remesh,\nTaubin smoothing', 'Mesh QA: watertight,\nmanifold, volume,\ntopology']
    for i, text in enumerate(steps):
        y = 0.80 - i * 0.2
        box(ax, 0.02, y, 0.96, 0.14, text)
        if i:
            arrow(ax, 0.5, y + 0.2, 0.5, y + 0.14)
    for i, text in enumerate(['Shape\n(B7)', 'Shells\n(M2)', 'Profiles\n(M4)']):
        box(ax, 0.02 + i * 0.33, 0.02, 0.3, 0.12, text, BLUE if 'M4' in text else MUTED)
        arrow(ax, 0.5, 0.20, 0.17 + i * 0.33, 0.14)
    ax.set_title('a  Geometry pipeline', loc='left')
    p = feats[:, [col['p_x'], col['p_y'], col['p_z']]]
    ax3 = fig.add_subplot(grid[:, 1], projection='3d')
    sc = ax3.scatter(*p.T, c=feats[:, col['washin_+0']], cmap=RAMP, s=6, linewidths=0)
    ax3.set_box_aspect(np.ptp(p, axis=0), zoom=1.6); ax3.set_axis_off()
    cb = fig.colorbar(sc, ax=ax3, orientation='horizontal', shrink=0.6, pad=0.0, aspect=30)
    cb.set_label('Wash-in at the surface (d = 0)', color=INK2); cb.outline.set_edgecolor(RULE)
    ax3.set_title('b  Surface points, one tumour', loc='left')
    d = [-4, -2, 0, 2, 4, 6, 8]
    for i, (m, label) in enumerate(zip(MAPS, ('Wash-in', 'Washout', 'SER'))):
        a = fig.add_subplot(grid[i, 2])
        v = feats[:, [col[f'{m}_{x:+d}'] for x in d]]
        a.fill_between(d, *np.percentile(v, [25, 75], axis=0), color=BLUE, alpha=0.18, lw=0)
        a.plot(d, np.median(v, axis=0), color=BLUE, lw=2, marker='o', ms=3)
        a.axvline(0, color=MUTED, lw=0.8, ls='--')
        a.set_ylabel(label); a.set_xticks(d)
        a.grid(axis='y', color=RULE, lw=0.5)
        if i == 0:
            a.set_title('c  Median and IQR along the normals', loc='left')
            a.text(-0.3, a.get_ylim()[1], 'margin', color=INK2, fontsize=7, va='bottom', ha='right')
        if i == 2:
            a.set_xlabel('Distance from the surface (mm; negative inside)')
    save(fig, out, 'fig2_geometry')


def icc(root, out):
    stable_file = root / 'robustness' / 'mamamia-expert_default_close2' / 'stable_features.json'
    stable = set(pd.read_json(stable_file, typ='series')['features'])
    t = pd.read_csv(root / 'robustness' / 'mamamia-expert_default_close2' / 'icc.csv')
    m = t.pivot(index='feature', columns='perturbation', values='icc')[list(SETTINGS)]
    m = m.loc[sorted(m.index, key=lambda f: (f not in stable, f))]
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    im = ax.imshow(m.to_numpy(), cmap=RAMP, vmin=0.2, vmax=1.0, aspect='auto')
    for (r, c), v in np.ndenumerate(m.to_numpy()):
        ax.text(c, r, f'{v:.2f}', ha='center', va='center', fontsize=6.5, color='white' if v > 0.7 else INK)
    ax.set_xticks(range(len(SETTINGS)), list(SETTINGS.values()), rotation=35, ha='right')
    ax.set_yticks(range(len(m)), [f'{f}{" *" if f in stable else ""}' for f in m.index])
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label('ICC(3,1)', color=INK2); cb.outline.set_edgecolor(RULE)
    ax.set_title('Shape-feature robustness on 200 patients (* stable: ICC >= 0.75 in every setting, used by B7)',
                 loc='left', fontsize=8)
    save(fig, out, 'fig3_icc')


def calibration_decision(root, out):
    pred = pd.read_csv(root / 'primary_test' / 'predictions.csv')
    curve = pd.read_csv(root / 'secondary' / 'decision_curve.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    a.plot([0, 0.8], [0, 0.8], color=MUTED, lw=0.8, ls='--')
    for column, colour, label in (('p', BLUE, 'Final pipeline'), ('p_b1', ORANGE, 'B1 clinical model')):
        bins = pd.qcut(pred[column], 10, labels=False, duplicates='drop')
        g = pred.groupby(bins).agg(x=(column, 'mean'), y=('pcr', 'mean'))
        a.plot(g.x, g.y, color=colour, lw=2, marker='o', ms=4, label=label)
    a.set(xlabel='Predicted pCR probability (decile mean)', ylabel='Observed pCR rate', xlim=(0, 0.8), ylim=(0, 0.8))
    a.set_title('a  Calibration, outer folds', loc='left'); a.grid(color=RULE, lw=0.5)
    a.legend(frameon=False, loc='upper left')
    b.axhline(0, color=MUTED, lw=0.8)
    for column, colour, label in (('final', BLUE, 'Final pipeline'), ('B1', ORANGE, 'B1'),
                                  ('treat_all', AQUA, 'Treat all')):
        b.plot(curve.threshold, curve[column], color=colour, lw=2, label=label)
    b.set(xlabel='Threshold probability', ylabel='Net benefit', xlim=(0.1, 0.6), ylim=(-0.05, 0.25))
    b.set_title('b  Decision curves', loc='left'); b.grid(color=RULE, lw=0.5)
    b.legend(frameon=False, loc='upper right')
    b.text(0.595, -0.004, 'Treat none', color=INK2, fontsize=7, ha='right', va='top')
    fig.tight_layout()
    save(fig, out, 'fig4_calibration_decision')


def main():
    args = base_args(__doc__).parse_args()
    root, out = args.output_dir, args.output_dir / 'paper' / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    pipeline(out)
    geometry(root, out)
    icc(root, out)
    calibration_decision(root, out)
    print(f'wrote 4 figures to {out}')


if __name__ == '__main__':
    main()
