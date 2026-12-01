"""Data figures for the Breast Cancer Research manuscript, from the frozen outputs (nothing refitted).

Springer artwork rules: Arial 8 pt at final size; full width 160 mm or one column 76 mm (the sn-jnl two-column
text block); vector PDF with TrueType fonts embedded, plus a 600-dpi PNG; NPG colours with the final pipeline always
red, and a marker shape as well as a colour for every series; no titles inside the images (captions are in the text).

  Fig3_discrimination   dC_strat against B1 (all models) and against B2 (size), and C_strat by trial and subtype
  Fig4_calibration      calibration by deciles and decision curves (final pipeline and B1), one column
  Fig5_xai              attention and attributions on two test tumours, occlusion, score against size, embeddings
  FigS1_icc             ICC(3,1) of the 20 shape features under the seven robustness settings (supplement)
  FigS2_ablations       Method 4's ablations and robustness variants against its lambda = 0 run (supplement)
  FigS3_transfer        leave-one-trial-out and NACT-Pilot dC_strat, with the within-trial estimate (supplement)

Run: python reports/bcr_figures.py --out C:/BDCL/paper_BCR/latex [--only Fig3_discrimination ...]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgmr.geometry import CHANNELS  # noqa: E402

RED, CYAN, TEAL, NAVY, SALMON, GREYBLUE, LTEAL, DRED, BROWN, BEIGE = (
    '#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#8491B4', '#91D1C2', '#DC0000', '#7E6148', '#B09C85')
INK, INK2, GRID = '#000000', '#404040', '#D9D9D9'
SEQ = LinearSegmentedColormap.from_list('npg_seq', [NAVY, CYAN, LTEAL, SALMON, RED, DRED])
DIV = LinearSegmentedColormap.from_list('npg_div', [NAVY, CYAN, '#F2F2F2', SALMON, DRED])
MM = 1 / 25.4
FULL, COLUMN = 160 * MM, 76 * MM
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.edgecolor': INK,
    'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
    'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'legend.frameon': False, 'lines.linewidth': 1.0})
NAMES = {'B1': 'B1 clinical', 'B2': 'B2 + size', 'B3': 'B3 + radiomics', 'B5': 'B5 2D ViT', 'B6': 'B6 3D CNN',
         'B7': 'B7 + 3D shape', 'B9': 'B9 + MRI-CORE', 'M2': 'M2 habitats', 'M4': 'M4 surface network',
         'Both': 'Both (M2 + M4)', 'E1': 'Final pipeline (E1)'}


def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf', dpi=600)  # dpi applies to rasterised mesh panels only
    fig.savefig(out / f'{name}.png', dpi=600)
    plt.close(fig)
    print('wrote', name)


def label(ax, letter, x=-0.02, y=1.0):
    ax.text(x, y, f'({letter})', transform=ax.transAxes, fontsize=8.5, fontweight='bold', ha='right', va='bottom')


def forest(ax, rows, ref_lines=(0.0,), dashed=(), xlabel='', xlim=None):
    """rows: list of (label, estimate, low, high, colour, marker, filled). Top row first."""
    n = len(rows)
    for x in ref_lines:
        ax.axvline(x, color=INK2, lw=0.6)
    for x in dashed:
        ax.axvline(x, color=INK2, lw=0.6, ls=(0, (3, 2)))
    for i, (name, est, lo, hi, colour, marker, filled) in enumerate(rows):
        y = n - 1 - i
        ax.plot([lo, hi], [y, y], color=colour, lw=1.2, solid_capstyle='butt')
        ax.plot(est, y, marker=marker, ms=5.0, color=colour, mfc=colour if filled else 'white', mew=1.0, zorder=3)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, n - 0.4)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(axis='x', color=GRID, lw=0.4)
    ax.set_axisbelow(True)


def fig3(root, out):
    models = pd.read_csv(root / 'secondary' / 'models.csv')
    primary = json.loads((root / 'primary_test' / 'primary_test.json').read_text())
    b2 = pd.read_csv(root / 'gate3' / 'against_b2.csv').set_index('model')
    order = ['E1', 'M4', 'Both', 'M2', 'B2', 'B7', 'B3', 'B9', 'B6', 'B5']
    rows = []
    m = models.set_index('model') if 'model' in models else models.set_index(models.columns[0])
    for key in order:
        if key == 'E1':
            d = primary['delta_c_strat']
            est, lo, hi, p = d['estimate'], d['ci_low'], d['ci_high'], d['p']
        else:
            r = m.loc[key]
            est, lo, hi, p = r['delta'], r['ci_low'], r['ci_high'], r['p_holm']
        colour = RED if key == 'E1' else (SALMON if key == 'M4' else (TEAL if key == 'B2' else NAVY))
        marker = 'D' if key == 'E1' else ('s' if key in ('M4', 'Both', 'M2') else 'o')
        rows.append((NAMES[key], est, lo, hi, colour, marker, p < 0.05))
    fig = plt.figure(figsize=(FULL, 56 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 0.8, 0.85], wspace=1.0, left=0.185, right=0.985, bottom=0.18, top=0.93)
    a = fig.add_subplot(gs[0])
    forest(a, rows, dashed=(0.03,), xlabel='\u0394C$_{strat}$ vs B1 (95% CI)', xlim=(-0.15, 0.12))
    label(a, 'a', x=-0.66)
    b = fig.add_subplot(gs[1])
    rows_b = []
    for key, colour, marker in (('final', RED, 'D'), ('M4', SALMON, 's'), ('Both', NAVY, 's'), ('B7', NAVY, 'o')):
        r = b2.loc[key]
        rows_b.append((NAMES['E1' if key == 'final' else key], r['delta'], r['ci_low'], r['ci_high'], colour, marker, False))
    forest(b, rows_b, xlabel='\u0394C$_{strat}$ vs B2 (95% CI)', xlim=(-0.05, 0.05))
    b.set_xticks([-0.04, 0, 0.04], ['−0.04', '0', '0.04'])
    label(b, 'b', x=-1.05)
    # (c) clinical model, clinical model + size, final pipeline within each trial and subtype (paper/evidence)
    c = fig.add_subplot(gs[2])
    groups = pd.read_csv(root / 'paper' / 'evidence' / 'by_trial.csv').set_index('model')
    cats = ['Duke', 'I-SPY1', 'I-SPY2', 'HR+/HER2-', 'HER2+', 'Triple-negative', 'pooled']
    names = {'HR+/HER2-': 'HR+/HER2−', 'pooled': 'All pairs'}
    n = len(cats)
    for i, cat in enumerate(cats):
        y = n - 1 - i
        vals = [groups.loc[m, cat] for m in ('B1', 'B2', 'E1')]
        c.plot([min(vals), max(vals)], [y, y], color=GRID, lw=2.2, solid_capstyle='round', zorder=1)
        c.plot(vals[0], y, 'o', ms=4.5, color=GREYBLUE, zorder=2)
        c.plot(vals[1], y, 's', ms=4.5, color=TEAL, mfc='white', mew=1.1, zorder=3)
        c.plot(vals[2], y, 'D', ms=4.5, color=RED, zorder=4)
    c.set_yticks(range(n), [names.get(x, x) for x in cats][::-1])
    c.axhline(0.5, color=GRID, lw=0.6); c.axhline(3.5, color=GRID, lw=0.6)
    c.set_ylim(-0.6, n + 1.6)
    c.tick_params(axis='y', length=0); c.spines['left'].set_visible(False)
    c.set_xlim(0.5, 0.72); c.set_xlabel('C$_{strat}$')
    c.grid(axis='x', color=GRID, lw=0.4); c.set_axisbelow(True)
    c.legend(handles=[Line2D([], [], marker='o', ls='', color=GREYBLUE, label='B1 clinical'),
                      Line2D([], [], marker='s', ls='', color=TEAL, mfc='white', label='B2 + size'),
                      Line2D([], [], marker='D', ls='', color=RED, label='Final pipeline')],
             loc='upper right', ncol=1, handletextpad=0.1, borderaxespad=0.0, labelspacing=0.15)
    label(c, 'c', x=-0.66)
    save(fig, out, 'Fig3_discrimination')


def fig4(root, out):
    t = pd.read_csv(root / 'paper' / 'tables' / '3_ablations.csv')
    t = t[t.iloc[:, 0].str.startswith('Method 4') & t.iloc[:, 1].str.contains('A3')]
    rename = {'Method 4, S1 geometry only': ('Geometry only (S1)', 'kin'),
              'Method 4, S2 kinetics at the surface only': ('Surface kinetics only (S2)', 'kin'),
              'Method 4, S3 inner rim': ('Inner rim (S3)', 'kin'),
              'Method 4, S4 outer band': ('Outer band (S4)', 'kin'),
              'Method 4, A1 concatenation fusion': ('Concatenation fusion (A1)', 'frame'),
              'Method 4, A2 no FiLM': ('No FiLM (A2)', 'frame'),
              'Method 4, A4 image score alone': ('Image score alone (A4)', 'frame'),
              'Method 4, A5 clinical model trained jointly': ('Clinical part trained (A5)', 'frame'),
              'Method 4, S6 remesh 0.7 mm': ('Remesh 0.7 mm (S6)', 'rob'),
              'Method 4, S6 remesh 1.5 mm': ('Remesh 1.5 mm (S6)', 'rob'),
              'Method 4, S6 30 smoothing steps': ('30 smoothing steps (S6)', 'rob'),
              'Method 4, S7 automatic masks': ('Automatic masks (S7)', 'rob'),
              'Method 4, 1 mm geometry (7.5)': ('1 mm geometry', 'rob'),
              'Method 4, reference-normalised kinetics (7.5)': ('Normalised kinetics', 'rob')}
    rows = []
    for _, r in t.iterrows():
        name = r.iloc[0]
        if name not in rename:
            continue
        txt = str(r['Difference (95% CI)'])
        est = float(txt.split(' ')[0])
        lo, hi = (float(v) for v in txt[txt.index('(') + 1:txt.index(')')].split(' to '))
        rows.append((rename[name][0], est, lo, hi, rename[name][1]))
    order = [v[0] for v in rename.values()]
    rows.sort(key=lambda r: order.index(r[0]))
    style = {'kin': (RED, 'D'), 'frame': (NAVY, 'o'), 'rob': (GREYBLUE, 's')}
    fig, ax = plt.subplots(figsize=(COLUMN, 64 * MM))
    fig.subplots_adjust(left=0.47, right=0.97, bottom=0.14, top=0.98)
    forest(ax, [(n, e, l, h, *style[g], True) for n, e, l, h, g in rows],
           xlabel='\u0394C$_{strat}$ vs Method 4, \u03bb = 0', xlim=(-0.065, 0.035))
    ax.set_xticks([-0.04, -0.02, 0, 0.02], ['\u22120.04', '\u22120.02', '0', '0.02'])
    for y in (len(rows) - 4.5, len(rows) - 8.5):
        ax.axhline(y, color=GRID, lw=0.6)
    save(fig, out, 'FigS2_ablations')


def fig5(root, out):
    pred = pd.read_csv(root / 'primary_test' / 'predictions.csv')
    curve = pd.read_csv(root / 'secondary' / 'decision_curve.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLUMN, 54 * MM))  # one column: the panels share a legend on top
    fig.subplots_adjust(left=0.17, right=0.955, bottom=0.21, top=0.80, wspace=0.55)
    a.plot([0, 0.8], [0, 0.8], color=INK2, lw=0.6, ls=(0, (3, 2)))
    handles = []
    for column, colour, marker, name in (('p', RED, 'D', 'Final pipeline'), ('p_b1', GREYBLUE, 'o', 'B1 clinical')):
        bins = pd.qcut(pred[column], 10, labels=False, duplicates='drop')
        g = pred.groupby(bins).agg(x=(column, 'mean'), y=('pcr', 'mean'), n=('pcr', 'size'))
        se = np.sqrt(g.y * (1 - g.y) / g.n)
        a.errorbar(g.x, g.y, yerr=1.96 * se, color=colour, marker=marker, ms=3, lw=0.9, elinewidth=0.6, capsize=0)
        handles.append(plt.Line2D([], [], color=colour, marker=marker, ms=3, lw=1.0, label=name))
    a.set(xlabel='Predicted pCR', ylabel='Observed pCR rate', xlim=(0, 0.8), ylim=(0, 0.85),
          xticks=[0, 0.4, 0.8], yticks=[0, 0.4, 0.8])
    a.grid(color=GRID, lw=0.4); a.set_axisbelow(True)
    label(a, 'a', x=-0.18, y=1.06)
    b.axhline(0, color=INK2, lw=0.6)
    for column, colour, ls in (('treat_all', CYAN, (0, (3, 2))), ('B1', GREYBLUE, '-'), ('final', RED, '-')):
        b.plot(curve.threshold, curve[column], color=colour, ls=ls, lw=1.2)
    handles.append(plt.Line2D([], [], color=CYAN, ls=(0, (3, 2)), lw=1.2, label='Treat all'))
    b.set(xlabel='Threshold probability', ylabel='Net benefit', xlim=(0.1, 0.6), ylim=(-0.06, 0.24),
          xticks=[0.1, 0.35, 0.6], yticks=[0, 0.1, 0.2])
    b.grid(color=GRID, lw=0.4); b.set_axisbelow(True)
    b.text(0.598, -0.006, 'Treat none', color=INK2, ha='right', va='top', fontsize=7)
    label(b, 'b', x=-0.18, y=1.06)
    fig.legend(handles=handles, loc='upper center', ncol=3, bbox_to_anchor=(0.55, 1.0), handlelength=1.6,
               columnspacing=0.9, handletextpad=0.4)
    save(fig, out, 'Fig4_calibration')


def fig6(root, out):
    loto = pd.read_csv(root / 'paper' / 'tables' / '4_loto.csv')
    ext = pd.read_csv(root / 'paper' / 'tables' / '5_nact_pilot.csv').iloc[0]
    primary = json.loads((root / 'primary_test' / 'primary_test.json').read_text())['delta_c_strat']

    def parse(txt):
        txt = str(txt)
        lo, hi = (float(v) for v in txt[txt.index('(') + 1:txt.index(')')].split(' to '))
        return float(txt.split(' ')[0]), lo, hi
    rows = [('Within trials (primary)', primary['estimate'], primary['ci_low'], primary['ci_high'], RED, 'D', True)]
    names = {'I-SPY2': 'I-SPY2 held out', 'Duke': 'Duke held out', 'I-SPY1': 'I-SPY1 held out',
             'Pooled (untested)': 'Held-out trials, pooled'}
    for _, r in loto.iterrows():
        est, lo, hi = parse(r['dC_strat (95% CI)'])
        pooled = r.iloc[0].startswith('Pooled')
        rows.append((names[r.iloc[0]], est, lo, hi, NAVY, 's' if pooled else 'o', pooled))
    est, lo, hi = parse(ext['dC_strat (95% CI), descriptive'])
    rows.append(('NACT-Pilot (external)', est, lo, hi, GREYBLUE, '^', False))
    fig, ax = plt.subplots(figsize=(COLUMN, 46 * MM))
    fig.subplots_adjust(left=0.44, right=0.97, bottom=0.21, top=0.98)
    forest(ax, rows, dashed=(0.03,), xlabel='\u0394C$_{strat}$ vs B1 (95% CI)', xlim=(-0.32, 0.14))
    ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1], ['\u22120.3', '\u22120.2', '\u22120.1', '0', '0.1'])
    ax.axhline(len(rows) - 1.5, color=GRID, lw=0.6)
    ax.axhline(0.5, color=GRID, lw=0.6)
    save(fig, out, 'FigS3_transfer')


def ply(path):
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(path))
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)


def paint(ax, verts, faces, pts_xyz, values, cmap, norm, elev=20, azim=-60):
    """Mesh faces coloured by the value of their nearest surface point, with simple two-sided shading."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy.spatial import cKDTree
    centre = verts.mean(0)[::-1]
    tri = verts[faces][:, :, ::-1] - centre
    fv = values[cKDTree(pts_xyz).query(tri.mean(1))[1]]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    light = np.array([0.35, -0.45, 0.82]); light /= np.linalg.norm(light)
    rgba = cmap(norm(fv))
    rgba[:, :3] *= (0.55 + 0.45 * np.abs(normals @ light))[:, None]
    ax.add_collection3d(Poly3DCollection(tri, facecolors=rgba, edgecolors='none', rasterized=True))  # 600 dpi raster
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
    ax.set_box_aspect(hi - lo, zoom=1.2)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def fig7_xai(root, out):
    """One figure for the explanations of the retrained surface network (post hoc).
    (a) attention and attributions on two test tumours chosen without the model: in the largest test stratum, the pCR
    and the non-pCR patient closest to the stratum's median volume; (b) occlusion; (c) image score against volume;
    (d) the frozen run's embeddings."""
    from scipy.stats import spearmanr
    xai = root / 'paper' / 'xai'
    summary = json.loads((xai / 'summary.json').read_text())
    scores = pd.read_csv(xai / 'test_scores.csv')
    pts = np.load(xai / 'test_points.npz')
    cohort = pd.read_csv(root / 'tables' / 'cohort.csv')
    geometry = root / 'geometry' / 'mamamia-expert_default_close2'
    shape = pd.read_csv(geometry / 'shape_features.csv')[['key', 'volume_mm3']]
    scores = scores.merge(shape, on='key', how='left')
    stratum = scores.groupby(['trial', 'subtype']).size().idxmax()
    part = scores[(scores.trial == stratum[0]) & (scores.subtype == stratum[1])]
    picks = []
    for outcome in (1, 0):
        g = part[part.pcr == outcome]
        picks.append(g.iloc[(g.volume_mm3 - g.volume_mm3.median()).abs().argsort().iloc[0]])
    col = {c: i for i, c in enumerate(CHANNELS)}
    kin = sum(pts[f'gx_{g}'].astype(float) for g in ('kinetics', 'flags'))
    geo = sum(pts[f'gx_{g}'].astype(float) for g in ('curvature', 'normals', 'positions'))
    att = pts['attention'].astype(float)
    keys = list(pts['key'])
    idx = [keys.index(int(r.key)) for r in picks]
    # shared colour scales over the two examples, so the panels compare
    att_norm = matplotlib.colors.Normalize(vmin=np.percentile(att[idx], 2), vmax=np.percentile(att[idx], 98))
    lim = np.percentile(np.abs(np.concatenate([kin[idx].ravel(), geo[idx].ravel()])), 98)
    div_norm = matplotlib.colors.Normalize(vmin=-lim, vmax=lim)
    maps = [('Attention $a_i$', att, SEQ, att_norm), ('Kinetic attribution', kin, DIV, div_norm),
            ('Geometric attribution', geo, DIV, div_norm)]
    fig = plt.figure(figsize=(FULL, 98 * MM))
    top = fig.add_gridspec(2, 3, left=0.075, right=0.995, bottom=0.50, top=0.955, hspace=0.02, wspace=0.0)
    for r, (row, i) in enumerate(zip(picks, idx)):
        feats = np.load(geometry / 'surface_profiles' / f'{int(row.key)}.npz')['features'].astype(float)
        p = feats[:, [col['p_x'], col['p_y'], col['p_z']]]
        mm = cohort.loc[cohort.key == int(row.key), 'mama_mia_id'].iloc[0]
        verts, faces = ply(geometry / 'meshes' / f'{mm}.ply')
        for c, (title, values, cmap, norm) in enumerate(maps):
            ax = fig.add_subplot(top[r, c], projection='3d')
            paint(ax, verts, faces, p, values[i], cmap, norm)
            if r == 0:
                ax.set_title(title, pad=-2)
            if c == 0:
                ax.text2D(-0.06, 0.5, f"{'pCR' if row.pcr == 1 else 'No pCR'}\n{row.volume_mm3 / 1000:.1f} mL",
                          transform=ax.transAxes, ha='center', va='center')
    for c, (title, values, cmap, norm) in enumerate(maps):
        if c == 2:
            continue
        cax = fig.add_axes([0.13 + c * 0.40, 0.485, 0.25, 0.012])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
        cb.outline.set_linewidth(0.4); cb.ax.tick_params(length=2, pad=1)
        if c == 0:
            cb.set_label('attention weight (1 = uniform)', labelpad=1)
        else:
            cb.set_ticks([-lim, 0, lim], labels=['towards no pCR', '0', 'towards pCR'])
            cb.set_label('gradient × input (both attribution columns)', labelpad=1)
    fig.text(0.005, 0.955, '(a)', fontsize=8.5, fontweight='bold', va='top')
    bot = fig.add_gridspec(1, 3, left=0.16, right=0.935, bottom=0.095, top=0.33, wspace=0.45,
                           width_ratios=[1.0, 1.0, 1.05])
    # (b) occlusion
    b = fig.add_subplot(bot[0])
    occ = summary['occlusion']
    items = [('Full input', 'full', RED), ('Kinetics at mean', 'kinetics', SALMON), ('Flags off', 'flags', SALMON),
             ('Curvature at mean', 'curvature', NAVY), ('Normals removed', 'normals', NAVY),
             ('Size removed', 'size', TEAL), ('B1 only', 'b1_only', GREYBLUE)]
    vals = [occ[k]['c_strat'] for _, k, _ in items]
    yy = np.arange(len(items))[::-1]
    b.barh(yy, vals, color=[c for *_, c in items], height=0.62)
    for y_, v in zip(yy, vals):
        b.text(v + 0.004, y_, f'{v:.3f}', va='center')
    b.set_yticks(yy, [n for n, *_ in items]); b.tick_params(axis='y', length=0)
    lo_ = min(vals) - 0.06
    b.set_xlim(max(0.4, lo_), max(vals) + 0.07); b.set_xlabel('Test-fold C$_{strat}$')
    b.spines['left'].set_visible(False); b.grid(axis='x', color=GRID, lw=0.4); b.set_axisbelow(True)
    label(b, 'b', x=-0.62)
    # (c) image score against volume
    c_ = fig.add_subplot(bot[1])
    lv = np.log10(scores.volume_mm3 / 1000)
    for outcome, colour, marker, name in ((0, GREYBLUE, 'o', 'No pCR'), (1, RED, 'D', 'pCR')):
        m = scores.pcr == outcome
        c_.scatter(lv[m], scores.f_full[m], s=6, color=colour, marker=marker, linewidths=0, alpha=0.85, label=name)
    rho = spearmanr(lv, scores.f_full, nan_policy='omit').statistic
    ticks = [t for t in (0.3, 1, 3, 10, 30, 100) if lv.min() - 0.1 <= np.log10(t) <= lv.max() + 0.1]
    c_.set_xticks(np.log10(ticks), [f'{t:g}' for t in ticks])
    c_.set_xlabel('Tumour volume (mL)'); c_.set_ylabel('Image score $f_{img}$')
    c_.set_title(f'Spearman ρ = {rho:.2f}', fontsize=8, pad=3)
    c_.legend(loc='upper right', handletextpad=0.1, markerscale=1.5, borderaxespad=0.2, frameon=True,
              framealpha=0.9, edgecolor='none')
    c_.grid(color=GRID, lw=0.4); c_.set_axisbelow(True)
    label(c_, 'c', x=-0.3)
    # (d) the frozen run's embeddings (same split and run), PCA coloured by volume
    d = fig.add_subplot(bot[2])
    emb = np.load(root / 'runs' / 'M4' / 'primary' / 'embeddings.npz')
    sel = (emb['part'] == 'test') & (emb['outer'] == '0') & (emb['run'] == '1') & (emb['config'] == 'lam0')
    z = emb['z'][sel].astype(float)
    vol = shape.set_index('key').reindex(emb['key'][sel]).volume_mm3.to_numpy()
    z = (z - z.mean(0)) / (z.std(0) + 1e-9)
    u, s_, _ = np.linalg.svd(z, full_matrices=False)
    pc = u[:, :2] * s_[:2]
    var = s_ ** 2 / (s_ ** 2).sum()
    sc = d.scatter(pc[:, 0], pc[:, 1], c=np.log10(vol / 1000), cmap=SEQ, s=6, linewidths=0)
    d.set_xlabel(f'PC1 ({var[0]:.0%} of variance)'); d.set_ylabel(f'PC2 ({var[1]:.0%})')
    cb = fig.colorbar(sc, ax=d, pad=0.02, fraction=0.06)
    vt = [t for t in (1, 3, 10, 30) if np.nanmin(np.log10(vol / 1000)) <= np.log10(t) <= np.nanmax(np.log10(vol / 1000))]
    cb.set_ticks(np.log10(vt), labels=[str(t) for t in vt]); cb.set_label('Volume, mL', labelpad=1)
    cb.outline.set_linewidth(0.4)
    rho_pc = spearmanr(pc[:, 0], np.log10(vol), nan_policy='omit').statistic
    d.set_title(f'PC1 vs volume: ρ = {rho_pc:.2f}', fontsize=8, pad=3)
    d.grid(color=GRID, lw=0.4); d.set_axisbelow(True)
    label(d, 'd', x=-0.3)
    # E1's stacking weights are reported in the text, not drawn
    sel_w = json.loads((root / 'runs' / 'E1' / 'primary' / 'selection.json').read_text())
    weights = {k: [sel_w[o]['weights'][k] for o in sorted(sel_w)] for k in sel_w['0']['weights']}
    meta = {'stratum': list(stratum), 'keys': [int(x.key) for x in picks],
            'volumes_ml': [float(x.volume_mm3) / 1000 for x in picks], 'pcr': [int(x.pcr) for x in picks],
            'f_img_examples': [float(x.f_full) for x in picks],
            'spearman_f_vs_log_volume': float(rho), 'pc1_vs_log_volume': float(rho_pc),
            'pc_variance': [float(var[0]), float(var[1])], 'embedding_patients': int(sel.sum()),
            'mean_abs_kinetic_attr': float(np.abs(kin).sum(1).mean()), 'mean_abs_geometric_attr': float(np.abs(geo).sum(1).mean()),
            'share_geometric_attr': float(np.abs(geo).sum() / (np.abs(geo).sum() + np.abs(kin).sum())),
            'e1_weights': weights, 'test_patients': int(len(scores))}
    (out / 'Fig5_xai.json').write_text(json.dumps(meta, indent=2))
    save(fig, out, 'Fig5_xai')


SETTINGS = {'mamamia-expert_remesh07_close2': 'Remesh 0.7 mm', 'mamamia-expert_remesh15_close2': 'Remesh 1.5 mm',
            'mamamia-expert_smooth0_close2': 'No smoothing', 'mamamia-expert_smooth30_close2': '30 smoothing steps',
            'mamamia-expert_erode1_close2': 'Eroded 1 voxel', 'mamamia-expert_dilate1_close2': 'Dilated 1 voxel',
            'mamamia-auto_default_close2': 'Automatic mask'}


def figs1(root, out):
    stable = set(pd.read_json(root / 'robustness' / 'mamamia-expert_default_close2' / 'stable_features.json',
                              typ='series')['features'])
    t = pd.read_csv(root / 'robustness' / 'mamamia-expert_default_close2' / 'icc.csv')
    m = t.pivot(index='feature', columns='perturbation', values='icc')[list(SETTINGS)]
    m = m.loc[sorted(m.index, key=lambda f: (f not in stable, f))]
    fig, ax = plt.subplots(figsize=(COLUMN, 96 * MM))
    fig.subplots_adjust(left=0.40, right=0.86, bottom=0.20, top=0.99)
    im = ax.imshow(m.to_numpy(), cmap=SEQ, vmin=0.0, vmax=1.0, aspect='auto')
    for (r, c), v in np.ndenumerate(m.to_numpy()):
        ax.text(c, r, f'{v:.2f}'.replace('0.', '.'), ha='center', va='center', fontsize=6.5,
                color='white' if v < 0.35 or v > 0.85 else INK)
    ax.set_xticks(range(len(SETTINGS)), list(SETTINGS.values()), rotation=55, ha='right')
    ax.set_yticks(range(len(m)), [f.replace('_mm3', '').replace('_mm2', '').replace('_mm', '').replace('_', ' ')
                                  + (' *' if f in stable else '') for f in m.index])
    ax.tick_params(length=0)
    [sp.set_visible(False) for sp in ax.spines.values()]
    cax = fig.add_axes([0.88, 0.35, 0.025, 0.5])
    cb = fig.colorbar(im, cax=cax); cb.set_label('ICC(3,1)'); cb.outline.set_linewidth(0.4)
    save(fig, out, 'FigS1_icc')


FIGS = {'Fig3_discrimination': fig3, 'Fig4_calibration': fig5, 'FigS3_transfer': fig6, 'Fig5_xai': fig7_xai,
        'FigS1_icc': figs1, 'FigS2_ablations': fig4}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, default=Path('C:/BDCL/outputs'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', nargs='+', default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, make in FIGS.items():
        if args.only is None or name in args.only:
            make(args.root, args.out)


if __name__ == '__main__':
    main()
