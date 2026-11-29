"""Writes a Kaggle GPU kernel (kaggle/gpu_run.py with the jobs and the build record embedded) and kernel-metadata.json:
private, 2 x T4, with the private bundle dataset attached (uploaded after the licence check).
  --jobs b5b6: B5 and B6 side by side, with the crops kernel's output attached and Internet on for B5's ViT weights.
  --jobs m4:   Method 4's outer splits 0-2 and 3-4 side by side (one process could pass the 12 h session limit), from
               the closed surface profiles inside the bundle; Internet off.
  --jobs m4abl: Method 4's ablations A1-A5 and S1-S4 from the same profiles, four or five per T4 in turn; Internet off.
  --jobs m4s6: S6's three mesh settings, from the three S6 feature kernels' outputs (attached), so it needs no new
               bundle; Internet off.
  --jobs both: S7 (automatic masks), then Both's outer splits 3-4 on one T4 and Both's outer splits 0-2 on the other,
               from the bundle's geometry_inputs/ (S7's profiles, Method 2's habitat inputs) and closed profiles; Internet off.
  --jobs leak: the trial-leakage sensitivity analyses' Method 4 runs (ISO, REF) side by side; the iso1mm feature
               kernel's output attached, and REF's reference statistics in the bundle; Internet off.

Run: python kaggle/build_gpu_kernel.py --username <user> --jobs m4 --out <empty folder>, then kaggle kernels push -p <folder>
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cgmr.common import git_commit  # noqa: E402

KERNELS = {  # --jobs: kernel slug, jobs ([module, log, input, extra arguments]), kernels whose output is attached
    'b5b6': ('cgmrnet-v2-gpu-b5-b6', [['cgmr.b5_vit', 'b5.log', 'crops', []], ['cgmr.b6_resnet3d', 'b6.log', 'crops', []]],
             ['cgmrnet-v2-features-crops']),
    'm4': ('cgmrnet-v2-gpu-m4', [['cgmr.method4', 'm4_outers012.log', 'geometry', ['--outers', '0', '1', '2']],
                                 ['cgmr.method4', 'm4_outers34.log', 'geometry', ['--outers', '3', '4']]], []),
    # protocol 6: Method 4's ablations reuse the main run's most often chosen λ (λ = 0, chosen in 3 of 5 splits). A3 is
    # λ = 0 too, but the main run kept outer-fold predictions only at each split's chosen λ, so A3 runs as well
    'm4abl': ('cgmrnet-v2-gpu-m4-ablations', [['cgmr.method4', f'm4_{v}.log', 'geometry', ['--variant', v, '--configs', 'lam0']]
                                              for v in ('A1', 'A2', 'A3', 'A4', 'A5', 'S1', 'S2', 'S3', 'S4')], []),
    # S6, also at λ = 0: its geometry stays on Kaggle, in the S6 feature kernels' outputs, which gpu_run reads when the
    # bundle lacks a folder
    'm4s6': ('cgmrnet-v2-gpu-m4-s6', [['cgmr.method4', f'm4_S6_{g}.log', f'geometry_inputs/{g}', ['--variant', 'S6', '--configs', 'lam0']]
                                      for g in ('mamamia-expert_remesh07_close2', 'mamamia-expert_remesh15_close2',
                                                'mamamia-expert_smooth30_close2')],
             [f'cgmrnet-v2-features-s6-{s}' for s in ('remesh07', 'remesh15', 'smooth30')]),
    # S7 at λ = 0 (automatic-mask profiles in the bundle), and Both (protocol 5.5), whose halves read their own main runs'
    # inputs (the path is relative to the bundle, the jobs' cwd). Job order puts S7 and Both's shorter part on one T4
    'both': ('cgmrnet-v2-gpu-both-s7',
             [['cgmr.method4', 'm4_S7_mamamia-auto_default_close2.log', 'geometry_inputs/mamamia-auto_default_close2',
               ['--variant', 'S7', '--configs', 'lam0']]]
             + [['cgmr.both', f"both_outers{''.join(o)}.log", 'geometry',
                 ['--habitat-geometry', 'geometry_inputs/mamamia-expert_default', '--outers', *o]]
                for o in (['0', '1', '2'], ['3', '4'])], []),
    # the trial-leakage sensitivity analyses (protocol 7.5), at λ = 0 like the input ablations: the geometry built from
    # 1 mm voxels (the attached iso1mm feature kernel's output), and the closed profiles with reference-normalised
    # kinetics (the bundle's reference/kinetic_reference.csv)
    'leak': ('cgmrnet-v2-gpu-m4-leakage',
             [['cgmr.method4', 'm4_ISO.log', 'geometry_inputs/mamamia-expert_iso1mm_close2',
               ['--variant', 'ISO', '--configs', 'lam0']],
              ['cgmr.method4', 'm4_REF.log', 'geometry',
               ['--variant', 'REF', '--configs', 'lam0', '--kinetic-reference', 'reference/kinetic_reference.csv']]],
             ['cgmrnet-v2-features-iso1mm']),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--username', required=True)
    parser.add_argument('--jobs', required=True, choices=sorted(KERNELS))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    slug, jobs, kernels = KERNELS[args.jobs]
    changes = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', 'kaggle/gpu_run.py'],
                             capture_output=True, text=True).stdout.strip()
    build = {'git_commit': git_commit(), 'uncommitted_changes': bool(changes)}
    source = (REPO / 'kaggle' / 'gpu_run.py').read_text(encoding='utf-8')
    assert source.count('BUILD = None') == 1 and source.count('JOBS = None') == 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'gpu_run.py').write_text(source.replace('BUILD = None', f'BUILD = {build!r}')
                                         .replace('JOBS = None', f'JOBS = {jobs!r}'), encoding='utf-8')
    meta = {'id': f'{args.username}/{slug}', 'title': slug, 'code_file': 'gpu_run.py', 'language': 'python',
            'kernel_type': 'script', 'is_private': 'true', 'enable_gpu': 'true', 'enable_tpu': 'false',
            'enable_internet': str(args.jobs == 'b5b6').lower(), 'machine_shape': 'NvidiaTeslaT4',
            'dataset_sources': [f'{args.username}/cgmrnet-v2-tensors'], 'competition_sources': [],
            'kernel_sources': [f'{args.username}/{k}' for k in kernels], 'model_sources': []}
    (args.out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out}: {slug}, commit {build['git_commit']}{' + uncommitted changes' if changes else ''}")


if __name__ == '__main__':
    main()
