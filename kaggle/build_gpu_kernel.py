"""Writes the Kaggle GPU kernel for B5 and B6 (kaggle/gpu_run.py with the build record embedded) and
kernel-metadata.json: private, 2 x T4, Internet on for B5's ViT weights, with the private bundle dataset (uploaded after
the licence check) and the crops kernel's output attached.

Run: python kaggle/build_gpu_kernel.py --username <user> --out <empty folder>, then kaggle kernels push -p <folder>
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cgmr.common import git_commit  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--username', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    changes = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', 'kaggle/gpu_run.py'],
                             capture_output=True, text=True).stdout.strip()
    build = {'git_commit': git_commit(), 'uncommitted_changes': bool(changes)}
    source = (REPO / 'kaggle' / 'gpu_run.py').read_text(encoding='utf-8')
    assert source.count('BUILD = None') == 1
    slug = 'cgmrnet-v2-gpu-b5-b6'
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'gpu_run.py').write_text(source.replace('BUILD = None', f'BUILD = {build!r}'), encoding='utf-8')
    meta = {'id': f'{args.username}/{slug}', 'title': slug, 'code_file': 'gpu_run.py', 'language': 'python',
            'kernel_type': 'script', 'is_private': 'true', 'enable_gpu': 'true', 'enable_tpu': 'false',
            'enable_internet': 'true', 'machine_shape': 'NvidiaTeslaT4',
            'dataset_sources': [f'{args.username}/cgmrnet-v2-tensors'], 'competition_sources': [],
            'kernel_sources': [f'{args.username}/cgmrnet-v2-features-crops'], 'model_sources': []}
    (args.out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out}: {slug}, commit {build['git_commit']}{' + uncommitted changes' if changes else ''}")


if __name__ == '__main__':
    main()
