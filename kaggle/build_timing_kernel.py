"""Writes the Kaggle script kernel for the synthetic timing check: timing.py (kaggle/timing_check.py with cgmr/ and
the protocol embedded; no patient data) and kernel-metadata.json (private, 2 x T4, Internet on for the ViT weights).

Run: python kaggle/build_timing_kernel.py --username <kaggle user> --out <folder>, then kaggle kernels push -p <folder>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timing_check  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--username', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = Path(timing_check.__file__).read_text(encoding='utf-8')
    assert source.count('CODE_ZIP = None') == 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'timing.py').write_text(source.replace('CODE_ZIP = None', f"CODE_ZIP = '{timing_check.code_zip()}'"),
                                        encoding='utf-8')
    meta = {'id': f'{args.username}/cgmrnet-v2-timing-check', 'title': 'cgmrnet-v2 timing check',
            'code_file': 'timing.py', 'language': 'python', 'kernel_type': 'script', 'is_private': 'true',
            'enable_gpu': 'true', 'enable_tpu': 'false', 'enable_internet': 'true', 'machine_shape': 'NvidiaTeslaT4',
            'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    (args.out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out}: timing.py ({(args.out / 'timing.py').stat().st_size // 1024} KB), kernel-metadata.json")


if __name__ == '__main__':
    main()
