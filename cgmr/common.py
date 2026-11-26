"""Paths, seeding and run locking shared by every script, on the laptop and on Kaggle."""
import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))


def base_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-root', type=Path,
                        default=Path('/kaggle/input/cgmrnet-v2-tensors' if ON_KAGGLE else 'C:/BDCL/data'))
    parser.add_argument('--output-dir', type=Path,
                        default=Path('/kaggle/working' if ON_KAGGLE else 'C:/BDCL/outputs'))
    return parser


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _finite(value):
    # json cannot hold NaN; an undefined metric is written as null.
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(_finite(value), indent=2, allow_nan=False, default=str), encoding='utf-8')
    tmp.replace(path)


def protocol_sha256(path):
    """SHA-256 with LF line endings, so the stamp matches the committed file on any checkout (git core.autocrlf)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def code_sha256():
    digest = hashlib.sha256()
    for path in sorted((REPO / 'cgmr').rglob('*.py')):
        digest.update(path.relative_to(REPO).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def protocol_status(repo=REPO):
    """Draft until PROTOCOL.sha256 exists; once frozen, any edit to PROTOCOL.md stops every run."""
    protocol = repo / 'protocol' / 'PROTOCOL.md'
    stamp = repo / 'protocol' / 'PROTOCOL.sha256'
    current = protocol_sha256(protocol)
    if not stamp.exists():
        return {'protocol_sha256': current, 'frozen': False}
    frozen = stamp.read_text().split()[0]
    if frozen != current:
        raise RuntimeError('PROTOCOL.md changed after freezing; log a deviation and re-freeze first')
    return {'protocol_sha256': current, 'frozen': True}


def git_commit():
    try:
        out = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


def lock_run(run_dir, config):
    """Writes config.json with everything needed to trace a result back to code and protocol."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    record = dict(config, code_sha256=code_sha256(), git_commit=git_commit(),
                  started=time.strftime('%Y-%m-%dT%H:%M:%S'), **protocol_status())
    save_json(run_dir / 'config.json', record)
    return record
