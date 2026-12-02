#!/usr/bin/env python3
"""Install the bundled Lychee-FD Python additions over matching vLLM binaries."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    version = importlib.metadata.version('vllm')
    if version.split('+')[0] != '0.6.5':
        raise RuntimeError('Lychee-FD requires vLLM 0.6.5 plus its bundled multi-head additions')
    source = ROOT / 'third_party/models/Lychee-FD/source/third_party/vllm/vllm'
    spec = importlib.util.find_spec('vllm')
    if spec is None or not spec.origin:
        raise RuntimeError('Run this installer with the isolated Lychee Python interpreter')
    target = Path(spec.origin).parent
    if (source / '_custom_ops.py').read_bytes() != (target / '_custom_ops.py').read_bytes():
        raise RuntimeError('The bundled fork and installed CUDA operator wrapper differ; install matching vLLM binaries first')
    backup = Path(sys.prefix) / 'mubench_install_receipts/lychee_vllm_before'
    receipt = []
    for src in sorted(source.rglob('*.py')):
        rel = src.relative_to(source)
        dst = target / rel
        raw = src.read_bytes()
        if dst.is_file() and dst.read_bytes() == raw:
            continue
        previous = hashlib.sha256(dst.read_bytes()).hexdigest() if dst.is_file() else None
        saved = backup / rel
        if dst.is_file() and not saved.exists():
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, saved)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        cache = dst.parent / '__pycache__'
        if cache.is_dir():
            for pyc in cache.glob(dst.stem + '.*.pyc'):
                pyc.unlink()
        receipt.append({'file': str(rel), 'before_sha256': previous, 'after_sha256': hashlib.sha256(raw).hexdigest()})
    from vllm import SamplingParams
    SamplingParams(multihead_sampling=True)
    result = {'source': str(source), 'target': str(target), 'vllm_version': version, 'cuda_operator_wrapper_identical': True, 'multihead_sampling_verified': True, 'changed_files': receipt}
    record = Path(sys.prefix) / 'mubench_install_receipts/lychee_vllm_overlay.json'
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'vllm_version': version, 'multihead_sampling_verified': True, 'changed_files': len(receipt), 'receipt': str(record)}))

if __name__ == '__main__':
    main()
