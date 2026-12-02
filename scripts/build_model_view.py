#!/usr/bin/env python3
"""Build a private compatibility-code view without modifying shared checkpoint files."""
from pathlib import Path
import argparse
import json
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COPY_SUFFIXES = {'.py', '.json', '.txt', '.md', '.yaml', '.yml', '.jinja', '.jinja2'}


def build(source, destination, overlay=None):
    source = Path(source).expanduser().resolve(strict=True)
    destination = Path(destination).expanduser().absolute()
    # Resolve the parent too: a symlinked parent must not bypass containment checks.
    destination = destination.parent.resolve() / destination.name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Destination already exists; do not overwrite a model view')
    if destination == source or source in destination.parents:
        raise ValueError('Destination must be outside the shared checkpoint')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.' + destination.name + '.', dir=destination.parent))
    copies, links, patches = [], [], []
    try:
        def visit(src, dst):
            for item in sorted(src.iterdir()):
                if item.name in {'.git', '.cache', '__pycache__'}:
                    continue
                target = dst / item.name
                if item.is_dir():
                    # Asset directories are linked as data. Code directories get private copies.
                    has_code = any(item.rglob('*.py'))
                    if has_code:
                        target.mkdir(); visit(item, target)
                    else:
                        target.symlink_to(item.resolve(), target_is_directory=True); links.append(str(target.relative_to(temporary)))
                elif item.suffix.lower() in COPY_SUFFIXES:
                    shutil.copyfile(item, target); copies.append(str(target.relative_to(temporary)))
                else:
                    target.symlink_to(item.resolve()); links.append(str(target.relative_to(temporary)))
        visit(source, temporary)
        if overlay:
            for item in sorted(Path(overlay).glob('*.py')):
                target = temporary / item.name
                if target.is_symlink():
                    target.unlink()
                shutil.copyfile(item, target); patches.append(item.name)
        receipt = {'source': str(source), 'destination': str(destination), 'private_files': copies,
                   'linked_data': links, 'compatibility_files': patches, 'source_modified': False,
                   'filesystem_read_only_enforced': False,
                   'note': 'Weight symlinks do not change target permissions; use a read-only mount for kernel enforcement.'}
        (temporary / 'model_view_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        temporary.rename(destination)
        return receipt
    except BaseException:
        shutil.rmtree(temporary)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    p.add_argument('--model', required=True)
    args = p.parse_args()
    overlay = ROOT / 'adapters/native' / args.model / 'checkpoint_code'
    if Path(args.model).name != args.model or not (ROOT / 'configs/models' / (args.model + '.json')).is_file():
        p.error('Unknown model')
    result = build(args.source, args.destination, overlay if overlay.is_dir() else None)
    print(json.dumps({'destination': result['destination'], 'source_modified': False,
                      'linked_data_files': len(result['linked_data']), 'private_files': len(result['private_files'])}))


if __name__ == '__main__':
    main()
