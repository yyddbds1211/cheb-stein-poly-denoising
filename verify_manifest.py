"""Verify bidirectional 1-to-1 SHA-256 manifest coverage. Uses only Python's standard library."""
from pathlib import Path
import hashlib
import re
import os
import sys


def main():
    root = Path(__file__).resolve().parent
    manifest_path = root / 'SHA256SUMS.txt'
    if not manifest_path.is_file():
        print('Missing SHA256SUMS.txt', file=sys.stderr)
        return 1

    seen = {}
    seen_lower = set()
    problems = []

    for lineno, line in enumerate(manifest_path.read_text(encoding='utf-8').splitlines(), 1):
        if '  ' not in line:
            problems.append(f'line:{lineno}:format')
            continue
        want, name = line.split('  ', 1)
        norm_parts = name.split('/')
        if (
            not re.fullmatch(r'[0-9a-f]{64}', want)
            or '\\' in name
            or name.startswith('/')
            or not name
            or any(p in ('', '.', '..') for p in norm_parts)
            or name == 'SHA256SUMS.txt'
            or name in seen
            or name.lower() in seen_lower
        ):
            problems.append(name or f'line:{lineno}')
            continue
        seen[name] = want
        seen_lower.add(name.lower())

    actual = set()
    def files():
        for base, dirs, names in os.walk(root):
            folder = Path(base)
            if folder == root:
                dirs[:] = [d for d in dirs if d not in ('.git', 'generated')]
                names = [n for n in names if n != '.git']
            for name in dirs:
                if (folder / name).is_symlink():
                    problems.append('symlink:' + str(folder / name))
            for name in names:
                yield folder / name

    for p in files():
        rel = p.relative_to(root).as_posix()
        parts = rel.split('/')
        if '__pycache__' in parts and p.suffix == '.pyc':
            continue
        if p.is_symlink():
            problems.append(f'symlink:{rel}')
            continue
        if p.is_file():
            if rel == 'SHA256SUMS.txt':
                continue
            actual.add(rel)

    missing = sorted(set(seen) - actual)
    extra = sorted(actual - set(seen))
    for name in missing:
        problems.append(f'missing:{name}')
    for name in extra:
        problems.append(f'unlisted:{name}')

    for name in sorted(set(seen) & actual):
        file_path = (root / name).resolve()
        if not file_path.is_relative_to(root) or not file_path.is_file():
            problems.append(f'invalid:{name}')
            continue
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if digest != seen[name]:
            problems.append(f'mismatch:{name}')

    if problems or not seen:
        print('Invalid, missing, unlisted, modified, or duplicated entries:', problems, file=sys.stderr)
        return 1
    print('SHA-256 bidirectional checks passed for', len(seen), 'files.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
