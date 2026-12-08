#!/usr/bin/env python
"""Extract the app wrapper's compact-record section for a native build.

The compact functions live at the end of globalsim-wasm/src/lib.rs, after the
wasm-bindgen block, and depend only on serde_json. Copying them verbatim is what
makes the native compact strings the same strings the wasm wrapper returns.

  python bench/parity/extract_wrapper.py --app-repo <path> --ref WORKTREE --out <file>
  python bench/parity/extract_wrapper.py --app-repo <path> --ref <commit> --out <file>

Prints the sha256 of the extracted text.
"""

import argparse
import hashlib
import os
import subprocess
import sys

MARKER = 'const PACKET_MAGIC'
REQUIRED = ['pub fn compact_record', 'fn with_field', 'fn sample_tail', 'fn packet_field']


def read_source(app_repo, ref):
    if ref == 'WORKTREE':
        path = os.path.join(app_repo, 'globalsim-wasm', 'src', 'lib.rs')
        with open(path, encoding='utf-8') as handle:
            return handle.read(), f'{path} (worktree)'
    result = subprocess.run(
        ['git', '-C', app_repo, 'show', f'{ref}:globalsim-wasm/src/lib.rs'],
        capture_output=True, check=True)
    return result.stdout.decode('utf-8'), f'{app_repo} at {ref}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--app-repo', required=True)
    parser.add_argument('--ref', default='WORKTREE')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    source, origin = read_source(args.app_repo, args.ref)
    lines = source.splitlines(keepends=True)
    start = None
    for index, line in enumerate(lines):
        if MARKER in line:
            start = index
            break
    if start is None:
        print(f'error: no {MARKER!r} in {origin}', file=sys.stderr)
        return 2
    body = ''.join(lines[start:])
    for required in REQUIRED:
        if required not in body:
            print(f'error: extracted text lacks {required!r} ({origin})', file=sys.stderr)
            return 2
    digest = hashlib.sha256(body.encode('utf-8')).hexdigest()
    header = (f'// Extracted from {origin}\n'
              f'// sha256 {digest}\n')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(header + body)
    print(digest)
    return 0


if __name__ == '__main__':
    sys.exit(main())
