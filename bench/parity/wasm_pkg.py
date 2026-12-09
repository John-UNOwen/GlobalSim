"""Build the app's wasm wrapper (globalsim-wasm) against a chosen engine.

The app crate itself is never modified: its sources are copied into
bench/parity/build/wasm/<label>/ and only the engine path in Cargo.toml changes.
Output: the wasm-pack pkg directory.
"""

import os
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BUILD = os.path.join(HERE, 'build', 'wasm')
ENGINE_DEP = re.compile(r'path\s*=\s*"[^"]*vendor/GlobalSim"')


def engine_fingerprint(engine):
    """Source state of the engine crate: path, size and mtime of every source.

    The pkg must be rebuilt when any engine source changes, not only when its
    Cargo.toml does. Sorted, so the token is stable across directory orders.
    """
    paths = [os.path.join(engine, 'Cargo.toml'), os.path.join(engine, 'Cargo.lock')]
    for root, _dirs, names in os.walk(os.path.join(engine, 'src')):
        paths.extend(os.path.join(root, name) for name in names if name.endswith('.rs'))
    parts = []
    for path in sorted(paths):
        if not os.path.exists(path):
            continue
        stat = os.stat(path)
        parts.append('%s:%d:%d' % (os.path.relpath(path, engine), stat.st_size,
                                   stat.st_mtime_ns))
    return ';'.join(parts)


def prebuilt(path):
    """Validate and return a pkg directory built elsewhere, such as a PGO pkg."""
    pkg = os.path.abspath(path)
    for name in ('globalsim_wasm.js', 'globalsim_wasm_bg.wasm'):
        if not os.path.isfile(os.path.join(pkg, name)):
            raise RuntimeError('prebuilt pkg missing %s' % os.path.join(pkg, name))
    return pkg


def build(app_repo, engine, label='candidate', force=False):
    engine = os.path.abspath(engine)
    target = os.path.join(BUILD, label)
    source = os.path.join(target, 'globalsim-wasm')
    pkg = os.path.join(source, 'pkg')
    stamp = os.path.join(target, 'stamp.txt')
    wrapper = os.path.join(app_repo, 'globalsim-wasm', 'src', 'lib.rs')
    inputs = [wrapper,
              os.path.join(app_repo, 'globalsim-wasm', 'Cargo.toml'),
              os.path.join(app_repo, 'globalsim-wasm', 'Cargo.lock'),
              os.path.join(app_repo, 'globalsim-wasm', '.cargo', 'config.toml')]
    token = '|'.join([
        engine,
        engine_fingerprint(engine),
    ] + [f'{path}:{int(os.path.getmtime(path))}:{int(os.path.getsize(path))}'
         for path in inputs if os.path.exists(path)])
    if not force and os.path.exists(stamp) and os.path.isdir(pkg):
        with open(stamp, encoding='utf-8') as handle:
            if handle.read().strip() == token:
                return pkg
    os.makedirs(source, exist_ok=True)
    shutil.copy2(os.path.join(app_repo, 'globalsim-wasm', 'Cargo.toml'), os.path.join(source, 'Cargo.toml'))
    for name in ('Cargo.lock',):
        lock = os.path.join(app_repo, 'globalsim-wasm', name)
        if os.path.exists(lock):
            shutil.copy2(lock, os.path.join(source, name))
    os.makedirs(os.path.join(source, 'src'), exist_ok=True)
    shutil.copy2(wrapper, os.path.join(source, 'src', 'lib.rs'))
    # Cargo config carries the target features the app builds with. The parity
    # pkg must use the same ones.
    config_dir = os.path.join(app_repo, 'globalsim-wasm', '.cargo')
    if os.path.isdir(config_dir):
        shutil.copytree(config_dir, os.path.join(source, '.cargo'), dirs_exist_ok=True)
    cargo_toml = os.path.join(source, 'Cargo.toml')
    with open(cargo_toml, encoding='utf-8') as handle:
        text = handle.read()
    text, count = ENGINE_DEP.subn('path = "%s"' % engine.replace('\\', '/'), text)
    if count != 1:
        raise RuntimeError(f'expected one engine dependency in {cargo_toml}, found {count}')
    with open(cargo_toml, 'w', encoding='utf-8') as handle:
        handle.write(text)

    wasm_pack = os.path.join(os.environ['USERPROFILE'], '.cargo', 'bin', 'wasm-pack.exe')
    cargo_bin = os.path.join(os.environ['USERPROFILE'], '.cargo', 'bin')
    if not os.path.exists(wasm_pack):
        wasm_pack = shutil.which('wasm-pack') or 'wasm-pack'
    env = dict(os.environ)
    env['PATH'] = cargo_bin + os.pathsep + env.get('PATH', '')
    command = [wasm_pack, 'build', '--target', 'web', '--release', '--out-dir', 'pkg']
    result = subprocess.run(command, cwd=source, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env)
    if result.returncode != 0:
        # wasm-opt is downloaded on first use; without network the plain build
        # still produces a usable pkg for output comparison.
        retry = command + ['--no-opt']
        result = subprocess.run(retry, cwd=source, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env)
    if result.returncode != 0:
        raise RuntimeError('wasm-pack failed:\n' + result.stdout[-3000:] + '\n' + result.stderr[-3000:])
    with open(stamp, 'w', encoding='utf-8') as handle:
        handle.write(token)
    return pkg

