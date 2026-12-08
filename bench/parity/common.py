"""Shared pieces for the parity comparers.

Request resolution, worker framing, exact-byte diffing and a timeout-safe pipe
reader. Imported by compare_worker.py, compare_prepared.py and compare_compact.py.
"""

import copy
import gzip
import hashlib
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CORPUS = os.path.join(HERE, 'corpus')
TABLES = os.path.join(HERE, 'tables')
ARTIFACTS = os.path.join(HERE, 'artifacts', 'baseline')

TABLE_PATHS = {
    'merged': os.path.join(TABLES, 'skills-merged.json'),
    'v70': os.path.join(REPO, 'data', 'v70-skill-data.json'),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path):
    rows = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_setups(path=None):
    return {row['id']: row for row in load_jsonl(path or os.path.join(CORPUS, 'setups.jsonl'))}


def load_cases(path=None, kind=None):
    rows = load_jsonl(path or os.path.join(CORPUS, 'cases.jsonl'))
    if kind:
        rows = [row for row in rows if row['kind'] == kind]
    return rows


def read_fixture(name):
    path = os.path.join(REPO, 'tests', 'fixtures', name)
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)['input']


def resolve_request(setup):
    """The setup's request as a fresh object, plus its skillData table path."""
    if 'request' in setup:
        return copy.deepcopy(setup['request'])
    if 'request_file' in setup:
        path = os.path.join(REPO, setup['request_file'])
        with open(path, encoding='utf-8') as handle:
            for index, line in enumerate(handle, start=1):
                if index == setup['request_line']:
                    return json.loads(line)
        raise KeyError(f"{setup['request_file']}:{setup['request_line']}")
    if 'fixture' in setup:
        return read_fixture(setup['fixture'])
    raise KeyError(setup['id'])


def table_text(setup):
    name = setup.get('table')
    if not name:
        return None
    with open(TABLE_PATHS[name], encoding='utf-8') as handle:
        # The worker reads one request per line, so the embedded table must not
        # keep the file's trailing newline.
        return handle.read().strip()


def seed_list(case, request):
    if case.get('seeds') is not None:
        return list(case['seeds'])
    return [request.get('seed', 0)]


def worker_line(case, setup, request, table):
    """One input line for the worker, including the sampling keys."""
    request = copy.deepcopy(request)
    if case.get('retain_all_frames') is not None:
        request['retainAllFrames'] = bool(case['retain_all_frames'])
    if case.get('seeds') is not None:
        request['seeds'] = list(case['seeds'])
        if case.get('threads') is not None:
            request['threads'] = case['threads']
        if case.get('omit_frames'):
            request['omitFrames'] = True
    if case.get('drop_field'):
        request.pop(case['drop_field'], None)
    if case.get('malformed'):
        return case['malformed'] + '\n'
    text = json.dumps(request, separators=(',', ':'), ensure_ascii=False)
    if table is not None:
        assert '"skillData"' not in text, setup['id']
        text = '{' + '"skillData":' + table + ',' + text[1:]
    return text + '\n'


class LineReader:
    """Reader thread plus queue, so a stalled engine cannot block the comparer."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.queue = queue.Queue()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            for line in self.pipe:
                self.queue.put(line)
        except Exception as exc:  # pragma: no cover - defensive
            self.error = exc
        finally:
            self.queue.put(None)

    def get(self, timeout):
        item = self.queue.get(timeout=timeout)
        if item is None:
            raise EOFError('engine closed its output')
        return item


class PacketReader:
    def __init__(self, pipe):
        self.pipe = pipe
        self.queue = queue.Queue()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _read_exact(self, count):
        chunks = []
        remaining = count
        while remaining:
            chunk = self.pipe.read(remaining)
            if not chunk:
                raise EOFError(f'engine closed after {count - remaining} of {count} bytes')
            chunks.append(chunk)
            remaining -= len(chunk)
        return b''.join(chunks)

    def _run(self):
        try:
            while True:
                header = self._read_exact(32)
                if header[:8] != b'GSIMRP01':
                    raise ValueError(f'bad packet magic {header[:8]!r}')
                meta_len = int.from_bytes(header[8:16], 'little')
                payload_len = int.from_bytes(header[24:32], 'little')
                body = self._read_exact(meta_len + payload_len)
                self.queue.put(header + body)
        except EOFError:
            pass
        except Exception as exc:  # pragma: no cover - defensive
            self.error = exc
        finally:
            self.queue.put(None)

    def get(self, timeout):
        item = self.queue.get(timeout=timeout)
        if item is None:
            raise EOFError('engine closed its output')
        return item


def stderr_drainer(pipe, sink):
    def run():
        try:
            for line in pipe:
                if len(sink) < 200:
                    sink.append(line)
        except Exception:
            pass
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return sink


class Worker:
    def __init__(self, exe, mode, replay_worker=False):
        env = dict(os.environ)
        env['GLOBALSIM_OUTPUT'] = 'binary-v1' if mode == 'binary' else 'json'
        if replay_worker:
            env['GLOBALSIM_REPLAY_WORKER'] = '1'
        self.mode = mode
        self.stderr = []
        self.process = subprocess.Popen(
            [exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env, bufsize=1 << 20)
        stderr_drainer(self.process.stderr, self.stderr)
        # Do not wrap Popen's buffered stdout in another BufferedReader: the
        # last reply can stay stuck in the inner buffer. A 1 MiB Popen buffer
        # keeps readline fast for multi-MB replies.
        stream = self.process.stdout
        self.reader = PacketReader(stream) if mode == 'binary' else LineReader(stream)

    def send(self, text):
        self.process.stdin.write(text.encode('utf-8'))
        self.process.stdin.flush()

    def reply(self, timeout):
        return self.reader.get(timeout)

    def close(self):
        try:
            self.process.stdin.close()
        except Exception:
            pass
        try:
            self.process.wait(timeout=10)
        except Exception:
            self.process.kill()
            self.process.wait(timeout=10)
        return self.process.returncode


def json_first_diff(left, right):
    """First differing path between two JSON values, or None when equal."""
    if type(left) is not type(right):
        return {'path': '$', 'left': type(left).__name__, 'right': type(right).__name__}
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left:
                return {'path': f'$.{key}', 'left': '<absent>', 'right': repr(right[key])[:200]}
            if key not in right:
                return {'path': f'$.{key}', 'left': repr(left[key])[:200], 'right': '<absent>'}
            found = json_first_diff(left[key], right[key])
            if found:
                found['path'] = f'$.{key}' + found['path'][1:]
                return found
        return None
    if isinstance(left, list):
        for index in range(min(len(left), len(right))):
            found = json_first_diff(left[index], right[index])
            if found:
                found['path'] = f'$[{index}]' + found['path'][1:]
                return found
        if len(left) != len(right):
            return {'path': '$', 'left': f'length {len(left)}', 'right': f'length {len(right)}'}
        return None
    if left != right:
        return {'path': '$', 'left': repr(left)[:200], 'right': repr(right)[:200]}
    return None


def diff_json_bytes(left, right):
    try:
        left_value = json.loads(left)
        right_value = json.loads(right)
    except Exception:
        limit = min(len(left), len(right))
        for index in range(limit):
            if left[index] != right[index]:
                return {'kind': 'raw-byte', 'offset': index,
                        'left': left[max(0, index - 40):index + 40].decode('utf-8', 'replace'),
                        'right': right[max(0, index - 40):index + 40].decode('utf-8', 'replace')}
        return {'kind': 'raw-length', 'left': len(left), 'right': len(right)}
    found = json_first_diff(left_value, right_value)
    if not found:
        return {'kind': 'equal-parsed-bytes-differ', 'left_len': len(left), 'right_len': len(right)}
    return {'kind': 'json', **found}


def diff_binary_bytes(left, right):
    if left[:8] != right[:8]:
        return {'kind': 'magic', 'left': left[:8], 'right': right[:8]}
    meta_len = int.from_bytes(left[8:16], 'little')
    left_frames = int.from_bytes(left[16:20], 'little')
    right_frames = int.from_bytes(right[16:20], 'little')
    left_horses = int.from_bytes(left[20:24], 'little')
    right_horses = int.from_bytes(right[20:24], 'little')
    if (left_frames, left_horses) != (right_frames, right_horses):
        return {'kind': 'header', 'left': [left_frames, left_horses], 'right': [right_frames, right_horses]}
    left_meta = left[32:32 + meta_len]
    right_meta = right[32:32 + meta_len]
    if left_meta != right_meta:
        detail = diff_json_bytes(left_meta, right_meta)
        return {'kind': 'metadata', **detail}
    stride = 8 + left_horses * 48
    payload = left_frames * stride
    left_payload = left[32 + meta_len:32 + meta_len + payload]
    right_payload = right[32 + meta_len:32 + meta_len + payload]
    if len(left_payload) != len(right_payload):
        return {'kind': 'payload-length', 'left': len(left_payload), 'right': len(right_payload)}
    if left_payload == right_payload:
        return {'kind': 'packet-bytes-differ-outside-checks'}
    for offset in range(0, len(left_payload), 8):
        if left_payload[offset:offset + 8] != right_payload[offset:offset + 8]:
            record = offset // stride
            within = offset % stride
            if within < 8:
                field = 't'
                runner = -1
            else:
                runner = (within - 8) // 48
                field = ['pos', 'speed', 'hp', 'lane', 'rushing', 'blocker'][((within - 8) % 48) // 8]
            return {'kind': 'frame', 'frame': record, 'runner': runner, 'field': field,
                    'left': left_payload[offset:offset + 8].hex(),
                    'right': right_payload[offset:offset + 8].hex()}
    return {'kind': 'unknown'}


def diff_reply(left, right, mode):
    if left == right:
        return None
    return diff_binary_bytes(left, right) if mode == 'binary' else diff_json_bytes(left, right)


def find_executable(path):
    if os.path.isfile(path):
        return path
    for name in (path + '.exe', path):
        if os.path.isfile(name):
            return name
    raise FileNotFoundError(path)


def fmt_seconds(value):
    return f'{value:.3f}s'


def now():
    return time.perf_counter()


def write_report(path, report):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write('\n')


def stderr_tail(worker, limit=1200):
    text = b''.join(worker.stderr[-6:]).decode('utf-8', 'replace')
    return text[-limit:]
