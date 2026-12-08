#!/usr/bin/env python
"""Preflight: every corpus setup must prepare and run one seed without error.

Runs each distinct setup through one worker, results-only, and prints the error
text when the engine rejects a request. Run this after regenerating the corpus.

  python bench/parity/check_corpus.py --engine <race_engine_rs_v2.exe>
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', required=True)
    parser.add_argument('--setups', default=os.path.join(common.CORPUS, 'setups.jsonl'))
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()

    engine = common.find_executable(args.engine)
    setups = common.load_setups(args.setups)
    workers = {}

    def worker_for(mode):
        if mode not in workers:
            workers[mode] = common.Worker(engine, mode)
        return workers[mode]

    failures = []
    for setup_id in sorted(setups):
        setup = setups[setup_id]
        try:
            request = common.resolve_request(setup)
            table = common.table_text(setup)
            mode = 'json'
            case = {'seeds': [request.get('seed', 1234567)], 'retain_all_frames': False, 'omit_frames': True}
            line = common.worker_line(case, setup, request, table)
            worker = worker_for(mode)
            worker.send(line)
            reply = worker.reply(600)
            value = json.loads(reply)
            if 'error' in value:
                failures.append((setup_id, value['error']))
        except Exception as exc:
            failures.append((setup_id, repr(exc)))
            for worker in workers.values():
                try:
                    worker.close()
                except Exception:
                    pass
            workers.clear()
        if (len(failures) + 1) % 25 == 0:
            print(f'  checked {len(failures)} failures so far', flush=True)
    for worker in workers.values():
        worker.close()

    print(f'{len(setups)} setups checked, {len(failures)} failed')
    for setup_id, error in failures:
        print(f'  {setup_id}: {error}')
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
