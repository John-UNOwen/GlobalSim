# CPU parity and benchmark tools

Frozen reference for the CPU optimisation work. Every stage compares the
candidate engine against the baseline commit `1ece5b6` byte for byte: worker
replies, prepared-API packets, the app wrapper's compact strings and the fork
entry's replies.

## Run everything

```powershell
pwsh -File bench/parity/run.ps1
```

The first run needs the frozen baseline worktree and builds everything. A warm
run rebuilds the candidate and reruns the comparisons.

| Stage | Compares | Corpus | Warm runtime |
|---|---|---|---|
| corpus | checks the generated case list | 147 setups, 541 cases | 0.1 s |
| build | candidate worker, native reference drivers, wasm pkg | | 2 s warm, about 2 min cold |
| worker | every worker reply, JSON text and binary packets | 405 cases, 3102 replies | 7.9 s |
| prepared | `run` and `run_reduced` JSON and binary packets | 76 cases, 348 seed-runs | 1.8 s |
| compact | `run_compact` / `run_compact_field` / `run_compact_gated` strings | 56 cases, 556 records | 0.8 s |
| fork | `run_fork` and `run_fork_gated` reply envelopes and records | 4 cases, 15 records | 0.2 s |
| wasm | every compact and fork string from the real wasm pkg in Node | 55 compact and 4 fork cases, 563 records | 5 s warm, about 35 s cold |
| soak | generates the soak corpus | 18 setups, 138 cases | 0.4 s |
| soak-worker | worker replies over the soak corpus | 65 cases, 18,370 replies | 38 s |
| soak-prepared | `run` and `run_reduced` packets over the soak corpus | 42 cases, 1,000 seed-runs | 7 s |
| soak-compact | compact strings, baseline driver vs candidate driver | 31 cases, 3,350 records | 14 s |

A full warm run takes about 50 s. The stages themselves take about 15 s, the rest
is the build stage checking the worker and both reference workspaces (three
drivers each).
From an empty `bench/parity/build` it takes about 2.5 min because the native
reference drivers and the wasm pkg are rebuilt. A release build of the candidate
engine adds about 40 to 80 s when its `target/` is empty.

`PASS` on every line and exit code 0 mean byte identity everywhere. Reports land
in `bench/parity/artifacts/reports/`.

Flags: `-Jobs N` (parallel workers, default 8), `-Stage worker,prepared`,
`-Freeze` (re-freeze the baseline references), `-RegenerateCorpus`, `-SkipBuild`,
`-NoWasm`, `-KeepGoing` (continue after a failed stage), `-Soak`, `-Candidate <dir>`,
`-Baseline <dir>`, `-AppRepo <dir>`, `-BaselineAppRef <commit>` (the app commit
whose wrapper is the reference, default the app worktree HEAD).

## Soak

```powershell
pwsh -File bench/parity/run.ps1 -Soak
```

`-Soak` appends four stages that run about 22,700 seed-races through the same
comparers: 18,370 worker replies, 1,000 prepared packets and 3,350 compact
records. The cases come from `gen_soak.py`, which builds 18 fields with a fixed
seed: app-like mob fields at 1,000 m to 3,600 m, retail-v77 fields of 9 to 18
runners and non-retail fields (about 4,800 of the seed-races use the non-retail
path). Seeds are random, so the rare race events (rushing, blocking, healers,
late-race conditions) appear many times. A warm soak adds about 60 s.

The soak files are generated under `build/soak`, so they are not committed.
`soak-compact` compares the two reference drivers directly (`--live`) because the
frozen compact strings only cover the regular corpus.

## What each stage does

### Worker parity

`compare_worker.py` feeds the same request line to a baseline worker and a
candidate worker and compares every reply byte for byte. Each shard keeps both
processes alive, so repeated setups also exercise the worker's prepared-setup
cache. JSON replies are compared as text and parsed only after a mismatch, to
name the first differing field. Binary packets are compared by header, metadata
text and frame record, reporting the first differing frame, runner and column.

### Prepared API parity

`compare_prepared.py` runs `prepared_ref` for both engines: `run` and
`run_reduced`, JSON replies and complete `GSIMRP01` packets. The binary packets
cover every float64 frame value. This is the parity check for prepared
many-seed work.

### Compact-record parity

`compare_compact.py` runs `compact_ref`, which calls `run_reduced`,
`Simulation::into_binary`, then the app wrapper's own `compact_record` /
`with_field` code, extracted from `globalsim-wasm/src/lib.rs` at build time. The
baseline strings are frozen in `artifacts/baseline/compact.jsonl.gz`, so a later
rewritten wrapper is compared against the original bytes, not against a rebuild
of the baseline. `--freeze` re-creates the file and records the engine, app and
wrapper hashes in `artifacts/baseline/baseline.json`.

### Fork-entry parity

`compare_fork.py` runs `fork_ref`, which calls `PreparedRace::run_fork` or
`run_fork_gated` exactly as the app wrapper's `run_fork_compact` does (capture
frames, reduced replies), builds every record with the same extracted
`compact_record`, and prints the wrapper's reply envelope: seed, race count, the
incumbent record without the ghost tick keys, and one row per variant with its
fork tick, copied flag, fallback reason and record. The envelope text, record
strings included, is frozen in `artifacts/baseline/fork.jsonl.gz` and compared
byte for byte. The four cases cover a fork at one and two changed skills, a copy
(no changed skill fires) and a fallback (a change at tick 0), in plain and gated
form.

### Wasm compact parity

`compare_compact_wasm.py` builds the app's `globalsim-wasm` crate against the
candidate engine (the app repo is only copied, never edited) with `wasm-pack`,
loads the pkg in Node, and compares `run_compact`, `run_compact_field`,
`run_compact_gated` and `run_fork_compact` output with the frozen strings.
Requests that use the bundled skill table are skipped here because the
wrapper's session table cannot be cleared, so native compact parity covers those
two cases.

## Freeze the baseline

```powershell
git -C <engine repo> worktree add --detach ../GlobalSim-cpu-opt-baseline-v2 1ece5b6
pwsh -File bench/parity/run.ps1 -Freeze -AppRepo <app worktree> \
  -BaselineAppRef 0f309e2f68f9619d2b42e72f65ea860cf7385fdb
```

The frozen baseline worker is
`GlobalSim-cpu-opt-baseline-v2/target/release/race_engine_rs_v2.exe` (sha256
`ff1f8a83efdebf28a55b7a5670ac91ec7d3b6a77202dfd2e7a4ffb7fc8f2bacf`). The build
stage refuses to run if the baseline worktree is not at `1ece5b6` or if the
worker hash no longer matches `artifacts/baseline/baseline.json`. The d02d2d8
worktree `GlobalSim-cpu-opt-baseline` stays as it is for the old branch.

`artifacts/baseline/baseline.json` records the baseline commit, the app commit
`0f309e2f68f9619d2b42e72f65ea860cf7385fdb` whose wrapper produced the strings,
the wrapper source sha256
`bb67df2ac764b43719c07b9c1032d18aa508ead83a0eba85db63169330e0bb3d`, the stored
compact file (255,406 bytes, sha256
`b1a7ced4ac4af77ed1b31e3a6f6bb0644363e967976363c1fe99d651ceee6b9a`, 556
records) and a `fork` block for the fork-entry file (17,106 bytes, sha256
`ee7110b67b21b85704169663e5ed80ad2fc46f837db7c1f9dbf2734dbbac4622`, 15
records). `--freeze --verify-baseline` also rebuilds both baseline references
and checks they still reproduce the stored records.

## Corpus

`gen_corpus.py` writes `corpus/setups.jsonl`, `corpus/cases.jsonl` and
`corpus/manifest.json` from files in this repository and two app tables in
`tables/`. The generator seed is fixed (`20261207`), so two runs produce
identical bytes. `manifest.json` records the generator seed, counts, coverage,
the rack of skills that covers every effect pair, and hashes of every input.

Coverage:

- 30 retail-v77 setups (all `experimentalRetail*` switches) and the two app mob
  preset fields, 14 non-retail setups, 12 `examples/*.jsonl` requests and all 85
  `tests/fixtures` inputs, including the unresolved practice case.
- 3 retail setups with `ghostSkills` (two or three ghosts, one entry with an
  explicit `order`) plus the four fork cases over them, so the ghost would-fire
  ticks, the owned first-fire ticks and every fork path reach the compact and
  wasm stages.
- Field sizes 1 to 9, 10, 12, 14, 16 and 18. Every course distance from 1000 m to
  3600 m, both surfaces, all four ground conditions, all four weathers and all
  five seasons.
- Skill loadouts drawn from the app's merged table: 20 of its 20 effect types
  and all 10 target types, plus uniques (level 1 to 6, `isUnique`), debuffs,
  healer and lane skills, random-activation skills, `pairedRandomStreams`,
  team `teamId` fields, `fans` / `careerWins` / `teamRank`, `traceConservePower`,
  `wisdomChecks: false`, `singleMode`, `experimentalRetailStartup`.
- Cases cover JSON and `binary-v1`, full frames, `retainAllFrames: false`
  (sparse), `omitFrames`, `seeds` arrays, `threads` 1/4/0,
  `GLOBALSIM_REPLAY_WORKER=1`, single requests, recoverable error replies and
  prepared/compact variants with `second_player_index`, `trackSkillId`,
  `distance` 0 and course length, field records and gated runs.

Regenerate with `python bench/parity/gen_corpus.py`, then validate that every
setup prepares:

```powershell
C:\Python314\python bench/parity/check_corpus.py --engine <baseline exe>
```

## Perturbation self-test

The harness was checked against a deliberate change: one value in the retail
RNG seed state (`state[55]=previous;` became
`state[55]=previous.wrapping_add(1);`) in a scratch worktree at the candidate
commit. The three stages that read full replies failed as required, with the
first differing field reported:

| Stage | Result | First reported difference |
|---|---|---|
| worker | FAIL, 10 failures (the report cap) | binary frame 406, runner 0, `lane`, one bit |
| prepared | FAIL, 10 of 348 seed-runs | binary frame 406, runner 0, `lane`, one bit |
| compact | FAIL, 10 of 556 records | `$.finishTimeRaw`, 61.78233337402344 against 61.782352447509766 |
| fork | PASS, 15 records | the draw moves no field the fork envelope carries |

The fork stage was checked on its own: the variant fork tick raised by one in a
fresh scratch worktree fails it (10 of 15 records, first difference `$.races` 3
against 4) while the compact stage still passes, so the fork comparison is live
and specific. Evidence: `artifacts/perturbation/selftest.json`, with the four
reports from each run next to it.

## Baseline speed

```powershell
$env:UMALATOR_APP = '<app repo>'
C:\Python314\python bench/parity/bench.py --label baseline --engine .
```

The run takes about 2 minutes including the native and wasm builds. Native
numbers reuse output buffers across seeds and report preparation separately,
like the app. Worker numbers use a persistent worker: `single` sends one request
per seed, `batch` one `seeds` request. Wasm numbers come from the real
`globalsim-wasm` pkg in Node. Full data, including p10/p90 and allocation
counts, is in `artifacts/bench/baseline.json`.

The tables below were measured on the d02d2d8 baseline and do not carry the four
commits between d02d2d8 and 1ece5b6. The v2 base and the candidate measured the
same way are in `artifacts/bench/v2-base-a.json`, `v2-base-a2.json`,
`v2-cand-b.json` and `v2-cand-b2.json`, run in ABBA order with two runs each
side.

Native prepared API, single thread, 9-runner app mob field (8 preset runners
with 22 skills each plus one player), mean of 80 seeds, two repetitions:

| Mode | 2000 m (10504) | 2500 m (10506) | 18 runners (retail-13) | v77 example |
|---|---:|---:|---:|---:|
| `run_json` | 8.05 ms | 9.96 ms | 13.47 ms | 5.44 ms |
| `run_binary` | 6.91 ms | 8.56 ms | 11.11 ms | 4.45 ms |
| `reduced_binary` | 6.73 ms | 8.40 ms | 10.96 ms | 4.46 ms |
| `compact` (app hot path) | 6.83 ms | 8.50 ms | 11.44 ms | 4.49 ms |

Median, p10 and p90 stay within about 4% of the mean. Compact allocates 11,476
times per seed at 2000 m and 8,551 at 18 runners; `reduced_binary` allocates
10,522.

Persistent worker, results-only and full frames (mean per seed):

| Workload | `omitFrames` single | `omitFrames` batch | full frames single | full frames batch |
|---|---:|---:|---:|---:|
| mob 2000 m | 6.52 ms | 6.12 ms | 9.37 ms | 8.09 ms |
| v77 example | 4.32 ms | 4.14 ms | 8.04 ms | 6.93 ms |
| 18 runners | 10.53 ms | 9.86 ms | not measured | not measured |

Real wasm pkg in Node, `run_compact` (or `run` for the example), mean over 40
seeds after warmup:

| Workload | mean | median | p90 | prepare |
|---|---:|---:|---:|---:|
| mob 2000 m | 8.86 ms | 8.74 ms | 9.42 ms | 5.9 ms |
| mob 2500 m | 10.95 ms | 10.86 ms | 11.34 ms | 6.0 ms |
| v77 example, `run` | 7.77 ms | 7.25 ms | 9.30 ms | 13.5 ms |

Interleaved ABBA of the v2 base (`1ece5b6`) against `wip/cpu-opt-v2`, mean of
the two runs each side. Both were built with the app's `wasm-opt -O4` pkg and
the same bench tool. Every row moved the same way, from -1.3% to -5.1%.

| Group | Base | Candidate | Delta |
|---|---:|---:|---:|
| native, sum of the per-workload means (19 rows) | 154.89 ms | 150.88 ms | -2.59% |
| wasm, sum of the per-workload means (3 rows) | 26.97 ms | 26.31 ms | -2.46% |

Run-to-run spread on the same binary was 0.84% (base A1 against A2) and 1.07%
(candidate B1 against B2). Compact allocations per seed fell 22.9% on the
2000 m mob field, 20.2% on the 2500 m field and 13.5% on the 18-runner field,
and rose 3.5% on the 1-runner v77 example, where the interned cooldown key list
is built for a very short race.

## Profile

```powershell
$env:UMALATOR_APP = '<app repo>'
C:\Python314\python bench/parity/profile.py --label baseline --engine .
```

`samply` needs the Windows Performance Toolkit (`xperf`) and administrator
rights here, and `wpr`/ETW also need elevation. `profile.py` therefore builds
`rust/profile_native`, which samples in-process: a sampler thread suspends the
workload thread, reads RIP/RSP, walks the stack with dbghelp, and stores samples
in a preallocated buffer without locks. Release builds keep a PDB (`debug = 1`),
so frames resolve to Rust function names.

Output: top functions by self and inclusive share, and a phase split where each
sample is attributed to the deepest frame that matches a phase, so the phases
sum to 100%. Raw data, including stack signatures, is in
`artifacts/profile/baseline.json`.

Phase split for the 9-runner app field at 2000 m (compact path, 7,967 samples
over 2,713 races):

| Phase | Share |
|---|---:|
| physics / hp / spurt | 29.03% |
| skills | 22.54% |
| field update / pacemaker | 14.71% |
| lane / overtaking | 9.09% |
| allocator / memory | 8.67% |
| frame capture | 6.08% |
| tick loop other | 4.28% |
| per-seed setup | 2.80% |
| output encoding (packet + compact) | 1.73% |
| other | 1.07% |

The same field at 2500 m and the v77 example show the same order: physics 30.6%
and 31.5%, skills 22.8% and 5.9%, field update 16.0% and 20.6%. JSON encoding
costs 16.8% for the full-frame example reply and 1.7% on the compact path.

## Layout

```
bench/parity/
  run.ps1                  driver: rebuild, run every stage, print PASS/FAIL
  gen_corpus.py            deterministic corpus generator
  check_corpus.py          preflight: every setup prepares and runs
  common.py                request resolution, worker pipes, byte diffs
  compare_worker.py        stage a
  compare_prepared.py      stage b
  compare_compact.py       stage c and the baseline freeze
  compare_compact_wasm.py  stage c and the fork entry through wasm in Node
  compare_fork.py          stage d, the fork entry's reply envelopes
  extract_wrapper.py       pulls the wrapper's compact section for native builds
  wasm_pkg.py              builds the app wrapper against a chosen engine
  bench.py                 native, worker and wasm speed
  profile.py               in-process sampling profile and phase split
  tables/                  app merged skill table and mob presets (with hashes)
  corpus/                  generated setups, cases and manifest
  artifacts/baseline/      frozen compact and fork strings and baseline metadata
  artifacts/reports/       last run of each stage
  artifacts/perturbation/  self-test evidence
  artifacts/bench/         speed measurements
  artifacts/profile/       profile data
  rust/prepared_ref/       prepared-API reference driver
  rust/compact_ref/        compact-record reference driver
  rust/fork_ref/           fork-entry reference driver
  rust/bench_native/       prepared/compact benchmark
  rust/profile_native/     in-process sampler
  node/                    compact-record and benchmark drivers for the pkg
  build/                   ignored scratch build trees
```
