# PGO training and benchmarks

`gen_training.py` writes the mixed race corpus that trains the profile-guided
engine builds. Two splits and a benchmark list land in `work/`, which is ignored:

| File | Contents |
|---|---|
| `work/training.jsonl` | 126 requests over 42 setups, 3 seeds each. Every course distance from 1000 m to 3600 m, both surfaces, fields of 9, 12 and 18 runners, the app mob presets, six CM preset conditions, every ground, weather and season. |
| `work/holdout.jsonl` | 26 requests over 13 setups with other courses, conditions and builds, at 2 seeds each. |
| `work/bench.json` | Eight single-setup cases for `bench_worker.py`: mob, CM, 18-runner and 12-runner, in each split. |
| `work/manifest.json` | Counts, coverage, seed bases and SHA-256 of every file and input. |

Every line embeds the merged skill table because the worker has no per-session
table. That makes `training.jsonl` about 63 MB, so the split is generated, not
committed. Generation takes a few seconds and two runs produce identical bytes.

## Build the PGO worker

```powershell
C:\Python314\python bench/pgo/gen_training.py
C:\Python314\python tools/build_pgo.py --inputs bench/pgo/work/training.jsonl `
  --features fast-alloc --train-binary --train-native `
  --output target/pgo/race_engine_rs_v2.exe --library-output target/pgo/globalsim.dll
```

`--train-binary` adds the `binary-v1` output path, `--train-native` exercises
the prepared library. Training the corpus takes about 5 s. The two full engine
builds take about 100 s together on 20 logical cores.

## Parity gate

`run.ps1 -SkipBuild` keeps a prebuilt candidate worker and still rebuilds the
reference drivers from source. Copy the PGO worker into the path the build stage
reads:

```powershell
Copy-Item target/pgo/race_engine_rs_v2.exe target/release/race_engine_rs_v2.exe
pwsh -File bench/parity/run.ps1 -Soak -SkipBuild -AppRepo <app worktree>
```

## Interleaved timing

Build a plain worker, keep both binaries outside `target/release`, then run ten
ABBA rounds over the bench cases:

```powershell
C:\Python314\python bench/pgo/bench_worker.py `
  --plain target/pgo/bench/plain.exe --pgo target/pgo/race_engine_rs_v2.exe
```

Each round sends every case to plain, a second plain process, PGO, PGO, the
second plain process and plain. The second plain process measures the
same-binary noise floor. Results are per-seed milliseconds after the request and
full-frame reply, and the report lands in `work/bench-report.json`.

## Retraining

The training set changes when the app presets, course table, skill table or
generator change. Retrain after a material engine change, a Rust or LLVM
upgrade, a change to the tables in `bench/parity/tables/`, or a change to
`gen_training.py`. Compare `work/manifest.json` between runs to see which input
moved. Deleting `work/` forces regeneration on the next build.
