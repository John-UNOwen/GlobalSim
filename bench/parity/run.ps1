# Parity driver for the CPU optimisation work.
#
#   pwsh -File bench/parity/run.ps1                 # rebuild candidate, run a/b/c
#   pwsh -File bench/parity/run.ps1 -Freeze         # rebuild the frozen baseline references too
#   pwsh -File bench/parity/run.ps1 -Stage worker   # one stage only
#   pwsh -File bench/parity/run.ps1 -Jobs 12        # more parallel workers
#   pwsh -File bench/parity/run.ps1 -Soak           # plus ~22,700 soak seed-races
#
# Stages: corpus, build, worker, prepared, compact, fork, wasm, all. -Soak appends
# soak, soak-worker, soak-prepared and soak-compact.
# Exit code 0 only when every selected stage passes.

param(
  [string]$Candidate = '',
  [string]$Baseline = '',
  [string]$AppRepo = '',
  [string]$BaselineAppRef = '',
  [string]$WasmPkg = '',
  [string]$Python = 'C:\Python314\python',
  [int]$Jobs = 8,
  [string]$Stage = 'all',
  [switch]$SkipBuild,
  [switch]$RegenerateCorpus,
  [switch]$Freeze,
  [switch]$NoWasm,
  [switch]$Quick,
  [switch]$Soak,
  [switch]$KeepGoing
)

$ErrorActionPreference = 'Stop'
$parity = $PSScriptRoot
$repo = Split-Path (Split-Path $parity -Parent) -Parent
if (-not $Candidate) { $Candidate = $repo }
$sibling = Split-Path $repo -Parent
if (-not $Baseline) { $Baseline = Join-Path $sibling 'GlobalSim-cpu-opt-baseline-v2' }
if (-not $AppRepo) { $AppRepo = Join-Path $sibling 'Yet-Another-Umalator-Fork' }
$cargo = Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe'
$buildRoot = Join-Path $parity 'build'
$soakDir = Join-Path $buildRoot 'soak'
$reportDir = Join-Path $parity 'artifacts\reports'
$baselineDir = Join-Path $parity 'artifacts\baseline'
New-Item -ItemType Directory -Force -Path $reportDir, $baselineDir, $buildRoot | Out-Null

if ($Stage -eq 'all') {
  $stages = @('corpus', 'build', 'worker', 'prepared', 'compact', 'fork', 'wasm')
} else {
  $stages = $Stage.Split(',') | ForEach-Object { $_.Trim() }
}
if ($Quick) { $stages = $stages | Where-Object { $_ -ne 'wasm' } }
if ($Soak) {
  $soakOrder = @('soak', 'soak-worker', 'soak-prepared', 'soak-compact')
  $stages = @($stages | Where-Object { $soakOrder -notcontains $_ }) + $soakOrder
}

$script:results = @()
$script:startedAll = Get-Date
function Add-Result([string]$name, [bool]$ok, [string]$detail) {
  $script:results += [pscustomobject]@{ stage = $name; ok = $ok; detail = $detail }
  $status = if ($ok) { 'PASS' } else { 'FAIL' }
  Write-Host ("[{0}] {1} {2}" -f $status, $name, $detail)
}
function Invoke-Stage([string]$name, [string]$command, [string[]]$arguments) {
  Write-Host ("--- " + $name)
  # Swallow the child's stdout into the host so the function returns only the
  # exit code (every unconsumed output would become part of the return value).
  & $command @arguments 2>&1 | ForEach-Object { Write-Host $_ }
  return $LASTEXITCODE
}

function Build-BaselineEngine {
  $exe = Join-Path $Baseline 'target\release\race_engine_rs_v2.exe'
  if (Test-Path $exe) { return $exe }
  Write-Host "--- build baseline engine at $Baseline"
  Push-Location $Baseline
  try { & $cargo build --release --locked; if ($LASTEXITCODE -ne 0) { throw 'baseline build failed' } }
  finally { Pop-Location }
  if (-not (Test-Path $exe)) { throw "baseline engine missing: $exe" }
  return $exe
}

function Build-Refs([string]$variant, [string]$engine, [string]$wrapperRef) {
  $dir = Join-Path $buildRoot $variant
  $bin = Join-Path $dir 'target\release'
  foreach ($crate in @('prepared_ref', 'compact_ref', 'fork_ref')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $dir "$crate\src") | Out-Null
    Copy-Item -LiteralPath (Join-Path $parity "rust\$crate\src\main.rs") -Destination (Join-Path $dir "$crate\src\main.rs") -Force
    $toml = Get-Content -LiteralPath (Join-Path $parity "rust\$crate\Cargo.toml.in") -Raw
    $toml = $toml.Replace('__ENGINE__', ($engine -replace '\\', '/'))
    Set-Content -LiteralPath (Join-Path $dir "$crate\Cargo.toml") -Value $toml -Encoding utf8
  }
  $workspace = @"
[workspace]
members = ["prepared_ref", "compact_ref", "fork_ref"]
resolver = "2"

[profile.release]
opt-level = 3
lto = true
codegen-units = 1
"@
  Set-Content -LiteralPath (Join-Path $dir 'Cargo.toml') -Value $workspace -Encoding utf8

  $wrapper = Join-Path $dir 'wrapper_compact.rs'
  $digest = & $Python (Join-Path $parity 'extract_wrapper.py') --app-repo $AppRepo --ref $wrapperRef --out $wrapper
  if ($LASTEXITCODE -ne 0) { throw "wrapper extraction failed for $variant" }
  # Always invoke cargo: it fingerprints the engine sources itself, so an
  # edited (uncommitted) source is rebuilt, and an unchanged one is a no-op.
  Write-Host "--- build refs ($variant) against $engine"
  $env:GLOBALSIM_WRAPPER_COMPACT = $wrapper
  & $cargo build --release --manifest-path (Join-Path $dir 'Cargo.toml')
  if ($LASTEXITCODE -ne 0) { throw "ref build failed ($variant)" }
  return @{
    prepared = (Join-Path $bin 'prepared_ref.exe')
    compact = (Join-Path $bin 'compact_ref.exe')
    fork = (Join-Path $bin 'fork_ref.exe')
    wrapper = $wrapper
    wrapperSha = $digest
  }
}

$baselineExe = $null
$candidateExe = $null
$baselineRefs = $null
$candidateRefs = $null

foreach ($step in $stages) {
  switch ($step) {
    'corpus' {
      $cases = Join-Path $parity 'corpus\cases.jsonl'
      if ($RegenerateCorpus -or -not (Test-Path $cases)) {
        & $Python (Join-Path $parity 'gen_corpus.py')
        if ($LASTEXITCODE -ne 0) { Add-Result 'corpus' $false 'generator failed'; if (-not $KeepGoing) { exit 1 } }
      }
      $manifest = Get-Content -LiteralPath (Join-Path $parity 'corpus\manifest.json') -Raw | ConvertFrom-Json
      Add-Result 'corpus' $true ("{0} setups, {1} cases, {2} worker / {3} prepared / {4} compact seed-races" -f `
        $manifest.counts.setups, $manifest.counts.cases, $manifest.counts.worker_seed_races, `
        $manifest.counts.prepared_seed_races, $manifest.counts.compact_seed_races)
    }
    'build' {
      $baselineExe = Build-BaselineEngine
      $baselineCommit = (& git -C $Baseline rev-parse HEAD).Trim()
      if ($baselineCommit -ne '1ece5b6b52845958442b10caf0cdcdb3210d1af5') {
        throw "baseline worktree must stay at 1ece5b6, found $baselineCommit"
      }
      $pinned = Join-Path $baselineDir 'baseline.json'
      if (Test-Path $pinned) {
        $record = Get-Content -LiteralPath $pinned -Raw | ConvertFrom-Json
        $workerHash = (Get-FileHash -LiteralPath $baselineExe -Algorithm SHA256).Hash.ToLower()
        if ($record.engine_sha256 -and $record.engine_sha256 -ne $workerHash) {
          throw "frozen baseline engine changed: $workerHash, recorded $($record.engine_sha256)"
        }
      }
      if (-not $SkipBuild) {
        Write-Host "--- build candidate worker at $Candidate"
        Push-Location $Candidate
        try { & $cargo build --release --locked; if ($LASTEXITCODE -ne 0) { throw 'candidate build failed' } }
        finally { Pop-Location }
      }
      $candidateExe = Join-Path $Candidate 'target\release\race_engine_rs_v2.exe'
      if (-not (Test-Path $candidateExe)) { throw "candidate engine missing: $candidateExe" }

      $pinned = Join-Path $baselineDir 'baseline.json'
      $wrapperAppRef = (& git -C $AppRepo rev-parse HEAD).Trim()
      if ($BaselineAppRef) { $wrapperAppRef = $BaselineAppRef }
      elseif (Test-Path $pinned) {
        $record = Get-Content -LiteralPath $pinned -Raw | ConvertFrom-Json
        if ($record.app_commit) { $wrapperAppRef = $record.app_commit }
      }
      $baselineRefs = Build-Refs 'baseline' $Baseline $wrapperAppRef
      $candidateRefs = Build-Refs 'candidate' $Candidate 'WORKTREE'
      $candidateCommit = (& git -C $Candidate rev-parse HEAD).Trim()
      Add-Result 'build' $true ("baseline={0} candidate={1} app-wrapper={2}" -f $baselineCommit, $candidateCommit, $baselineRefs.wrapperSha.Substring(0, 12))
    }
    'worker' {
      if (-not $candidateExe) { $candidateExe = Join-Path $Candidate 'target\release\race_engine_rs_v2.exe' }
      if (-not $baselineExe) { $baselineExe = Join-Path $Baseline 'target\release\race_engine_rs_v2.exe' }
      $out = Join-Path $reportDir 'worker.json'
      $code = Invoke-Stage 'worker parity' $Python @((Join-Path $parity 'compare_worker.py'), '--baseline', $baselineExe,
        '--candidate', $candidateExe, '--jobs', $Jobs, '--out', $out)
      $report = Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
      Add-Result 'worker' ($code -eq 0) ("{0} cases, {1} replies, {2} failed, {3:N2}s" -f $report.cases, $report.replies, $report.failed_cases, $report.elapsed_seconds)
      if ($code -ne 0 -and -not $KeepGoing) { exit 1 }
    }
    'prepared' {
      if (-not $candidateRefs) { throw 'prepared stage needs the build stage' }
      $out = Join-Path $reportDir 'prepared.json'
      $code = Invoke-Stage 'prepared-API parity' $Python @((Join-Path $parity 'compare_prepared.py'),
        '--baseline', $baselineRefs.prepared, '--candidate', $candidateRefs.prepared,
        '--jobs', $Jobs, '--out', $out)
      $report = Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
      Add-Result 'prepared' ($code -eq 0) ("{0} cases, {1} seed-runs, {2} failed, {3:N2}s" -f $report.cases, $report.records, $report.failed_cases, $report.elapsed_seconds)
      if ($code -ne 0 -and -not $KeepGoing) { exit 1 }
    }
    'compact' {
      if (-not $candidateRefs) { throw 'compact stage needs the build stage' }
      $stored = Join-Path $baselineDir 'compact.jsonl.gz'
      if ($Freeze -or -not (Test-Path $stored)) {
        Write-Host '--- freeze compact baseline'
        $code = Invoke-Stage 'freeze compact' $Python @((Join-Path $parity 'compare_compact.py'),
          '--baseline', $baselineRefs.compact, '--freeze', '--jobs', $Jobs,
          '--baseline-commit', (& git -C $Baseline rev-parse HEAD).Trim(),
          '--wrapper-sha', $baselineRefs.wrapperSha,
          '--app-commit', $wrapperAppRef,
          '--worker-sha', (Get-FileHash -LiteralPath $baselineExe -Algorithm SHA256).Hash.ToLower())
        if ($LASTEXITCODE -ne 0) { Add-Result 'compact' $false 'freeze failed'; if (-not $KeepGoing) { exit 1 } }
      }
      $out = Join-Path $reportDir 'compact.json'
      $extra = @()
      if ($Freeze) { $extra = @('--verify-baseline') }
      $code = Invoke-Stage 'compact-record parity' $Python @((Join-Path $parity 'compare_compact.py'),
        '--candidate', $candidateRefs.compact, '--baseline', $baselineRefs.compact,
        '--jobs', $Jobs, '--out', $out) + $extra
      $report = Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
      Add-Result 'compact' ($code -eq 0) ("{0} cases, {1} records, {2} failed, {3:N2}s" -f $report.cases, $report.records, $report.failed_cases, $report.elapsed_seconds)
      if ($code -ne 0 -and -not $KeepGoing) { exit 1 }
    }
    'fork' {
      if (-not $candidateRefs) { throw 'fork stage needs the build stage' }
      $stored = Join-Path $baselineDir 'fork.jsonl.gz'
      $freezeAppRef = $wrapperAppRef
      if (-not $freezeAppRef) {
        $record = Get-Content -LiteralPath (Join-Path $baselineDir 'baseline.json') -Raw | ConvertFrom-Json
        $freezeAppRef = $record.app_commit
      }
      if ($Freeze -or -not (Test-Path $stored)) {
        Write-Host '--- freeze fork baseline'
        $code = Invoke-Stage 'freeze fork' $Python @((Join-Path $parity 'compare_fork.py'),
          '--baseline', $baselineRefs.fork, '--freeze', '--jobs', $Jobs,
          '--baseline-commit', (& git -C $Baseline rev-parse HEAD).Trim(),
          '--wrapper-sha', $baselineRefs.wrapperSha, '--app-commit', $freezeAppRef,
          '--worker-sha', (Get-FileHash -LiteralPath $baselineExe -Algorithm SHA256).Hash.ToLower())
        if ($LASTEXITCODE -ne 0) { Add-Result 'fork' $false 'freeze failed'; if (-not $KeepGoing) { exit 1 } }
      }
      $out = Join-Path $reportDir 'fork.json'
      $extra = @()
      if ($Freeze) { $extra = @('--verify-baseline') }
      $code = Invoke-Stage 'fork-entry parity' $Python @((Join-Path $parity 'compare_fork.py'),
        '--candidate', $candidateRefs.fork, '--baseline', $baselineRefs.fork,
        '--jobs', $Jobs, '--out', $out) + $extra
      $report = Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
      Add-Result 'fork' ($code -eq 0) ("{0} cases, {1} records, {2} failed, {3:N2}s" -f $report.cases, $report.records, $report.failed_cases, $report.elapsed_seconds)
      if ($code -ne 0 -and -not $KeepGoing) { exit 1 }
    }
    'wasm' {
      if ($NoWasm) { Add-Result 'wasm' $true 'skipped (-NoWasm)'; break }
      if (-not $candidateExe) { $candidateExe = Join-Path $Candidate 'target\release\race_engine_rs_v2.exe' }
      $wasmArgs = @((Join-Path $parity 'compare_compact_wasm.py'),
        '--app-repo', $AppRepo, '--engine', $Candidate, '--jobs', 1,
        '--out', (Join-Path $reportDir 'wasm.json'))
      if ($WasmPkg) { $wasmArgs += @('--pkg', $WasmPkg) }
      $exit = Invoke-Stage 'wasm compact parity' $Python $wasmArgs
      if (Test-Path (Join-Path $reportDir 'wasm.json')) {
        $report = Get-Content -LiteralPath (Join-Path $reportDir 'wasm.json') -Raw | ConvertFrom-Json
        Add-Result 'wasm' ($exit -eq 0) ("{0} cases, {1} records, {2} failed" -f $report.cases, $report.records, $report.failed_cases)
      } else {
        Add-Result 'wasm' $false 'no report'
      }
      if ($exit -ne 0 -and -not $KeepGoing) { exit 1 }
    }
    'soak' {
      & $Python (Join-Path $parity 'gen_soak.py') --out-dir $soakDir
      if ($LASTEXITCODE -ne 0) {
        Add-Result 'soak' $false 'generator failed'
        if (-not $KeepGoing) { exit 1 }
        break
      }
      $manifest = Get-Content -LiteralPath (Join-Path $soakDir 'manifest.json') -Raw | ConvertFrom-Json
      Add-Result 'soak' $true ("{0} setups, {1} cases, {2} seed-races" -f `
        $manifest.counts.setups, $manifest.counts.cases, $manifest.counts.seed_races)
    }
    'soak-worker' {
      if (-not $candidateExe) { $candidateExe = Join-Path $Candidate 'target\release\race_engine_rs_v2.exe' }
      if (-not $baselineExe) { $baselineExe = Join-Path $Baseline 'target\release\race_engine_rs_v2.exe' }
      if (-not (Test-Path (Join-Path $soakDir 'cases.jsonl'))) { throw 'soak-worker needs the soak stage' }
      $out = Join-Path $reportDir 'soak-worker.json'
      $code = Invoke-Stage 'soak worker parity' $Python @((Join-Path $parity 'compare_worker.py'),
        '--baseline', $baselineExe, '--candidate', $candidateExe,
        '--cases', (Join-Path $soakDir 'cases.jsonl'), '--setups', (Join-Path $soakDir 'setups.jsonl'),
        '--jobs', $Jobs, '--out', $out)
      $report = Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
      Add-Result 'soak-worker' ($code -eq 0) ("{0} cases, {1} replies, {2} failed, {3:N2}s" -f `
        $report.cases, $report.replies, $report.failed_cases, $report.elapsed_seconds)
      if ($code -ne 0 -and -not $KeepGoing) { exit 1 }
    }
    'soak-prepared' {
      if (-not $candidateRefs) { throw 'soak-prepared needs the build stage' }
      $soakJobs = [Math]::Min($Jobs, 4)
      $out = Join-Path $reportDir 'soak-prepared.json'
      $code = Invoke-Stage 'soak prepared-API parity' $Python @((Join-Path $parity 'compare_prepared.py'),
        '--baseline', $baselineRefs.prepared, '--candidate', $candidateRefs.prepared,
        '--cases', (Join-Path $soakDir 'cases.jsonl'), '--setups', (Join-Path $soakDir 'setups.jsonl'),
        '--jobs', $soakJobs, '--out', $out)
      $report = Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
      Add-Result 'soak-prepared' ($code -eq 0) ("{0} cases, {1} seed-runs, {2} failed, {3:N2}s" -f `
        $report.cases, $report.records, $report.failed_cases, $report.elapsed_seconds)
      if ($code -ne 0 -and -not $KeepGoing) { exit 1 }
    }
    'soak-compact' {
      if (-not $candidateRefs) { throw 'soak-compact needs the build stage' }
      $out = Join-Path $reportDir 'soak-compact.json'
      $code = Invoke-Stage 'soak compact parity' $Python @((Join-Path $parity 'compare_compact.py'),
        '--baseline', $baselineRefs.compact, '--candidate', $candidateRefs.compact, '--live',
        '--cases', (Join-Path $soakDir 'cases.jsonl'), '--setups', (Join-Path $soakDir 'setups.jsonl'),
        '--jobs', $Jobs, '--out', $out)
      $report = Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
      Add-Result 'soak-compact' ($code -eq 0) ("{0} cases, {1} records, {2} failed, {3:N2}s" -f `
        $report.cases, $report.records, $report.failed_cases, $report.elapsed_seconds)
      if ($code -ne 0 -and -not $KeepGoing) { exit 1 }
    }
    default { throw "unknown stage $step" }
  }
}

$elapsed = ((Get-Date) - $script:startedAll).TotalSeconds
$failed = @($script:results | Where-Object { -not $_.ok })
Write-Host ''
Write-Host ("==== {0}: {1} stage(s) passed, {2} failed, total {3:N2}s ====" -f `
  ($(if ($failed.Count) { 'FAIL' } else { 'PASS' })), ($script:results.Count - $failed.Count), $failed.Count, $elapsed)
foreach ($result in $script:results) {
  Write-Host ("  {0,-9} {1,-9} {2}" -f $result.stage, ($(if ($result.ok) { 'PASS' } else { 'FAIL' })), $result.detail)
}
if ($failed.Count) { exit 1 }
