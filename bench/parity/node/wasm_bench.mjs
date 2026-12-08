// Prepared-handle benchmark for the real wasm pkg in Node.
//
// Mirrors workerCore.ts: register the course geometry and the session skill
// table once, prepare one handle, then time `run_compact` (or `run_compact_field`
// / `run`) seed by seed. Prints one JSON line of timings.
//
// node bench/parity/node/wasm_bench.mjs <config.json>
// config: { pkgDir, geometryDir, requestPath, tableFile|null, mode, track,
//           second, distance, seeds: [..], warmup: n }

import fs from 'fs';
import path from 'path';
import { pathToFileURL } from 'url';

const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const mod = await import(pathToFileURL(path.join(cfg.pkgDir, 'globalsim_wasm.js')).href);
const init = mod.default ?? mod.init;
await init(fs.readFileSync(path.join(cfg.pkgDir, 'globalsim_wasm_bg.wasm')));

const request = JSON.parse(fs.readFileSync(cfg.requestPath, 'utf8'));
mod.register_geometry(request.courseId, fs.readFileSync(path.join(cfg.geometryDir, `${request.courseId}.json`), 'utf8'));
if (cfg.tableFile) mod.set_skill_table(fs.readFileSync(cfg.tableFile, 'utf8'));

const preparedAt = performance.now();
const race = new mod.PreparedRace(JSON.stringify(request));
const prepareMs = performance.now() - preparedAt;

const times = [];
let outBytes = 0;
const seeds = cfg.seeds;
const warmup = cfg.warmup ?? 5;
for (let index = 0; index < seeds.length; index += 1) {
	const seed = seeds[index];
	const started = performance.now();
	let text;
	if (cfg.mode === 'field') text = race.run_compact_field(seed, cfg.track ?? '', cfg.second ?? -1, cfg.distance ?? 0);
	else if (cfg.mode === 'run') text = race.run(seed);
	else text = race.run_compact(seed, cfg.track ?? '', cfg.second ?? -1, cfg.distance ?? 0);
	const elapsed = performance.now() - started;
	if (index >= warmup) {
		times.push(elapsed);
		outBytes += text.length;
	}
}
race.free();

const sorted = [...times].sort((a, b) => a - b);
const n = sorted.length;
const mean = sorted.reduce((a, b) => a + b, 0) / n;
const pick = (q) => sorted[Math.min(n - 1, Math.max(0, Math.round((n - 1) * q)))];
const variance = sorted.reduce((a, b) => a + (b - mean) ** 2, 0) / n;
console.log(JSON.stringify({
	mode: cfg.mode ?? 'compact',
	n,
	prepare_ms: prepareMs,
	mean_ms: mean,
	median_ms: pick(0.5),
	p10_ms: pick(0.1),
	p90_ms: pick(0.9),
	stddev_ms: Math.sqrt(variance),
	min_ms: sorted[0],
	max_ms: sorted[n - 1],
	out_bytes_per_seed: outBytes / n,
	wasm_bytes: fs.statSync(path.join(cfg.pkgDir, 'globalsim_wasm_bg.wasm')).size
}));
