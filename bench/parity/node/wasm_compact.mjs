// Compact-record driver for the real wasm pkg in Node.
//
// Reads a jobs JSON (prepared by compare_compact_wasm.py), imports the wasm
// pkg built from the candidate engine, and prints `id <TAB> seed <TAB> record`
// lines from run_compact / run_compact_field / run_compact_gated, and the same
// lines from run_fork_compact for fork jobs.
//
// node bench/parity/node/wasm_compact.mjs <jobs.json>

import fs from 'fs';
import path from 'path';
import { pathToFileURL } from 'url';

const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const pkgDir = cfg.pkgDir;
const mod = await import(pathToFileURL(path.join(pkgDir, 'globalsim_wasm.js')).href);
const init = mod.default ?? mod.init;
await init(fs.readFileSync(path.join(pkgDir, 'globalsim_wasm_bg.wasm')));

const registered = new Set();
function ensureGeometry(courseId) {
	if (registered.has(courseId)) return;
	const text = fs.readFileSync(path.join(cfg.geometryDir, `${courseId}.json`), 'utf8');
	mod.register_geometry(courseId, text);
	registered.add(courseId);
}

function setTable(name) {
	if (!name) throw new Error('wasm compact parity needs a registered skill table for every job');
	mod.set_skill_table(fs.readFileSync(cfg.tableFiles[name], 'utf8'));
}

const jobs = [...cfg.jobs].sort((a, b) => String(a.table).localeCompare(String(b.table)));
let currentTable = null;
const out = [];
for (const job of jobs) {
	if (job.table !== currentTable) {
		setTable(job.table);
		currentTable = job.table;
	}
	const request = JSON.parse(fs.readFileSync(job.requestPath, 'utf8'));
	ensureGeometry(request.courseId);
	const race = new mod.PreparedRace(JSON.stringify(request));
	try {
		for (const seed of job.seeds) {
			const track = job.track ?? '';
			const second = job.second ?? -1;
			const distance = job.distance ?? 0;
			let text;
			try {
				if (job.kind === 'fork') {
					text = race.run_fork_compact(seed, job.gate ?? -1, job.variants, track, second, distance);
				} else if (job.variant === 'field') text = race.run_compact_field(seed, track, second, distance);
				else if (job.variant === 'gated') text = race.run_compact_gated(seed, job.gate ?? 0, track, second, distance);
				else text = race.run_compact(seed, track, second, distance);
			} catch (error) {
				text = `!ERR:${error}`;
			}
			out.push(`${job.id}\t${seed}\t${text}`);
		}
	} finally {
		race.free();
	}
}
process.stdout.write(out.join('\n') + (out.length ? '\n' : ''));
