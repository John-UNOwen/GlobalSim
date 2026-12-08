//! Single-thread benchmark of the prepared API and the app's compact path.
//!
//! Modes:
//!   reduced_binary  run_reduced + into_binary (numeric frames, no JSON)
//!   reduced_json    run_reduced + write_json
//!   run_binary      run + into_binary (full frame set, numeric)
//!   run_json        run + write_json (what the worker's full-frame reply costs
//!                   before transport)
//!   compact         run_reduced + into_binary + the wrapper's compact_record
//!   compact_field   the same plus with_field
//!
//! Per-seed time covers simulation, capture and the selected encoding, with the
//! output buffers reused across seeds the way the app reuses them. Preparation
//! is reported separately. A counting global allocator reports allocations per
//! seed.
//!
//! Usage: bench_native --request <file> --seeds <file> --mode <mode>
//!        [--table <file>] [--geometry-dir <dir>] [--reps 1] [--warmup 5]
//!        [--track <id>] [--second <i>] [--distance <m>]

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::BufRead;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

include!(env!("GLOBALSIM_WRAPPER_COMPACT"));

struct Counting;

static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn usage() -> ! {
    eprintln!("usage: bench_native --request <file> --seeds <file> --mode <mode> [--table <file>] [--geometry-dir <dir>] [--reps 1] [--warmup 5] [--track <id>] [--second <i>] [--distance <m>]");
    std::process::exit(64);
}

struct Args {
    request: String,
    seeds: String,
    mode: String,
    table: Option<String>,
    geometry_dir: Option<String>,
    reps: usize,
    warmup: usize,
    track: String,
    second: i32,
    distance: f64,
}

fn parse_args() -> Args {
    let mut args = std::env::args().skip(1);
    let mut request = None;
    let mut seeds = None;
    let mut mode = None;
    let mut table = None;
    let mut geometry_dir = None;
    let mut reps = 1usize;
    let mut warmup = 5usize;
    let mut track = String::new();
    let mut second = -1i32;
    let mut distance = 0f64;
    while let Some(flag) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match flag.as_str() {
            "--request" => request = Some(value()),
            "--seeds" => seeds = Some(value()),
            "--mode" => mode = Some(value()),
            "--table" => table = Some(value()),
            "--geometry-dir" => geometry_dir = Some(value()),
            "--reps" => reps = value().parse().unwrap_or_else(|_| usage()),
            "--warmup" => warmup = value().parse().unwrap_or_else(|_| usage()),
            "--track" => track = value(),
            "--second" => second = value().parse().unwrap_or_else(|_| usage()),
            "--distance" => distance = value().parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
    }
    Args {
        request: request.unwrap_or_else(|| usage()),
        seeds: seeds.unwrap_or_else(|| usage()),
        mode: mode.unwrap_or_else(|| usage()),
        table,
        geometry_dir,
        reps,
        warmup,
        track,
        second,
        distance,
    }
}

fn stats(mut values: Vec<f64>) -> (f64, f64, f64, f64, f64, f64, f64) {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let pick = |q: f64| {
        let index = ((values.len() - 1) as f64 * q).round() as usize;
        values[index]
    };
    (mean, pick(0.5), pick(0.1), pick(0.9), variance.sqrt(), values[0], values[values.len() - 1])
}

fn main() {
    let a = parse_args();
    let text = std::fs::read_to_string(&a.request).expect("request file");
    let course_id = {
        let value: serde_json::Value = serde_json::from_str(&text).expect("request json");
        value.get("courseId").and_then(|v| v.as_i64()).expect("courseId") as i32
    };
    if let Some(dir) = &a.geometry_dir {
        let path = std::path::Path::new(dir).join(format!("{course_id}.json"));
        let geometry = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("geometry {}: {e}", path.display()));
        globalsim::register_course_geometry(course_id, geometry);
    }
    if let Some(table) = &a.table {
        globalsim::register_skill_table(&std::fs::read_to_string(table).expect("table file"))
            .expect("skill table");
    }
    let seeds: Vec<i64> = std::io::BufReader::new(std::fs::File::open(&a.seeds).expect("seeds file"))
        .lines()
        .map(|line| line.expect("seed line").trim().parse().expect("seed"))
        .collect();

    let prepare_started = Instant::now();
    let mut race = globalsim::PreparedRace::new(&text).expect("prepare");
    let prepare_ms = prepare_started.elapsed().as_secs_f64() * 1000.0;

    let mut meta = String::new();
    let mut packet: Vec<u8> = Vec::new();
    let mut reply = String::new();
    let mut record = String::new();
    let mut out_bytes = 0usize;
    let mut all = Vec::new();
    let mut allocs = 0u64;
    let mut bytes = 0u64;
    let total_seeds = seeds.len() * a.reps;
    let warmup_seeds = seeds.len() * a.warmup;
    for index in 0..(warmup_seeds + total_seeds) {
        let seed = seeds[index % seeds.len()];
        let measured = index >= warmup_seeds;
        let allocs_before = ALLOC_CALLS.load(Ordering::Relaxed);
        let bytes_before = ALLOC_BYTES.load(Ordering::Relaxed);
        let started = Instant::now();
        let length = match a.mode.as_str() {
            "reduced_binary" => {
                meta.clear();
                packet.clear();
                race.run_reduced(seed).expect("run").into_binary(&mut meta, &mut packet);
                packet.len()
            }
            "reduced_json" => {
                reply.clear();
                race.run_reduced(seed).expect("run").write_json(&mut reply);
                reply.len()
            }
            "run_binary" => {
                meta.clear();
                packet.clear();
                race.run(seed).expect("run").into_binary(&mut meta, &mut packet);
                packet.len()
            }
            "run_json" => {
                reply.clear();
                race.run(seed).expect("run").write_json(&mut reply);
                reply.len()
            }
            "compact" | "compact_field" => {
                meta.clear();
                packet.clear();
                race.run_reduced(seed).expect("run").into_binary(&mut meta, &mut packet);
                let built = compact_record(&meta, &packet, seed as f64, &a.track, a.second, a.distance)
                    .expect("compact record");
                record = if a.mode == "compact_field" { with_field(&meta, built) } else { built };
                record.len()
            }
            _ => usage(),
        };
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(length);
        out_bytes += length;
        if measured {
            all.push(elapsed);
            allocs += ALLOC_CALLS.load(Ordering::Relaxed) - allocs_before;
            bytes += ALLOC_BYTES.load(Ordering::Relaxed) - bytes_before;
        }
    }
    std::hint::black_box(out_bytes);

    let (mean, median, p10, p90, sd, min, max) = stats(all.clone());
    let n = all.len() as f64;
    println!(
        "{{\"mode\":\"{}\",\"seeds\":{},\"reps\":{},\"warmup\":{},\"n\":{},\"prepare_ms\":{:.3},\"mean_ms\":{:.3},\"median_ms\":{:.3},\"p10_ms\":{:.3},\"p90_ms\":{:.3},\"stddev_ms\":{:.3},\"min_ms\":{:.3},\"max_ms\":{:.3},\"allocs_per_seed\":{:.1},\"alloc_bytes_per_seed\":{:.0},\"out_bytes_per_seed\":{:.0}}}",
        a.mode, seeds.len(), a.reps, a.warmup, all.len(), prepare_ms, mean, median, p10, p90, sd, min, max,
        allocs as f64 / n, bytes as f64 / n, out_bytes as f64 / n
    );
}
