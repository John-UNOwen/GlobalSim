//! Compact-record reference driver.
//!
//! Runs `PreparedRace::run_reduced(seed)`, `Simulation::into_binary`, then the
//! app wrapper's own `compact_record` / `with_field` code, and prints one record
//! per seed. The compact-record source is included from the app repository at
//! build time (GLOBALSIM_WRAPPER_COMPACT), so the strings come from the
//! unmodified wrapper and not from a copy.
//!
//! Usage:
//!   compact_ref --request <file> --variant compact|field|gated
//!               [--track <skill id>] [--second <index>] [--distance <metres>]
//!               [--table <skillData file>] [--geometry-dir <dir>] [--gate <n>]
//! Seeds arrive on stdin, one integer per line.

use std::io::{BufRead, Write};

include!(env!("GLOBALSIM_WRAPPER_COMPACT"));

fn usage() -> ! {
    eprintln!("usage: compact_ref --request <file> --variant compact|field|gated [--track <id>] [--second <i>] [--distance <m>] [--table <file>] [--geometry-dir <dir>] [--gate <n>] < seeds");
    std::process::exit(64);
}

struct Args {
    request: String,
    variant: String,
    track: String,
    second: i32,
    distance: f64,
    table: Option<String>,
    geometry_dir: Option<String>,
    gate: i32,
}

fn parse_args() -> Args {
    let mut args = std::env::args().skip(1);
    let mut request = None;
    let mut variant = None;
    let mut track = String::new();
    let mut second = -1i32;
    let mut distance = 0f64;
    let mut table = None;
    let mut geometry_dir = None;
    let mut gate = 0i32;
    while let Some(flag) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match flag.as_str() {
            "--request" => request = Some(value()),
            "--variant" => variant = Some(value()),
            "--track" => track = value(),
            "--second" => second = value().parse().unwrap_or_else(|_| usage()),
            "--distance" => distance = value().parse().unwrap_or_else(|_| usage()),
            "--table" => table = Some(value()),
            "--geometry-dir" => geometry_dir = Some(value()),
            "--gate" => gate = value().parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
    }
    Args {
        request: request.unwrap_or_else(|| usage()),
        variant: variant.unwrap_or_else(|| usage()),
        track,
        second,
        distance,
        table,
        geometry_dir,
        gate,
    }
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
    let mut race = globalsim::PreparedRace::new(&text).expect("prepare");
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut meta = String::new();
    let mut packet: Vec<u8> = Vec::new();
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let seed: i64 = line.parse().expect("seed");
        let run = if a.variant == "gated" { race.run_gated(seed, a.gate) } else { race.run_reduced(seed) };
        let text = match run {
            Ok(simulation) => {
                meta.clear();
                packet.clear();
                simulation.into_binary(&mut meta, &mut packet);
                let record = compact_record(&meta, &packet, seed as f64, &a.track, a.second, a.distance);
                match (a.variant.as_str(), record) {
                    ("field", Ok(record)) => Ok(with_field(&meta, record)),
                    (_, Ok(record)) => Ok(record),
                    (_, Err(error)) => Err(error),
                }
            }
            Err(error) => Err(error),
        };
        match text {
            Ok(record) => writeln!(out, "{record}").expect("stdout"),
            Err(error) => writeln!(out, "!ERR:{error}").expect("stdout"),
        }
    }
    out.flush().expect("stdout flush");
}
