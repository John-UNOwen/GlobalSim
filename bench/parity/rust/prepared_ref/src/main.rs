//! Prepared-API reference driver for the parity comparison.
//!
//! Runs one prepared request over a list of seeds through either `run` or
//! `run_reduced` and writes one framed reply per seed to stdout. The framing is
//! the comparer's own (u64 little-endian length + payload), so a 1-byte engine
//! difference is visible without parsing JSON.
//!
//! Usage:
//!   prepared_ref --request <file> --mode json|binary --path run|run_reduced
//!                [--table <skillData file>] [--geometry-dir <dir>]
//!                [--gate <n>]
//! Seeds arrive on stdin, one integer per line.

use std::io::{BufRead, Write};

fn usage() -> ! {
    eprintln!("usage: prepared_ref --request <file> --mode json|binary --path run|run_reduced|gated [--table <file>] [--geometry-dir <dir>] [--gate <n>] < seeds");
    std::process::exit(64);
}

struct Args {
    request: String,
    mode: String,
    path: String,
    table: Option<String>,
    geometry_dir: Option<String>,
    gate: i32,
}

fn parse_args() -> Args {
    let mut args = std::env::args().skip(1);
    let mut request = None;
    let mut mode = None;
    let mut path = None;
    let mut table = None;
    let mut geometry_dir = None;
    let mut gate = 0i32;
    while let Some(flag) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match flag.as_str() {
            "--request" => request = Some(value()),
            "--mode" => mode = Some(value()),
            "--path" => path = Some(value()),
            "--table" => table = Some(value()),
            "--geometry-dir" => geometry_dir = Some(value()),
            "--gate" => gate = value().parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
    }
    Args {
        request: request.unwrap_or_else(|| usage()),
        mode: mode.unwrap_or_else(|| usage()),
        path: path.unwrap_or_else(|| usage()),
        table,
        geometry_dir,
        gate,
    }
}

fn frame(out: &mut impl Write, payload: &[u8]) {
    let len = payload.len() as u64;
    out.write_all(&len.to_le_bytes()).expect("stdout");
    out.write_all(payload).expect("stdout");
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
    let mut reply = String::new();
    let mut meta = String::new();
    let mut packet: Vec<u8> = Vec::new();
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let seed: i64 = line.parse().expect("seed");
        let result = match a.path.as_str() {
            "run" if a.mode == "json" => race.run(seed).map(|sim| {
                reply.clear();
                sim.write_json(&mut reply);
                std::mem::take(&mut reply).into_bytes()
            }),
            "run" => race.run(seed).map(|sim| {
                meta.clear();
                packet.clear();
                sim.into_binary(&mut meta, &mut packet);
                std::mem::take(&mut packet)
            }),
            "run_reduced" if a.mode == "json" => race.run_reduced(seed).map(|sim| {
                reply.clear();
                sim.write_json(&mut reply);
                std::mem::take(&mut reply).into_bytes()
            }),
            "run_reduced" => race.run_reduced(seed).map(|sim| {
                meta.clear();
                packet.clear();
                sim.into_binary(&mut meta, &mut packet);
                std::mem::take(&mut packet)
            }),
            "gated" => race.run_gated(seed, a.gate).map(|sim| {
                meta.clear();
                packet.clear();
                sim.into_binary(&mut meta, &mut packet);
                std::mem::take(&mut packet)
            }),
            _ => usage(),
        };
        match result {
            Ok(payload) => frame(&mut out, &payload),
            Err(error) => {
                let mut payload = b"!ERR:".to_vec();
                payload.extend_from_slice(error.as_bytes());
                frame(&mut out, &payload);
            }
        }
    }
    out.flush().expect("stdout flush");
}
