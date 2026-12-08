//! Fork-entry reference driver.
//!
//! Runs `PreparedRace::run_fork` / `run_fork_gated` exactly as the app wrapper's
//! `run_fork_compact` does (capture frames, reduced replies), builds each record
//! with the wrapper's own `compact_record`, and prints one JSON line per seed.
//! The envelope copies the wrapper's reply text, so a wasm reply compares as
//! text as well as field by field.
//!
//! Usage:
//!   fork_ref --request <file> --variants <file> [--gate <-1|n>] [--track <id>]
//!            [--second <i>] [--distance <m>] [--table <file>] [--geometry-dir <dir>]
//! Seeds arrive on stdin, one integer per line.

#![allow(dead_code)]

use std::io::{BufRead, Write};

include!(env!("GLOBALSIM_WRAPPER_COMPACT"));

/// Mirrors the wrapper's `strip_ghost_ticks`, which sits above the extracted
/// compact section. The incumbent record must equal a plain run's record.
fn strip_ghost_ticks(record: &str) -> String {
    let Ok(mut value) = serde_json::from_str::<serde_json::Value>(record) else {
        return record.to_string();
    };
    if let Some(map) = value.as_object_mut() {
        map.remove("ghostTicks");
        map.remove("skillFirstFire");
    }
    serde_json::to_string(&value).unwrap_or_else(|_| record.to_string())
}

fn usage() -> ! {
    eprintln!("usage: fork_ref --request <file> --variants <file> [--gate <-1|n>] [--track <id>] [--second <i>] [--distance <m>] [--table <file>] [--geometry-dir <dir>] < seeds");
    std::process::exit(64);
}

struct Args {
    request: String,
    variants: String,
    gate: i32,
    track: String,
    second: i32,
    distance: f64,
    table: Option<String>,
    geometry_dir: Option<String>,
}

fn parse_args() -> Args {
    let mut args = std::env::args().skip(1);
    let mut request = None;
    let mut variants = None;
    let mut gate = -1i32;
    let mut track = String::new();
    let mut second = -1i32;
    let mut distance = 0f64;
    let mut table = None;
    let mut geometry_dir = None;
    while let Some(flag) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match flag.as_str() {
            "--request" => request = Some(value()),
            "--variants" => variants = Some(value()),
            "--gate" => gate = value().parse().unwrap_or_else(|_| usage()),
            "--track" => track = value(),
            "--second" => second = value().parse().unwrap_or_else(|_| usage()),
            "--distance" => distance = value().parse().unwrap_or_else(|_| usage()),
            "--table" => table = Some(value()),
            "--geometry-dir" => geometry_dir = Some(value()),
            _ => usage(),
        }
    }
    Args {
        request: request.unwrap_or_else(|| usage()),
        variants: variants.unwrap_or_else(|| usage()),
        gate,
        track,
        second,
        distance,
        table,
        geometry_dir,
    }
}

fn main() {
    let a = parse_args();
    let text = std::fs::read_to_string(&a.request).expect("request file");
    let variants = std::fs::read_to_string(&a.variants).expect("variants file");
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
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let seed: i64 = line.parse().expect("seed");
        let replies = if a.gate >= 0 { race.run_fork_gated(seed, a.gate, &variants, true, true) }
            else { race.run_fork(seed, &variants, true, true) };
        let result = replies.and_then(|replies| -> Result<String, String> {
            if let Some(reason) = &replies.fallback {
                return Ok(serde_json::json!({"seed": seed as i32, "forkFallback": reason}).to_string());
            }
            let mut envelope = serde_json::Map::new();
            envelope.insert("seed".into(), serde_json::json!(seed as i32));
            envelope.insert("races".into(), serde_json::json!(replies.races));
            if let Some(incumbent) = &replies.incumbent {
                let record = compact_record(&incumbent.meta, &incumbent.packet, seed as f64,
                    &a.track, a.second, a.distance)?;
                envelope.insert("incumbent".into(),
                    serde_json::Value::String(strip_ghost_ticks(&record)));
            }
            let mut rows = Vec::with_capacity(replies.variants.len());
            for variant in replies.variants {
                let record = match &variant.reply {
                    Some(reply) => compact_record(&reply.meta, &reply.packet, seed as f64,
                        &a.track, a.second, a.distance)?,
                    None => String::new(),
                };
                rows.push(serde_json::json!({
                    "id": variant.id,
                    "forkTick": variant.fork_tick,
                    "copied": variant.copied,
                    "fallback": variant.fallback,
                    "races": variant.races,
                    "record": record,
                }));
            }
            envelope.insert("variants".into(), serde_json::Value::Array(rows));
            Ok(serde_json::Value::Object(envelope).to_string())
        });
        match result {
            Ok(text) => writeln!(out, "{text}").expect("stdout"),
            Err(error) => writeln!(out, "!ERR:{error}").expect("stdout"),
        }
    }
    out.flush().expect("stdout flush");
}
