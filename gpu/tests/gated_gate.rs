//! The gated device entry (route 1): one request text per build, one gate per
//! seed. `GpuRaces::run_compact_gated_groups` must answer exactly what
//! `run_compact_batch` answers for a request built in that gate's order, the
//! same contract the engine's `run_gated` holds (src/api.rs,
//! `gated_run_matches_a_request_prepared_for_that_gate`), and the prepared
//! inputs a gate variant carries must be word for word the ones a fresh parse
//! of the gate's own text produces. The lane's whole point is that the second
//! statement costs a permutation instead of a prepare, so a drift there is a
//! wrong answer, not a slow one.

#![cfg(feature = "race")]

use globalsim_gpu::facade::{CompactGroup, CompactOptions, GpuRaces};
use globalsim_gpu::race_exec::RaceContext;

fn repo_file(rel: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(rel)
}

fn v77_line() -> String {
    std::fs::read_to_string(repo_file("examples/v77-race.jsonl"))
        .expect("request file")
        .lines()
        .next()
        .expect("first line")
        .to_string()
}

/// The course length the compact fold's plan fields read, from the engine data.
fn course_distance(course_id: i64) -> f64 {
    let text = std::fs::read_to_string(repo_file("data/course_data.json")).expect("course data");
    let root = globalsim_gpu::json::parse(&text).expect("course data json");
    root.get(&course_id.to_string())
        .and_then(|c| c.get("distance"))
        .and_then(|d| d.as_f64())
        .expect("course distance")
}

/// The example field with every runner distinct, so a wrong field order shows
/// up in the stats, the strategies, the gate lanes and the initialization
/// draws instead of hiding behind nine identical horses.
fn distinct_field() -> serde_json::Value {
    let mut root: serde_json::Value = serde_json::from_str(&v77_line()).expect("request parses");
    let styles = ["Nige", "Senkou", "Sasi", "Oikomi", "Senkou", "Sasi", "Nige", "Oikomi", "Senkou"];
    let skills = ["100011", "200011", "100031"];
    let horses = root["horses"].as_array_mut().expect("example horses");
    for (i, horse) in horses.iter_mut().enumerate() {
        horse["speed"] = serde_json::json!(900 + 13 * i);
        horse["stamina"] = serde_json::json!(950 + 11 * i);
        horse["power"] = serde_json::json!(700 + 17 * i);
        horse["guts"] = serde_json::json!(500 + 7 * i);
        horse["wisdom"] = serde_json::json!(600 + 19 * i);
        horse["strategy"] = serde_json::json!(styles[i % styles.len()]);
        horse["mood"] = serde_json::json!((i as i64 % 5) - 2);
        horse["strategyAptitude"] = serde_json::json!(if i % 3 == 0 { "S" } else { "A" });
        horse["distanceAptitude"] = serde_json::json!(if i % 4 == 0 { "B" } else { "A" });
        if i % 2 == 1 {
            let entries: Vec<serde_json::Value> = skills
                .iter()
                .enumerate()
                .map(|(k, id)| {
                    serde_json::json!({ "skillId": id.parse::<f64>().unwrap(), "level": 1.0 + k as f64 })
                })
                .collect();
            horse["skills"] = serde_json::Value::Array(entries);
        }
        horse["gateIndex"] = serde_json::json!(i);
    }
    root
}

/// The field at `gate`, built the way the app's field builder does it: the
/// player rides the gate and the other runners fill the remaining gates in
/// request order, each carrying its own new position.
fn gate_request(base: &serde_json::Value, gate: usize) -> String {
    let horses = base["horses"].as_array().expect("example horses").clone();
    let count = horses.len();
    let mut root = base.clone();
    let mut reordered = Vec::with_capacity(count);
    for position in 0..count {
        let source = if position < gate {
            position + 1
        } else if position == gate {
            0
        } else {
            position
        };
        let mut horse = horses[source].clone();
        horse["gateIndex"] = serde_json::json!(position);
        reordered.push(horse);
    }
    root["horses"] = serde_json::Value::Array(reordered);
    root["playerHorseIndex"] = serde_json::json!(gate);
    serde_json::to_string(&root).expect("serialize gate request")
}

/// Every prepared input word of a gate variant against a fresh parse of the
/// gate's own text, before and after the launch that fills the derived words.
#[test]
fn gate_variant_inputs_match_a_request_prepared_for_that_gate() {
    let root = distinct_field();
    let base_text = serde_json::to_string(&root).expect("serialize");
    let count = root["horses"].as_array().expect("horses").len();
    let mut ctx = RaceContext::open().expect("gated device opens");
    let seed = 20261201i64;
    let template = ctx.prepare(&base_text, seed).expect("gate-0 prepare");
    for gate in 0..count {
        let variant = template.with_gate(gate).expect("gate variant");
        let direct = ctx.prepare(&gate_request(&root, gate), seed).expect("gate prepare");
        let (vs, ds) = (variant.host_input_bits(), direct.host_input_bits());
        let first = |a: &[u64], b: &[u64]| a.iter().zip(b).position(|(x, y)| x != y);
        assert_eq!(vs.0, ds.0, "gate {gate}: ri differs");
        if vs.1 != ds.1 {
            let at = first(&vs.1, &ds.1).expect("a differing pd word");
            panic!(
                "gate {gate}: pd word {at} differs (variant {:016x}, direct {:016x})",
                vs.1[at], ds.1[at]
            );
        }
        if vs.2 != ds.2 {
            let at = vs.2.iter().zip(&ds.2).position(|(x, y)| x != y);
            panic!("gate {gate}: sk word {:?} differs ({:?} vs {:?})", at, at.map(|i| vs.2[i]), at.map(|i| ds.2[i]));
        }
        // The derived stats words are a launch product; run both and re-pin.
        let mut races = vec![variant.with_seed(seed as i32), direct.with_seed(seed as i32)];
        let (run, _) = ctx.run_prepared(&mut races, None).expect("launch");
        let fallbacks: Vec<Option<String>> = run.races.iter().map(|r| r.fallback.clone()).collect();
        assert!(fallbacks.iter().all(|f| f.is_none()), "gate {gate}: launch flagged {fallbacks:?}");
        let (vl, dl) = (races[0].host_input_bits(), races[1].host_input_bits());
        assert_eq!(vl.0, dl.0, "gate {gate}: launched ri differs");
        if vl.1 != dl.1 {
            let at = vl.1.iter().zip(&dl.1).position(|(x, y)| x != y).expect("a differing pd word");
            panic!("gate {gate}: launched pd word {at} differs ({:016x} vs {:016x})", vl.1[at], dl.1[at]);
        }
        if vl.2 != dl.2 {
            let at = vl.2.iter().zip(&dl.2).position(|(x, y)| x != y);
            panic!("gate {gate}: launched sk word {:?} differs ({:?} vs {:?})", at, at.map(|i| vl.2[i]), at.map(|i| dl.2[i]));
        }
    }
}

/// The gated entry's records, per gate, against the per-gate prepares. The
/// second call runs on the cached template and its stored derived row, so both
/// the fresh and the cached path answer the same bytes.
#[test]
fn gated_group_records_match_per_gate_prepares() {
    let root = distinct_field();
    let base_text = serde_json::to_string(&root).expect("serialize");
    let count = root["horses"].as_array().expect("horses").len();
    let base_player = root.get("playerHorseIndex").and_then(|v| v.as_f64());
    assert_eq!(base_player, None, "the gate batch's text is the gate-0 field (player at index 0)");
    let seeds: Vec<i32> = vec![11, 20261115, 20261201];
    let course_id = root["courseId"].as_i64().expect("course id");
    let mut gpu = GpuRaces::new().expect("gated device opens");
    let opts = CompactOptions { track_skill_id: "200011".into(), second_player_index: -1 };

    // Expected: a request per gate, each compact batch its own prepare.
    let mut expected: Vec<Vec<String>> = Vec::new();
    for gate in 0..count {
        let text = gate_request(&root, gate);
        let outcomes = gpu
            .run_compact_batch(&vec![text; seeds.len()], &seeds, &opts)
            .expect("per-gate compact batch");
        expected.push(records_of(outcomes, "per-gate"));
    }

    // Actual: one text, every seed at its own gate, called twice.
    let mut gates = Vec::new();
    let mut all_seeds = Vec::new();
    for gate in 0..count {
        for &seed in &seeds {
            gates.push(gate as i32);
            all_seeds.push(seed);
        }
    }
    let groups = vec![CompactGroup {
        request_index: 0,
        seeds: all_seeds.clone(),
        track_skill_id: "200011".into(),
        second_player_index: -1,
        distance: course_distance(course_id),
        gates: Some(gates.clone()),
    }];
    for pass in 0..2 {
        let outcomes = gpu
            .run_compact_gated_groups(&[base_text.clone()], &groups)
            .expect("gated group batch");
        assert_eq!(outcomes.len(), all_seeds.len(), "one outcome per seed");
        for (at, gate) in (0..count).map(|gate| (gate * seeds.len(), gate)) {
            for slot in 0..seeds.len() {
                let got = match (&outcomes[at + slot].record, &outcomes[at + slot].fallback) {
                    (Some(record), None) => record,
                    (_, Some(reason)) => panic!("pass {pass} gate {gate}: fell back: {reason}"),
                    _ => panic!("pass {pass} gate {gate}: neither record nor reason"),
                };
                assert_eq!(
                    got, &expected[gate][slot],
                    "pass {pass} gate {gate} seed {}: record differs from the per-gate prepare",
                    all_seeds[at + slot]
                );
            }
        }
    }
}

fn records_of(outcomes: Vec<globalsim_gpu::facade::CompactOutcome>, label: &str) -> Vec<String> {
    outcomes
        .into_iter()
        .map(|outcome| match (outcome.record, outcome.fallback) {
            (Some(record), None) => record,
            (_, Some(reason)) => panic!("{label} compact path fell back: {reason}"),
            _ => panic!("{label} compact path answered without a record"),
        })
        .collect()
}

/// The ungated entry keeps its own contract, and a gated group that asks for a
/// second player or an out-of-range gate answers its own seeds only.
#[test]
fn gated_entry_refusals_name_their_reason() {
    let root = distinct_field();
    let base_text = serde_json::to_string(&root).expect("serialize");
    let count = root["horses"].as_array().expect("horses").len();
    let mut gpu = GpuRaces::new().expect("gated device opens");
    let seeds: Vec<i32> = vec![7, 8];

    let group = |second: i32, gates: Option<Vec<i32>>| CompactGroup {
        request_index: 0,
        seeds: seeds.clone(),
        track_skill_id: String::new(),
        second_player_index: second,
        distance: 0.0,
        gates,
    };
    // The old entry refuses gates rather than racing the gate-0 field.
    let outcomes = gpu
        .run_compact_groups(&[base_text.clone()], &[group(-1, Some(vec![0, 1]))])
        .expect("ungated entry answers");
    assert!(outcomes.iter().all(|o| o.fallback.as_deref().is_some_and(|r| r.contains("gated entry"))));
    // A gated group keeps one frame row, so a second player is refused.
    let outcomes = gpu
        .run_compact_gated_groups(&[base_text.clone()], &[group(3, Some(vec![0, 1]))])
        .expect("gated entry answers");
    assert!(outcomes.iter().all(|o| o.fallback.is_some()));
    // A gate outside the field is refused, the engine's own condition.
    let outcomes = gpu
        .run_compact_gated_groups(&[base_text.clone()], &[group(-1, Some(vec![0, count as i32]))])
        .expect("gated entry answers");
    assert!(outcomes[0].record.is_some(), "the in-range seed still answers");
    assert!(
        outcomes[1].fallback.as_deref().is_some_and(|r| r.contains("outside the")),
        "{:?}",
        outcomes[1].fallback
    );
}
