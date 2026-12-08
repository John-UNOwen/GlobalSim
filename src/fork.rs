//! Forked race runs. The incumbent race is simulated once to learn when each
//! candidate skill would first fire, then a second pass to the last fork tick
//! captures cloned solver state, and each variant resumes from its snapshot
//! with the candidate's skill set installed. The setup, loop and reply build
//! mirror `run_race`; `fork_incumbent_matches_a_plain_run` pins the copy.
use super::*;

struct HookState {
    skill_events: Rc<RefCell<Vec<Value>>>,
    conserve_events: Rc<RefCell<Vec<Value>>>,
    kakari_start: Rc<RefCell<BTreeMap<usize, f64>>>,
    pending_skills: Rc<RefCell<BTreeMap<(usize, i64), (f64, bool, f64, usize)>>>,
    pending_sequence: Rc<Cell<usize>>,
    startup_repeats: Rc<RefCell<BTreeSet<usize>>>,
}

fn new_hooks() -> HookState {
    HookState {
        skill_events: Rc::new(RefCell::new(Vec::new())),
        conserve_events: Rc::new(RefCell::new(Vec::new())),
        kakari_start: Rc::new(RefCell::new(BTreeMap::new())),
        pending_skills: Rc::new(RefCell::new(BTreeMap::new())),
        pending_sequence: Rc::new(Cell::new(0usize)),
        startup_repeats: Rc::new(RefCell::new(BTreeSet::new())),
    }
}

fn make_hooks(horse_index: usize, unique_ids: BTreeSet<String>,
    hooks: &HookState) -> (race_solver::SkillHook, race_solver::SkillHook) {
    let events = hooks.skill_events.clone();
    let conserve_events = hooks.conserve_events.clone();
    let kstart = hooks.kakari_start.clone();
    let pending = hooks.pending_skills.clone();
    let sequence = hooks.pending_sequence.clone();
    let repeats = hooks.startup_repeats.clone();
    let activate: race_solver::SkillHook = Box::new(move |s, skill_id, perspective| {
        if perspective == race_solver::Perspective::Other { return; }
        if skill_id == "asitame" {
            let duration = s.conserve_release_duration();
            s.cp_clean.record_release(s.accumulatetime.get(), s.pos, duration, s.cp_acc, s.horse.raw_power);
            conserve_events.borrow_mut().push(json::obj(vec![
                ("horseIndex", json::num(horse_index as f64)),
                ("t", json::num(s.accumulatetime.get())),
            ]));
            return;
        }
        if skill_id == "kakari" {
            kstart.borrow_mut().insert(horse_index, s.accumulatetime.get());
            return;
        }
        let sid: i64 = match skill_id.parse() {
            Ok(v) => v,
            Err(_) => return,
        };
        if s.remaining_skill_duration(skill_id, perspective) <= 0.0 {
            let ordinal = sequence.get();
            sequence.set(ordinal + 1);
            if s.retail_startup_repeat { repeats.borrow_mut().insert(ordinal); }
            events.borrow_mut().push(json::obj(vec![
                ("_activationOrder", json::num(ordinal as f64)),
                ("horseIndex", json::num(horse_index as f64)),
                ("skillId", json::num(sid as f64)),
                ("t", json::num(s.accumulatetime.get())),
                ("duration", json::num(0.0)),
                ("isUnique", json::num(if unique_ids.contains(skill_id) { 1.0 } else { 0.0 })),
            ]));
            return;
        }
        let ordinal = pending.borrow().get(&(horse_index, sid)).map(|x| x.3)
            .unwrap_or_else(|| { let n = sequence.get(); sequence.set(n + 1); n });
        if s.retail_startup_repeat { repeats.borrow_mut().insert(ordinal); }
        pending.borrow_mut().insert(
            (horse_index, sid),
            (s.accumulatetime.get(), unique_ids.contains(skill_id),
             s.remaining_skill_duration(skill_id, perspective), ordinal),
        );
    });

    let events2 = hooks.skill_events.clone();
    let kstart2 = hooks.kakari_start.clone();
    let pending2 = hooks.pending_skills.clone();
    let deactivate: race_solver::SkillHook = Box::new(move |s, skill_id, perspective| {
        if perspective == race_solver::Perspective::Other { return; }
        if skill_id == "kakari" {
            let start_t = match kstart2.borrow_mut().remove(&horse_index) {
                Some(t) => t,
                None => return,
            };
            events2.borrow_mut().push(json::obj(vec![
                ("horseIndex", json::num(horse_index as f64)),
                ("skillId", Value::String("kakari".to_string())),
                ("t", json::num(start_t)),
                ("duration", json::num(s.accumulatetime.get() - start_t)),
                ("isUnique", json::num(0.0)),
            ]));
            return;
        }
        let sid: i64 = match skill_id.parse() {
            Ok(v) => v,
            Err(_) => return,
        };
        if s.remaining_skill_duration(skill_id, perspective) > 0.0 { return; }
        let (start_t, is_unique, modeled_duration, ordinal) =
            match pending2.borrow_mut().remove(&(horse_index, sid)) {
                Some(v) => v,
                None => return,
            };
        events2.borrow_mut().push(json::obj(vec![
            ("_activationOrder", json::num(ordinal as f64)),
            ("horseIndex", json::num(horse_index as f64)),
            ("skillId", json::num(sid as f64)),
            ("t", json::num(start_t)),
            ("duration", json::num(modeled_duration)),
            ("isUnique", json::num(if is_unique { 1.0 } else { 0.0 })),
        ]));
    });
    (activate, deactivate)
}

/// Loop state that lives outside the field.
#[derive(Clone)]
struct RaceState {
    t: f64,
    calls: i64,
    rushing_scores: Vec<stadium_score::RushingScore>,
    positioning_scores: Vec<stadium_score::PositioningScore>,
    style_leaders: stadium_score::StyleLeaders,
    finished: Vec<Option<f64>>,
    finished_step: Vec<Option<f64>>,
    competition_events: Vec<Value>,
    duel_counts: Vec<i32>,
    spot_started: Vec<bool>,
    player_last_spurt_t: Option<f64>,
}

struct RaceSnapshot {
    field: RaceField,
    state: RaceState,
    frame_len: usize,
    skill_events_len: usize,
    conserve_events_len: usize,
    kakari_start: BTreeMap<usize, f64>,
    pending_skills: BTreeMap<(usize, i64), (f64, bool, f64, usize)>,
    pending_sequence: usize,
    startup_repeats: BTreeSet<usize>,
}

struct SnapshotSink {
    ticks: Vec<i64>,
    next: usize,
    snapshots: Vec<RaceSnapshot>,
}

pub(crate) struct RunInputs<'a> {
    pub spec: &'a RaceSpec,
    pub conditions: &'static BTreeMap<String, activation_conditions::Condition>,
    pub retail: Option<&'a retail_initialization::Initialization>,
    pub retail_sections: bool,
    pub retail_runtime: bool,
    pub paired_streams: bool,
    pub startup_pass: bool,
    pub world_geometry: Option<Rc<retail_geometry::CourseGeometry>>,
    pub capture_frames: bool,
    pub reduced_reply: bool,
    pub retain_all_frames: bool,
}

struct ForkRun<'a> {
    inputs: &'a RunInputs<'a>,
    spec: &'a RaceSpec,
    course: &'static CourseData,
    dt: f64,
    field: RaceField,
    state: RaceState,
    hooks: HookState,
    frames: Option<replay_worker::FrameCollector<'a>>,
    parameter_orders: Vec<Vec<usize>>,
}

/// Build the field exactly as `run_race` does, with the given hook state.
fn build_run<'a>(inputs: &'a RunInputs<'a>, hooks: HookState)
    -> Result<ForkRun<'a>, String> {
    let spec = inputs.spec;
    let retail = inputs.retail;
    let retail_runtime = inputs.retail_runtime;
    let paired_streams = inputs.paired_streams;
    let course = course_data::get_course(spec.course_id);
    let dt = if retail_runtime { 0.0666_f32 as f64 } else { DT };

    let mut skill_usable: BTreeMap<String, bool> = BTreeMap::new();
    let mut gate_order: Vec<usize> = (0..spec.horses.len()).collect();
    gate_order.sort_by_key(|&i| spec.horses[i].gate_index);
    let mut starts = vec![(0.0, 0.0); spec.horses.len()];
    for (rank, &i) in gate_order.iter().enumerate() {
        starts[i] = if spec.experimental_grid { starting_coordinates(rank, true) }
            else if retail_runtime { (0., starting_grid::retail_starting_lane(rank, course.race_track_id, spec.horses.len())) }
            else { (0.0, starting_grid::starting_lane(rank, course.race_track_id, spec.horses.len())) };
        if retail_runtime { starts[i] = (starts[i].0 as f32 as f64, starts[i].1 as f32 as f64); }
    }
    let mut prepared_roster: Option<PreparedRoster> = None;
    let mut solvers = Vec::with_capacity(spec.horses.len());
    for (i, h) in spec.horses.iter().enumerate() {
        let mut builder = new_builder(inputs.conditions, spec.seed, i, spec, h, retail_runtime,
            &mut prepared_roster)?;
        builder.retail_initialization = retail.map(|init| init.horses[i].clone());
        if let Some(row) = &mut builder.retail_initialization { row.runtime_phase = retail_runtime; }
        for (skill_id, level, _is_unique) in &h.skills {
            builder.add_skill(skill_id, *level);
        }
        if i == spec.player_horse_index {
            for (skill_id, level, order) in &spec.ghosts { builder.add_ghost(skill_id, *level, *order); }
        }
        let unique_ids: BTreeSet<String> = h.skills.iter()
            .filter(|(_, _, is_unique)| *is_unique)
            .map(|(id, _, _)| id.clone())
            .collect();
        let (activate, deactivate) = make_hooks(i, unique_ids, &hooks);
        builder.on_skill_activate = Some(activate);
        builder.on_skill_deactivate = Some(deactivate);

        let mut solver = match builder.build() {
            Ok(mut v) => v.pop().unwrap(),
            Err(error) => {
                if retail.is_some() { return Err(error); }
                let mut retry = new_builder(inputs.conditions, spec.seed, i, spec, h, retail_runtime,
                    &mut prepared_roster)?;
                for (skill_id, level, _is_unique) in &h.skills {
                    if !is_usable(&mut skill_usable, inputs.conditions, spec, h, i, skill_id, *level,
                        &mut prepared_roster) {
                        continue;
                    }
                    retry.add_skill(skill_id, *level);
                }
                retry.on_skill_activate = builder.on_skill_activate.take();
                retry.on_skill_deactivate = builder.on_skill_deactivate.take();
                retry.build()?.pop().unwrap()
            }
        };
        if let Some(init) = retail { solver.start_delay = init.horses[i].start_delay as f64; }
        solver.set_starting_lane(starts[i].1);
        if spec.experimental_grid { solver.pos = starts[i].0; }
        if spec.trace_conserve_power { solver.cp_clean.enable_trace(); }
        solver.experimental_later_stamina_mechanics = spec.experimental_later_stamina_mechanics;
        solvers.push(solver);
    }

    if inputs.retail_sections || retail_runtime {
        let mut init = retail.ok_or("Retail sections require initialization")?.clone();
        let courses = bundled_courses()?;
        let parameters = bundled_parameters()?;
        let horses: Vec<_> = solvers.iter()
            .map(|s| (s.horse.wisdom as f32, (s.modifiers_kakari_chance * 100.0) as f32)).collect();
        let rush_seed = if paired_streams {
            Some(i32::try_from(spec.seed).map_err(|_| "Retail seed must be a signed 32-bit integer")?)
        } else { None };
        retail_initialization::initialize_sections_and_rushing(&mut init, &horses,
            courses.get(&spec.course_id.to_string()).ok_or("Missing retail course")?,
            parameters.get("parameters").ok_or("Missing retail parameters")?, rush_seed)?;
        let runtime_config = if retail_runtime {
            let raw = courses.get(&spec.course_id.to_string()).ok_or("Missing retail course")?;
            let event_geometry = match &inputs.world_geometry {
                Some(g) => g.clone(),
                None => bundled_geometry(spec.course_id, course.distance as f32)?,
            };
            let mut config = race_solver::RetailRuntimeConfig::new(
                parameters.get("parameters").unwrap(),
                Rc::new(RefCell::new(init.rng.clone())), inputs.world_geometry.clone(),
                course.first_move_lane_point > 0.
                    && raw.get("emptyInMove").and_then(Value::as_bool).unwrap_or(true))?;
            Rc::get_mut(&mut config).unwrap().event_geometry = Some(event_geometry);
            Some(config)
        } else { None };
        let paired_seed = if paired_streams && retail_runtime {
            Some(i32::try_from(spec.seed).map_err(|_| "Retail seed must be a signed 32-bit integer")?)
        } else { None };
        for (runner, (solver, row)) in solvers.iter_mut().zip(init.horses.iter()).enumerate() {
            solver.section_modifier = row.section_modifiers.iter().map(|&v| v as f64).collect();
            solver.section_modifier.push(0.0);
            solver.kakari_start = match row.rushing_section {
                Some(section) => ((section - 1) as f32 * (course.distance as f32 / 24.0)) as f64,
                None => course.distance + 9999.0,
            };
            if let Some(config) = &runtime_config {
                let config = match paired_seed {
                    Some(seed) => config.with_random(Rc::new(RefCell::new(
                        retail_random::substream(seed, runner, "RUN")))),
                    None => config.clone(),
                };
                solver.enable_retail_runtime(config, row,
                    race_parameters::parse_ground_condition(&spec.ground)? as i32)?;
            }
        }
    }

    let parameter_orders: Vec<Vec<usize>> = (0..2).map(|stat| {
        let mut order: Vec<usize> = (0..solvers.len()).collect();
        let value = |i: usize| {
            let s = &solvers[i];
            retail_physics::bounded_stat(if stat == 0 { s.horse.guts as f32 } else { s.horse.wisdom as f32 })
        };
        retail_sort::comparison_sort(&mut order, |&a, &b| {
            let (left, right) = (value(a), value(b));
            let tolerance = (1e-6_f32 * left.abs().max(right.abs())).max(8.0 * f32::from_bits(1));
            if (left - right).abs() < tolerance { a.cmp(&b) } else { right.total_cmp(&left) }
        });
        let mut ranks = vec![0; order.len()];
        for (rank, i) in order.into_iter().enumerate() { ranks[i] = rank; }
        ranks
    }).collect();

    let mut field = RaceField::new(solvers);
    field.player_horse_index = spec.player_horse_index;
    if inputs.startup_pass {
        return Err("fork requires experimentalRetailStartup to be off".to_string());
    }

    let n = field.n;
    let rushing_scores: Vec<_> = (0..n).map(|_| stadium_score::RushingScore::new()).collect();
    let positioning_scores: Vec<_> = (0..n).map(|_| stadium_score::PositioningScore::new()).collect();
    let score_styles: Vec<_> = field.solvers.iter()
        .map(|s| s.borrow().horse.strategy.base_running_style()).collect();
    let style_leaders = stadium_score::StyleLeaders::new(&score_styles);
    let finished: Vec<Option<f64>> = vec![None; n];
    let finished_step: Vec<Option<f64>> = vec![None; n];
    let mut frames = replay_worker::FrameCollector::new(None, n)?;
    if inputs.capture_frames {
        frames.reserve(((course.distance.max(0.) / 15.5 / dt) as usize).min(1 << 14) + 128);
    }
    let duel_counts: Vec<i32> = field.solvers.iter().map(|s| s.borrow().compete_fight_count).collect();
    let spot_started: Vec<bool> = field.solvers.iter().map(|s| s.borrow().spot_struggle_started).collect();

    if retail_runtime && inputs.capture_frames {
        frames.capture(0., |i| {
            let s = field.solvers[i].borrow();
            let blocker = s.retail.as_ref().and_then(|r| r.front_blocker)
                .map_or(-1, |(j, _)| j as i32);
            [s.pos, s.retail.as_ref().map_or(s.current_speed, |r| r.observed_speed as f64),
             s.hp.hp_value().map(|v| v.max(0.0)).unwrap_or(0.0), s.lane,
             s.rushing_mode as f64, blocker as f64]
        })?;
    }

    Ok(ForkRun {
        inputs,
        spec,
        course,
        dt,
        field,
        state: RaceState {
            t: 0.0,
            calls: 0,
            rushing_scores,
            positioning_scores,
            style_leaders,
            finished,
            finished_step,
            competition_events: Vec::new(),
            duel_counts,
            spot_started,
            player_last_spurt_t: None,
        },
        hooks,
        frames: Some(frames),
        parameter_orders,
    })
}

/// Step the race. With a sink, capture a snapshot before every listed call
/// count. With `stop_after_capture`, stop once the sink is full and return no
/// reply (the prefix pass).
fn drive(prep: &mut ForkRun, mut sink: Option<&mut SnapshotSink>, stop_after_capture: bool)
    -> Result<(Option<Value>, replay_worker::CollectedFrames), String> {
    let spec = prep.spec;
    let retail_runtime = prep.inputs.retail_runtime;
    let capture_frames = prep.inputs.capture_frames;
    let distance = prep.course.distance;
    let all_indices: Vec<usize> = (0..prep.field.n).collect();
    let mut active = Vec::with_capacity(prep.field.n);
    let mut prev_pos = vec![0.0; prep.field.n];
    let mut ranks = Vec::with_capacity(prep.field.n);

    while prep.state.finished.iter().any(|f| f.is_none())
        && prep.state.t < MAX_RACE_SECONDS {
        if let Some(captured) = sink.as_deref_mut() {
            while captured.next < captured.ticks.len()
                && captured.ticks[captured.next] == prep.state.calls {
                let frame_len = prep.frames.as_ref().map_or(0, |frames| frames.raw_len());
                captured.snapshots.push(RaceSnapshot {
                    field: prep.field.clone(),
                    state: prep.state.clone(),
                    frame_len,
                    skill_events_len: prep.hooks.skill_events.borrow().len(),
                    conserve_events_len: prep.hooks.conserve_events.borrow().len(),
                    kakari_start: prep.hooks.kakari_start.borrow().clone(),
                    pending_skills: prep.hooks.pending_skills.borrow().clone(),
                    pending_sequence: prep.hooks.pending_sequence.get(),
                    startup_repeats: prep.hooks.startup_repeats.borrow().clone(),
                });
                captured.next += 1;
            }
            if stop_after_capture && captured.next == captured.ticks.len() { break; }
        }
        let n = prep.field.n;
        active.clear();
        active.extend((0..n).filter(|&i| prep.state.finished[i].is_none()));
        for &i in &active { prev_pos[i] = prep.field.solvers[i].borrow().pos; }
        let visited = if retail_runtime { &all_indices } else { &active };
        ranks.clear();
        ranks.extend((0..n).map(|i| prep.field.order_of(i)));
        let leaders = prep.state.style_leaders.update(&ranks);
        prep.field.step_all(prep.dt, visited);
        for &i in visited {
            let s = prep.field.solvers[i].borrow();
            prep.state.rushing_scores[i].update(s.is_kakari, prep.dt);
            prep.state.positioning_scores[i].update(
                s.retail.as_ref().map_or(s.phase, |r| r.phase as i32), Some(leaders[i]));
        }
        if retail_runtime {
            prep.field.order_competition_records();
            for (kind, i) in prep.field.competition_starts.borrow_mut().drain(..) {
                prep.state.competition_events.push(json::obj(vec![
                    ("t", json::num(prep.state.t + prep.dt)), ("type", json::num(kind as f64)),
                    ("horseIndex", json::num(i as f64)),
                ]));
            }
        } else {
            for &i in &active {
                if prep.field.solvers[i].borrow().spot_struggle_started
                    && !prep.state.spot_started[i] {
                    prep.state.competition_events.push(json::obj(vec![
                        ("t", json::num(prep.state.t + prep.dt)), ("type", json::num(4.0)),
                        ("horseIndex", json::num(i as f64)),
                    ]));
                    prep.state.spot_started[i] = true;
                }
            }
            for &i in visited {
                let count = prep.field.solvers[i].borrow().compete_fight_count;
                for _ in prep.state.duel_counts[i]..count {
                    prep.state.competition_events.push(json::obj(vec![
                        ("t", json::num(prep.state.t + prep.dt)), ("type", json::num(5.0)),
                        ("horseIndex", json::num(i as f64)),
                    ]));
                }
                prep.state.duel_counts[i] = count;
            }
        }
        if prep.state.player_last_spurt_t.is_none() && n > 0
            && prep.field.solvers[spec.player_horse_index].borrow().is_last_spurt {
            prep.state.player_last_spurt_t = Some(prep.state.t + prep.dt);
        }
        for &i in &active {
            let pos = prep.field.solvers[i].borrow().pos;
            if if retail_runtime { pos > distance } else { pos >= distance } {
                if retail_runtime {
                    let end = prep.state.t as f32 + prep.dt as f32;
                    prep.state.finished_step[i] = Some(end as f64);
                    prep.state.finished[i] = Some(retail_physics::finish_time(end, prep.dt as f32,
                        prev_pos[i] as f32, pos as f32, distance as f32) as f64);
                } else {
                    let span = pos - prev_pos[i];
                    let frac = if span > 0.0 { (distance - prev_pos[i]) / span } else { 0.0 };
                    prep.state.finished[i] = Some(prep.state.t + prep.dt * frac);
                    prep.state.finished_step[i] = Some(prep.state.t + prep.dt);
                }
            }
        }
        prep.state.t = if retail_runtime {
            (prep.state.t as f32 + prep.dt as f32) as f64
        } else { prep.state.t + prep.dt };

        if capture_frames {
            let t = prep.state.t;
            prep.frames.as_mut().unwrap().capture(t, |i| {
                let s = prep.field.solvers[i].borrow();
                let hp_val = s.hp.hp_value().map(|v| v.max(0.0)).unwrap_or(0.0);
                let blocker = if retail_runtime || prep.state.finished[i].is_none() {
                    if let Some(r) = &s.retail { r.front_blocker.map_or(-1, |(j, _)| j as i32) }
                    else { prep.field.front_blocker(i, s.pos, s.lane).map(|(j, _)| j as i32).unwrap_or(-1) }
                } else { -1 };
                [s.pos, s.retail.as_ref().map_or(s.current_speed, |r| r.observed_speed as f64),
                 hp_val, s.lane,
                 if retail_runtime || prep.state.finished[i].is_none() { s.rushing_mode as f64 } else { 0.0 },
                 blocker as f64]
            })?;
        }
        prep.state.calls += 1;
    }

    let frames = prep.frames.take().expect("frames present").finish()?;
    if stop_after_capture { return Ok((None, frames)); }
    let n = prep.field.n;
    for i in 0..n {
        if prep.state.finished[i].is_none() {
            prep.state.finished[i] = Some(prep.state.t);
            prep.state.finished_step[i] = Some(prep.state.t);
        }
    }
    if prep.state.player_last_spurt_t.is_none() && n > 0 {
        prep.state.player_last_spurt_t = Some(prep.state.finished_step[spec.player_horse_index]
            .unwrap_or(prep.state.t));
    }
    let value = finish_reply(prep)?;
    Ok((Some(value), frames))
}

fn finish_reply(prep: &mut ForkRun) -> Result<Value, String> {
    let spec = prep.spec;
    let retail = prep.inputs.retail;
    let retail_runtime = prep.inputs.retail_runtime;
    let reduced_reply = prep.inputs.reduced_reply;
    let course_distance = prep.course.distance;
    let n = prep.field.n;
    let state = &prep.state;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| state.finished[a].unwrap().partial_cmp(&state.finished[b].unwrap()).unwrap());
    let mut order_index = vec![0usize; n];
    for (rank, &horse_i) in order.iter().enumerate() { order_index[horse_i] = rank; }

    let mut results = Vec::with_capacity(n);
    for i in 0..n {
        let s = prep.field.solvers[i].borrow();
        let last_spurt = if s.last_spurt_transition > 0.0 { s.last_spurt_transition } else { -1.0 };
        results.push(json::obj(vec![
            ("finishOrder", json::num(order_index[i] as f64)),
            ("finishTime", json::num(state.finished_step[i].unwrap())),
            ("finishTimeRaw", json::num(state.finished[i].unwrap())),
            ("gutsOrder", json::num(if retail_runtime { prep.parameter_orders[0][i] as f64 } else { 0. })),
            ("wizOrder", json::num(if retail_runtime { prep.parameter_orders[1][i] as f64 } else { 0. })),
            ("hpEmptyOnRace", s.retail.as_ref().map_or(Value::Null, |r| Value::Bool(r.hp_empty_on_race))),
            ("startDelayTime", json::num(retail.map_or(s.start_delay, |init| init.horses[i].start_delay as f64))),
            ("lastSpurtStartDistance", json::num(last_spurt)),
            ("actualLastSpurtStartTime", s.actual_last_spurt_start_time.map(json::num).unwrap_or(Value::Null)),
            ("actualLastSpurtStartDistance", s.actual_last_spurt_start_distance.map(json::num).unwrap_or(Value::Null)),
            ("runningStyle", json::num(s.horse.strategy.base_running_style() as f64)),
            ("rushingStartCount", json::num(s.temptation_count as f64)),
            ("rushingPenaltyCount", json::num(state.rushing_scores[i].count as f64)),
            ("positioningPhases", Value::Array(state.positioning_scores[i].phases.iter()
                .map(|&p| json::num(p as f64)).collect())),
        ]));
    }

    let pending_final = prep.hooks.pending_skills.borrow();
    let mut pending_ordered: Vec<_> = pending_final.iter().collect();
    pending_ordered.sort_by_key(|(_, value)| value.3);
    for ((horse_index, sid), (start_t, is_unique, modeled_duration, ordinal)) in pending_ordered {
        prep.hooks.skill_events.borrow_mut().push(json::obj(vec![
            ("_activationOrder", json::num(*ordinal as f64)),
            ("horseIndex", json::num(*horse_index as f64)),
            ("skillId", json::num(*sid as f64)),
            ("t", json::num(*start_t)),
            ("duration", json::num(*modeled_duration)),
            ("isUnique", json::num(if *is_unique { 1.0 } else { 0.0 })),
        ]));
    }
    drop(pending_final);

    let mut skill_events_out = std::mem::take(&mut *prep.hooks.skill_events.borrow_mut());
    if retail_runtime {
        let repeats = prep.hooks.startup_repeats.borrow();
        let repeat = |event: &Value| event.get("_activationOrder").and_then(Value::as_f64)
            .map_or(false, |ordinal| repeats.contains(&(ordinal as usize)));
        skill_events_out.sort_by(|a, b| a.get_f64("t").unwrap().total_cmp(&b.get_f64("t").unwrap())
            .then_with(|| repeat(a).cmp(&repeat(b)))
            .then_with(|| a.get("_activationOrder").and_then(Value::as_f64).unwrap_or(f64::MAX)
                .total_cmp(&b.get("_activationOrder").and_then(Value::as_f64).unwrap_or(f64::MAX))));
    }
    for event in &mut skill_events_out {
        if let Value::Object(fields) = event { fields.remove("_activationOrder"); }
    }
    let t = state.t;
    let mut reply_fields: Vec<(&str, Value)> = vec![
        ("seed", json::num(spec.seed as f64)),
        ("scoreTelemetryVersion", json::num(3.0)),
        ("runningStyleVersion", json::num(2.0)),
        ("raceInitializationVersion", json::num(1.0)),
        ("positionKeepVersion", json::num(1.0)),
        ("skillWindowVersion", json::num(1.0)),
        ("postNumberVersion", json::num(1.0)),
        ("skillOrderVersion", json::num(1.0)),
        ("lateralPhysicsVersion", json::num(2.0)),
        ("overtakeTimersVersion", json::num(2.0)),
        ("hpStateRatesVersion", json::num(1.0)),
        ("adjustedStatsVersion", json::num(1.0)),
        ("targetSpeedVersion", json::num(1.0)),
        ("laneSkillConditionsVersion", json::num(4.0)),
        ("courseDataVersion", json::num(3.0)),
        ("statAdjustmentVersion", json::num(1.0)),
        ("rosterPassiveVersion", json::num(2.0)),
        ("spurtConditionVersion", json::num(1.0)),
        ("elapsedTimeConditionVersion", json::num(1.0)),
        ("skillDurationVersion", json::num(1.0)),
        ("conservePowerEventVersion", json::num(2.0)),
        ("thresholdStatsVersion", json::num(1.0)),
        ("staminaRulesVersion", json::num(1.0)),
        ("startingGridVersion", json::num(1.0)),
        ("fieldTriggerVersion", json::num(6.0)),
        ("rushingModeVersion", json::num(1.0)),
        ("skillObservationVersion", json::num(1.0)),
        ("randomActivationVersion", json::num(6.0)),
        ("raceContextVersion", json::num(2.0)),
        ("skillReplayDurationVersion", json::num(1.0)),
        ("pacingModeVersion", json::num(2.0)),
        ("currentSpeedReceiverVersion", json::num(1.0)),
        ("experimentalLaterStaminaMechanics", Value::Bool(spec.experimental_later_stamina_mechanics)),
        ("movementVersion", json::num(1.0)),
        ("laneSelectionVersion", json::num(4.0)),
        ("competitionMechanicsVersion", json::num(1.0)),
        ("skillEventVersion", json::num(1.0)),
        ("skillValueVersion", json::num(4.0)),
        ("rosterConditionVersion", json::num(2.0)),
        ("results", json::arr(results)),
        ("skillEvents", json::arr(skill_events_out)),
    ];
    if !reduced_reply {
        reply_fields.extend(vec![
            ("skillDetailObservationVersion", json::num(1.0)),
            ("skillDetailEvents", json::arr(prep.field.solvers.iter().enumerate().flat_map(|(i, solver)| {
                solver.borrow().skill_detail_events.iter().map(|(sid, detail, t)| json::obj(vec![
                    ("horseIndex", json::num(i as f64)), ("skillId", json::num(sid.parse::<i64>().unwrap() as f64)),
                    ("detailIndex", json::num(*detail as f64)), ("t", json::num(*t))
                ])).collect::<Vec<_>>()
            }).collect())),
            ("skillTargetObservationVersion", json::num(1.0)),
            ("skillTargetEvents", json::arr(prep.field.solvers.iter().enumerate().flat_map(|(i, solver)| {
                solver.borrow().skill_target_events.iter().map(|(sid, detail, t, targets)| json::obj(vec![
                    ("horseIndex", json::num(i as f64)), ("skillId", json::num(sid.parse::<i64>().unwrap() as f64)),
                    ("detailIndex", json::num(*detail as f64)), ("t", json::num(*t)),
                    ("abilityTargets", json::arr(targets.iter().map(|selection| match selection {
                        Some(indices) => json::arr(indices.iter().map(|index| json::num(*index as f64)).collect()),
                        None => json::Value::Null,
                    }).collect()))
                ])).collect::<Vec<_>>()
            }).collect())),
            ("additionalTargetObservationVersion", json::num(1.0)),
            ("additionalTargetEvents", json::arr(prep.field.solvers.iter().enumerate().flat_map(|(i, solver)| {
                solver.borrow().additional_target_events.iter().map(|(sid, detail, t, targets)| json::obj(vec![
                    ("horseIndex", json::num(i as f64)), ("skillId", json::num(sid.parse::<i64>().unwrap() as f64)),
                    ("detailIndex", json::num(*detail as f64)), ("t", json::num(*t)),
                    ("abilityIndexScope", Value::String("runtime_subset".to_string())),
                    ("abilityTargets", json::arr(targets.iter().map(|selection| match selection {
                        Some(indices) => json::arr(indices.iter().map(|index| json::num(*index as f64)).collect()),
                        None => json::Value::Null,
                    }).collect()))
                ])).collect::<Vec<_>>()
            }).collect())),
            ("competitionEvents", json::arr(state.competition_events.clone())),
            ("conservePowerEvents", json::arr(std::mem::take(&mut *prep.hooks.conserve_events.borrow_mut()))),
        ]);
    }
    reply_fields.extend(vec![
        ("playerLastSpurtTime", json::num(state.player_last_spurt_t.unwrap_or(t))),
        ("playerHorseIndex", json::num(spec.player_horse_index as f64)),
    ]);
    if spec.tick_fields {
        let s = prep.field.solvers[spec.player_horse_index].borrow();
        let ghosts = json::arr(s.ghost_ticks.iter().map(|(id, tick)| json::arr(vec![
            Value::String(id.clone()), json::num(*tick as f64)])).collect());
        let mut owned: Vec<(i64, i64)> = Vec::new();
        let mut seen = BTreeSet::new();
        for (id, _, _) in &spec.horses[spec.player_horse_index].skills {
            let Ok(numeric) = id.parse::<i64>() else { continue };
            if !seen.insert(numeric) { continue; }
            owned.push((numeric, s.first_fire.get(&numeric).copied().unwrap_or(-1)));
        }
        owned.sort();
        let fires = json::arr(owned.into_iter().map(|(id, tick)| json::arr(vec![
            json::num(id as f64), json::num(tick as f64)])).collect());
        drop(s);
        reply_fields.push(("ghostTickVersion", json::num(1.0)));
        reply_fields.push(("ghostTicks", ghosts));
        reply_fields.push(("skillFirstFire", fires));
    }
    let mut result = json::obj(reply_fields);
    if spec.trace_conserve_power {
        if let Value::Object(map) = &mut result {
            map.insert("conservePowerDiagnosticVersion".into(), json::num(1.));
            map.insert("conservePowerDiagnostics".into(), json::arr(
                prep.field.solvers.iter().enumerate().map(|(i, solver)| {
                    let s = solver.borrow();
                    s.cp_clean.diagnostics(i, s.cp_acc)
                }).collect()));
        }
    }
    if spec.single_mode {
        if let Value::Object(map) = &mut result { map.insert("singleModeVersion".to_string(), json::num(1.0)); }
    }
    if retail_runtime {
        if let Value::Object(map) = &mut result { map.insert("postFinishMovementVersion".to_string(), json::num(1.0)); }
    }
    if spec.experimental_grid {
        if let Value::Object(map) = &mut result { map.insert("experimentalGridVersion".to_string(), json::num(1.0)); }
    }
    let _ = course_distance;
    Ok(result)
}

fn install_hooks(field: &RaceField, spec: &RaceSpec, hooks: &HookState) {
    for (i, cell) in field.solvers.iter().enumerate() {
        let unique_ids: BTreeSet<String> = spec.horses[i].skills.iter()
            .filter(|(_, _, is_unique)| *is_unique)
            .map(|(id, _, _)| id.clone())
            .collect();
        let (activate, deactivate) = make_hooks(i, unique_ids, hooks);
        cell.borrow_mut().set_skill_hooks(activate, deactivate);
    }
}

fn prefixed_hooks(prefix: &HookState, snapshot: &RaceSnapshot) -> HookState {
    let mut skill_events = prefix.skill_events.borrow()[..snapshot.skill_events_len].to_vec();
    skill_events.shrink_to_fit();
    let conserve_events = prefix.conserve_events.borrow()[..snapshot.conserve_events_len].to_vec();
    HookState {
        skill_events: Rc::new(RefCell::new(skill_events)),
        conserve_events: Rc::new(RefCell::new(conserve_events)),
        kakari_start: Rc::new(RefCell::new(snapshot.kakari_start.clone())),
        pending_skills: Rc::new(RefCell::new(snapshot.pending_skills.clone())),
        pending_sequence: Rc::new(Cell::new(snapshot.pending_sequence)),
        startup_repeats: Rc::new(RefCell::new(snapshot.startup_repeats.clone())),
    }
}

fn variant_spec(base: &RaceSpec, skills: &[(String, i32, bool)]) -> RaceSpec {
    let mut spec = base.clone();
    spec.ghosts.clear();
    spec.tick_fields = false;
    spec.horses[spec.player_horse_index].skills = skills.to_vec();
    spec
}

fn resume(inputs: &RunInputs, snapshot: &RaceSnapshot, prefix_frames: &ReplayFrames,
    prefix_hooks: &HookState, parameter_orders: &[Vec<usize>], variant: &VariantSpec,
    spec: &RaceSpec) -> Result<Value, String> {
    let hooks = prefixed_hooks(prefix_hooks, snapshot);
    let mut field = snapshot.field.clone();
    install_hooks(&field, spec, &hooks);
    field.solvers[spec.player_horse_index].borrow_mut()
        .install_skill_set(&variant.skills, &inputs.spec.horses[inputs.spec.player_horse_index].skills);
    let mut prep = ForkRun {
        inputs,
        spec,
        course: course_data::get_course(spec.course_id),
        dt: if inputs.retail_runtime { 0.0666_f32 as f64 } else { DT },
        field,
        state: snapshot.state.clone(),
        hooks,
        frames: Some(replay_worker::FrameCollector::new(None, inputs.spec.horses.len())?),
        parameter_orders: parameter_orders.to_vec(),
    };
    let (reply, frames) = drive(&mut prep, None, false)?;
    let reply = reply.expect("resumed race finishes");
    let mut frames = match frames {
        replay_worker::CollectedFrames::Numeric(frames) => frames,
        replay_worker::CollectedFrames::Encoded(_) => {
            return Err("fork resume cannot encode frames".to_string());
        }
    };
    frames.prepend_from(prefix_frames, snapshot.frame_len);
    Ok(encode_frames(reply, frames, inputs.retain_all_frames))
}

pub(crate) struct VariantSpec {
    pub id: String,
    pub skills: Vec<(String, i32, bool)>,
    /// Seed-independent refusal found at request validation.
    pub fallback: Option<String>,
}

pub(crate) struct VariantOutcome {
    pub id: String,
    pub reply: Option<Value>,
    pub fork_tick: i64,
    pub copied: bool,
    pub fallback: Option<String>,
    pub races: i64,
}

pub(crate) struct Outcome {
    pub incumbent: Value,
    pub variants: Vec<VariantOutcome>,
    pub races: i64,
    pub forkable: usize,
}

pub(crate) fn run(inputs: &RunInputs, _seed: i64, variants: &[VariantSpec],
    variant_init: &mut dyn FnMut(&RaceSpec) -> Result<retail_initialization::Initialization, String>)
    -> Result<Outcome, String> {
    let spec = inputs.spec;
    if !spec.tick_fields {
        return Err("fork requires ghostSkills".to_string());
    }
    if !inputs.retail_runtime || !inputs.paired_streams {
        return Err("fork requires the paired retail runtime".to_string());
    }
    if inputs.retail.is_none() {
        return Err("fork requires retail initialization".to_string());
    }

    let mut incumbent = build_run(inputs, new_hooks())?;
    let (incumbent_reply, incumbent_frames) = drive(&mut incumbent, None, false)?;
    let incumbent_reply = incumbent_reply.expect("incumbent race finishes");
    let incumbent_frames = match incumbent_frames {
        replay_worker::CollectedFrames::Numeric(frames) => frames,
        replay_worker::CollectedFrames::Encoded(_) => {
            return Err("fork incumbent cannot encode frames".to_string());
        }
    };
    let incumbent_hooks = incumbent.hooks;

    let ghost_ticks: BTreeMap<String, i64> = match incumbent_reply.get("ghostTicks") {
        Some(Value::Array(rows)) => rows.iter().filter_map(|row| {
            let cells = row.as_array()?;
            let id = cells.first()?.as_str()?.to_string();
            Some((id, cells.get(1)?.as_f64()? as i64))
        }).collect(),
        _ => BTreeMap::new(),
    };
    let first_fire: BTreeMap<i64, i64> = match incumbent_reply.get("skillFirstFire") {
        Some(Value::Array(rows)) => rows.iter().filter_map(|row| {
            let cells = row.as_array()?;
            Some((cells.first()?.as_f64()? as i64, cells.get(1)?.as_f64()? as i64))
        }).collect(),
        _ => BTreeMap::new(),
    };

    let player = spec.player_horse_index;
    let incumbent_ids: BTreeSet<String> = spec.horses[player].skills.iter()
        .map(|(id, _, _)| id.clone()).collect();
    let mut plans: Vec<(i64, i64, usize)> = Vec::new(); // (fork tick, calls done, variant index)
    let mut outcomes: Vec<Option<VariantOutcome>> = Vec::new();
    outcomes.resize_with(variants.len(), || None);

    for (index, variant) in variants.iter().enumerate() {
        if let Some(reason) = &variant.fallback {
            outcomes[index] = Some(fallback(variant, reason.clone(), variant_init, inputs)?);
            continue;
        }
        let target: BTreeSet<&str> = variant.skills.iter().map(|(id, _, _)| id.as_str()).collect();
        let adds: Vec<&str> = target.iter().copied()
            .filter(|id| !incumbent_ids.contains(*id)).collect();
        let drops: Vec<&str> = incumbent_ids.iter().map(String::as_str)
            .filter(|id| !target.contains(id)).collect();
        let changed = adds.len() + drops.len();
        let mut earliest: Option<i64> = None;
        for add in &adds {
            let tick = *ghost_ticks.get(*add)
                .ok_or_else(|| format!("fork: variant {} adds skill {add}, which ghostSkills does not list", variant.id))?;
            if tick >= 0 { earliest = Some(earliest.map_or(tick, |e| e.min(tick))); }
        }
        for drop in &drops {
            let Ok(numeric) = drop.parse::<i64>() else { continue };
            let tick = *first_fire.get(&numeric).unwrap_or(&-1);
            if tick >= 0 { earliest = Some(earliest.map_or(tick, |e| e.min(tick))); }
        }
        let Some(earliest) = earliest else {
            outcomes[index] = Some(VariantOutcome {
                id: variant.id.clone(), reply: None, fork_tick: -1, copied: true,
                fallback: None, races: 0,
            });
            continue;
        };
        let tick = if changed > 1 { (earliest - 1).max(0) } else { earliest };
        if tick < 1 {
            outcomes[index] = Some(fallback(variant, "changes at tick 0".to_string(),
                variant_init, inputs)?);
            continue;
        }
        plans.push((tick, tick - 1, index));
    }

    let mut ticks: Vec<i64> = plans.iter().map(|&(_, calls, _)| calls).collect();
    ticks.sort_unstable();
    ticks.dedup();
    let prefix_frames;
    let prefix_hooks;
    let snapshots;
    if ticks.is_empty() {
        prefix_frames = ReplayFrames::new(spec.horses.len());
        prefix_hooks = incumbent_hooks;
        snapshots = Vec::new();
    } else {
        let mut sink = SnapshotSink { ticks, next: 0, snapshots: Vec::new() };
        let mut prefix_run = build_run(inputs, new_hooks())?;
        let (_, frames) = drive(&mut prefix_run, Some(&mut sink), true)?;
        prefix_hooks = prefix_run.hooks;
        prefix_frames = match frames {
            replay_worker::CollectedFrames::Numeric(frames) => frames,
            replay_worker::CollectedFrames::Encoded(_) => {
                return Err("fork prefix cannot encode frames".to_string());
            }
        };
        snapshots = sink.snapshots;
    }

    let mut races = 1i64 + i64::from(!snapshots.is_empty());
    let mut forkable = 0usize;
    for &(tick, calls, index) in &plans {
        if outcomes[index].is_some() { continue; }
        let variant = &variants[index];
        let snapshot = snapshots.iter().find(|snapshot| snapshot.state.calls == calls)
            .ok_or_else(|| format!("fork: no snapshot at call {calls} for variant {}", variant.id))?;
        let spec = variant_spec(spec, &variant.skills);
        let reply = resume(inputs, snapshot, &prefix_frames, &prefix_hooks,
            &incumbent.parameter_orders, variant, &spec)?;
        outcomes[index] = Some(VariantOutcome {
            id: variant.id.clone(), reply: Some(reply), fork_tick: tick, copied: false,
            fallback: None, races: 1,
        });
        forkable += 1;
    }
    for index in 0..variants.len() {
        let Some(outcome) = outcomes[index].take() else {
            return Err(format!("fork: variant {} has no outcome", variants[index].id));
        };
        if !outcome.copied { outcomes[index] = Some(outcome); continue; }
        let mut reply = incumbent_reply.clone();
        if let Value::Object(map) = &mut reply {
            map.remove("ghostTickVersion");
            map.remove("ghostTicks");
            map.remove("skillFirstFire");
        }
        let reply = encode_frames(reply, incumbent_frames.clone(), inputs.retain_all_frames);
        outcomes[index] = Some(VariantOutcome {
            id: outcome.id.clone(), reply: Some(reply), fork_tick: -1, copied: true,
            fallback: None, races: 0,
        });
    }
    let incumbent = encode_frames(incumbent_reply, incumbent_frames, inputs.retain_all_frames);
    let variants: Vec<VariantOutcome> = outcomes.into_iter().map(Option::unwrap).collect();
    for variant in &variants { races += variant.races; }
    Ok(Outcome { incumbent, variants, races, forkable })
}

fn fallback(variant: &VariantSpec, reason: String,
    variant_init: &mut dyn FnMut(&RaceSpec) -> Result<retail_initialization::Initialization, String>,
    inputs: &RunInputs) -> Result<VariantOutcome, String> {
    let spec = variant_spec(inputs.spec, &variant.skills);
    let mut init = variant_init(&spec)?;
    let mut roster = None;
    let reply = run_race(&spec, inputs.conditions, Some(&mut init), inputs.retail_sections,
        inputs.retail_runtime, inputs.paired_streams, inputs.world_geometry.clone(), false,
        inputs.retain_all_frames, inputs.capture_frames, inputs.reduced_reply, None, &mut roster)?;
    Ok(VariantOutcome {
        id: variant.id.clone(), reply: Some(reply), fork_tick: -1, copied: false,
        fallback: Some(reason), races: 1,
    })
}






