//! Prepared, thread-confined races with fresh mutable state for every seed.
use crate::*;

fn initialize_tables() -> Result<(), String> {
    static READY: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    READY.get_or_init(|| {
        course_data::init_courses(load_course_table(COURSE_DATA_JSON)?);
        Ok(())
    }).clone()
}

fn conditions() -> &'static BTreeMap<String, activation_conditions::Condition> {
    static TABLE: std::sync::OnceLock<BTreeMap<String, activation_conditions::Condition>> = std::sync::OnceLock::new();
    TABLE.get_or_init(activation_conditions::build_conditions)
}

/// Immutable race preparation plus reusable roster facts. Create one on each
/// calling thread. The handle cannot be sent between threads or shared by them.
pub struct PreparedRace {
    spec: RaceSpec,
    skills: Rc<SkillTable>,
    initialization: Option<retail_initialization::PreparedInitialization>,
    retail_sections: bool,
    retail_runtime: bool,
    paired_streams: bool,
    world_geometry: Option<Rc<retail_geometry::CourseGeometry>>,
    startup_pass: bool,
    retain_all_frames: bool,
    gate_perm: Option<Vec<usize>>,
    signature: Option<Value>,
    roster: Option<PreparedRoster>,
    /// Seed-independent initialization facts of the player's ghost skills.
    ghosts: Vec<retail_initialization::ExtraSkillFacts>,
    /// The player's wisdom lottery chance, as `initialize` reads it.
    ghost_chance: f32,
    /// The raw skill table, for fork eligibility checks and variant setup.
    raw_skills: Rc<Value>,
    /// One roster cache per gate for the gated run path. The field order, and
    /// so the per-runner roster rows, differ per gate.
    gate_rosters: Vec<Option<PreparedRoster>>,
}

/// One session's skill table: the parsed `skillData` value and its decoded
/// form. A worker session registers it once and every request that omits
/// skillData shares it, so the 357 KB table parses once per session.
pub(crate) struct SessionSkills {
    raw: Value,
    decoded: Rc<SkillTable>,
}

// Per thread because a PreparedRace is confined to the thread that created it,
// so a worker session (one thread) is exactly the sharing scope.
thread_local! {
    static SESSION_SKILLS: std::cell::RefCell<Option<Rc<SessionSkills>>> = const { std::cell::RefCell::new(None) };
}

/// Register the skill table this thread's preparations share. Requests that
/// omit `skillData` then prepare from it instead of resending the table text.
pub fn register_skill_table(json_text: &str) -> Result<(), String> {
    let raw = json::parse(json_text)?;
    let decoded = Rc::new(load_skill_value(&raw)?);
    SESSION_SKILLS.with(|cell| *cell.borrow_mut() = Some(Rc::new(SessionSkills { raw, decoded })));
    Ok(())
}

/// Drop this thread's session table. Hosts that mix sessions on one thread (a
/// test harness) call it before preparing requests that carry their own table.
pub fn clear_skill_table() {
    SESSION_SKILLS.with(|cell| *cell.borrow_mut() = None);
}

fn session_skills() -> Option<Rc<SessionSkills>> {
    SESSION_SKILLS.with(|cell| cell.borrow().clone())
}

impl PreparedRace {
    /// Prepare a conventional JSON request. Only the seed changes between runs.
    /// Preparation cost is separate from per-seed simulation cost.
    pub fn new(input: &str) -> Result<Self, String> {
        initialize_tables()?;
        let input = json::parse(input)?;
        let session = match input.get("skillData") {
            Some(_) => None,
            None => session_skills(),
        };
        Self::prepare_with(input, None, session)
    }

    /// Prepare a parsed request. `skills`, when given, must be the decoded
    /// table of the request's `skillData` (or of the bundled table).
    pub(crate) fn prepare(input: Value, skills: Option<Rc<SkillTable>>) -> Result<Self, String> {
        Self::prepare_with(input, skills, None)
    }

    /// As `prepare`, plus the session table that answers a request omitting
    /// `skillData`. The raw value feeds retail initialization, the decoded form
    /// the run, so neither is rebuilt per prepare.
    fn prepare_with(input: Value, skills: Option<Rc<SkillTable>>, session: Option<Rc<SessionSkills>>) -> Result<Self, String> {
        let (input, gate_perm) = gate_order(input)?;
        let session = match input.get("skillData") {
            Some(_) => None,
            None => session,
        };
        let raw_skills: &Value = match (&session, input.get("skillData")) {
            (_, Some(data)) => data,
            (Some(table), None) => &table.raw,
            (None, None) => bundled_skills()?,
        };
        let skills: Rc<SkillTable> = match skills {
            Some(skills) => skills,
            None => match &session {
                Some(table) => table.decoded.clone(),
                None => Rc::new(load_skill_value(raw_skills)?),
            },
        };
        let spec = parse_race_spec(&input)?;
        let course = bundled_courses()?.get(&spec.course_id.to_string())
            .ok_or("Missing retail course")?;
        let retail_runtime = input.get("experimentalRetailRuntime").and_then(Value::as_bool) == Some(true);
        if spec.trace_conserve_power && !retail_runtime {
            return Err("traceConservePower requires experimentalRetailRuntime".into());
        }
        let startup_pass = match input.get("experimentalRetailStartup") {
            None => false,
            Some(value) => value.as_bool().ok_or("experimentalRetailStartup must be a boolean")?,
        };
        if startup_pass && !retail_runtime {
            return Err("experimentalRetailStartup requires the experimental runtime".into());
        }
        let world_geometry = if input.get("experimentalRetailGeometry").and_then(Value::as_bool) == Some(true) {
            if !retail_runtime || spec.experimental_grid {
                return Err("World geometry requires the experimental runtime and standard starting grid".into());
            }
            Some(bundled_geometry(spec.course_id, course_data::get_course(spec.course_id).distance as f32)?)
        } else { None };
        let retail_sections = input.get("experimentalRetailSections").and_then(Value::as_bool) == Some(true);
        let paired_streams = input.get("pairedRandomStreams").and_then(Value::as_bool) == Some(true);
        let initialization = if input.get("experimentalRetailInitialization").and_then(Value::as_bool) == Some(true)
            || retail_sections || retail_runtime {
            let horses = spec.horses.iter().map(|horse| {
                Ok(json::obj(vec![
                    ("skills", Value::Array(horse.skills.iter().map(|(sid, level, _)| json::obj(vec![
                        ("skill_id", json::num(sid.parse::<f64>().unwrap_or(0.))),
                        ("level", json::num(*level as f64)),
                    ])).collect())),
                    ("base_wisdom", json::num(race_solver_builder::ranked_base_stat(
                        horse.wisdom, horse.mood, horse.team_rank) as f64)),
                    ("running_style", json::num(Strategy::parse_str(&horse.strategy_str)?.base_running_style() as f64)),
                ]))
            }).collect::<Result<Vec<_>, String>>()?;
            Some(retail_initialization::PreparedInitialization::new(&horses, course, raw_skills,
                bundled_parameters()?.get("parameters").ok_or("Missing retail parameters")?, paired_streams)?)
        } else { None };
        let gate_roster_count = spec.horses.len();
        let ghosts = if spec.tick_fields {
            spec.ghosts.iter().map(|(sid, _, _)| retail_initialization::extra_skill_facts(raw_skills, sid))
                .collect::<Result<Vec<_>, String>>()?
        } else { Vec::new() };
        let ghost_chance = {
            let player = &spec.horses[spec.player_horse_index];
            let base = race_solver_builder::ranked_base_stat(player.wisdom, player.mood, player.team_rank) as f32;
            (100.0 - 9000.0 / base).max(20.0)
        };
        Ok(Self { spec, skills, initialization, retail_sections, retail_runtime, paired_streams,
            world_geometry, startup_pass, retain_all_frames: input.get("retainAllFrames").and_then(Value::as_bool) == Some(true),
            gate_perm, signature: input.get("dataSignature").cloned(), roster: None, ghosts, ghost_chance,
            raw_skills: Rc::new(raw_skills.clone()),
            gate_rosters: (0..gate_roster_count).map(|_| None).collect() })
    }

    /// Run one independent seed with every mutable solver, RNG, timer and
    /// activation observer rebuilt. The result owns its complete selected replay.
    pub fn run(&mut self, seed: i64) -> Result<Simulation, String> {
        self.run_value(seed, true).map(|value| Simulation { value })
    }

    /// Run one seed against a per-run gate. The prepared request holds the
    /// gate-0 field (request position k rides gate k, player at index 0), so a
    /// build prepares once and every draw of the seed's gate reuses it. The
    /// reply is byte-identical to a request prepared for that gate.
    pub fn run_gated(&mut self, seed: i64, gate: i32) -> Result<Simulation, String> {
        self.run_gated_value(seed, gate, true).map(|value| Simulation { value })
    }

    /// The gate-0 field at `gate`: the player moves to that gate and the other
    /// runners fill the remaining gates in request order. Position k always
    /// rides gate k, which is the layout the request builders emit.
    fn gated_order(&self, gate: usize) -> Result<Vec<usize>, String> {
        let count = self.spec.horses.len();
        if gate >= count { return Err(format!("gate {gate} is outside the {count}-runner field")); }
        Ok((0..count).map(|k| if k < gate { k + 1 } else if k == gate { 0 } else { k }).collect())
    }

    /// Reorder `horses` so position k holds the runner `order[k]` names.
    fn reorder_horses(horses: &mut Vec<HorseInputSpec>, order: &[usize]) {
        let mut slots: Vec<Option<HorseInputSpec>> = horses.drain(..).map(Some).collect();
        for &source in order {
            if let Some(horse) = slots.get_mut(source).and_then(Option::take) { horses.push(horse); }
        }
    }

    fn run_gated_value(&mut self, seed: i64, gate: i32, capture_frames: bool) -> Result<Value, String> {
        let gate = usize::try_from(gate).map_err(|_| "gate must be non-negative".to_string())?;
        let order = self.gated_order(gate)?;
        let mut inverse = vec![0usize; order.len()];
        for (position, &source) in order.iter().enumerate() { inverse[source] = position; }
        let player = std::mem::replace(&mut self.spec.player_horse_index, gate);
        Self::reorder_horses(&mut self.spec.horses, &order);
        // The request layout rides gate k at position k, so a reordered field
        // needs its gate assignment rewritten to the new positions.
        for (position, horse) in self.spec.horses.iter_mut().enumerate() { horse.gate_index = position as i32; }
        let mut roster = self.gate_rosters[gate].take();
        let result = self.run_core(seed, Some(&order), capture_frames, false, &mut roster);
        self.gate_rosters[gate] = roster;
        Self::reorder_horses(&mut self.spec.horses, &inverse);
        for (position, horse) in self.spec.horses.iter_mut().enumerate() { horse.gate_index = position as i32; }
        self.spec.player_horse_index = player;
        result
    }

    /// `run` as the worker's reply value. Without `capture_frames` the reply
    /// carries no replay frames or frame metadata; every other key is unchanged.
    pub(crate) fn run_value(&mut self, seed: i64, capture_frames: bool) -> Result<Value, String> {
        let mut roster = self.roster.take();
        let result = self.run_core(seed, None, capture_frames, false, &mut roster);
        self.roster = roster;
        result
    }

    /// Run one seed for a caller that only needs the compact record: the reply
    /// omits the detailed event arrays the compact builder never reads.
    pub fn run_reduced(&mut self, seed: i64) -> Result<Simulation, String> {
        self.run_reduced_value(seed, true).map(|value| Simulation { value })
    }

    pub(crate) fn run_reduced_value(&mut self, seed: i64, capture_frames: bool) -> Result<Value, String> {
        let mut roster = self.roster.take();
        let result = self.run_core(seed, None, capture_frames, true, &mut roster);
        self.roster = roster;
        result
    }

    fn run_core(&mut self, seed: i64, order: Option<&[usize]>, capture_frames: bool, reduced_reply: bool,
                roster: &mut Option<PreparedRoster>) -> Result<Value, String> {
        self.spec.seed = seed;
        let mut initialization = self.initialization.as_ref().map(|plan| {
            let seed = i32::try_from(seed).map_err(|_| "Retail seed must be a signed 32-bit integer".to_string())?;
            match order {
                Some(order) => plan.initialize_permuted(seed, order),
                None => plan.initialize(seed),
            }
        }).transpose()?;
        if let (Some(init), false) = (initialization.as_mut(), self.ghosts.is_empty()) {
            // Only keyed substreams are read here, so the incumbent's shared
            // initialization stream and every owned skill stay untouched.
            let seed = i32::try_from(seed).map_err(|_| "Retail seed must be a signed 32-bit integer".to_string())?;
            let course = bundled_courses()?.get(&self.spec.course_id.to_string())
                .ok_or("Missing retail course")?;
            let player = self.spec.player_horse_index;
            let row = init.horses.get_mut(player).ok_or("player index outside the field")?;
            for facts in &self.ghosts {
                retail_initialization::apply_extra_skill(row, seed, player, facts, course, self.ghost_chance)?;
            }
        }
        let mut value = race_solver_builder::with_skills(self.skills.clone(), || run_race(
            &self.spec, conditions(), initialization.as_mut(), self.retail_sections, self.retail_runtime,
            self.paired_streams, self.world_geometry.clone(), self.startup_pass, self.retain_all_frames, capture_frames,
            reduced_reply, None, roster))?;
        if let Value::Object(map) = &mut value {
            map.insert("experimentalRetailInitialization".into(), Value::Bool(initialization.is_some()));
            // Only paired replies carry the key, so default-mode replies stay
            // byte-identical to the pinned engine.
            if self.paired_streams { map.insert("pairedRandomStreams".into(), Value::Bool(true)); }
            if let Some(signature) = &self.signature { map.insert("dataSignature".into(), signature.clone()); }
        }
        if let Some(perm) = &self.gate_perm { restore_request_order(&mut value, perm); }
        Ok(value)
    }

    /// One incumbent race plus one forked race per variant. Each variant's
    /// reply is what a plain run of its own skill set would answer; a variant
    /// whose changed skills never fire copies the incumbent's reply without
    /// the ghost tick keys (it charges no race). `reduced_reply` and
    /// `capture_frames` follow the compact and full entry conventions.
    pub fn run_fork(&mut self, seed: i64, variants_json: &str, capture_frames: bool,
        reduced_reply: bool) -> Result<ForkReplies, String> {
        self.run_fork_at(seed, None, variants_json, capture_frames, reduced_reply)
    }

    /// `run_fork` for a seed raced at its own gate from the gate-0 request.
    /// The replies are byte-identical to a request prepared for that gate,
    /// the same contract `run_gated` holds.
    pub fn run_fork_gated(&mut self, seed: i64, gate: i32, variants_json: &str,
        capture_frames: bool, reduced_reply: bool) -> Result<ForkReplies, String> {
        self.run_fork_at(seed, Some(gate), variants_json, capture_frames, reduced_reply)
    }

    fn run_fork_at(&mut self, seed: i64, gate: Option<i32>, variants_json: &str,
        capture_frames: bool, reduced_reply: bool) -> Result<ForkReplies, String> {
        let variants = parse_fork_variants(variants_json)?;
        if variants.is_empty() {
            return Ok(ForkReplies::refused("no variants"));
        }
        if !self.spec.tick_fields {
            return Err("run_fork requires ghostSkills in the prepared request".to_string());
        }
        let mut spec = self.spec.clone();
        spec.seed = seed;
        let mut order = None;
        if let Some(gate) = gate {
            let gate = usize::try_from(gate).map_err(|_| "gate must be non-negative".to_string())?;
            let gate_order = self.gated_order(gate)?;
            Self::reorder_horses(&mut spec.horses, &gate_order);
            spec.player_horse_index = gate;
            for (position, horse) in spec.horses.iter_mut().enumerate() { horse.gate_index = position as i32; }
            order = Some(gate_order);
        }
        let seed32 = i32::try_from(seed).map_err(|_| "Retail seed must be a signed 32-bit integer".to_string())?;
        let mut initialization = self.initialization.as_ref().map(|plan| match &order {
            Some(order) => plan.initialize_permuted(seed32, order),
            None => plan.initialize(seed32),
        }).transpose()?;
        if let Some(init) = initialization.as_mut() {
            // Keyed substreams only, so the incumbent keeps its own trajectory.
            let course = bundled_courses()?.get(&spec.course_id.to_string())
                .ok_or("Missing retail course")?;
            let player = spec.player_horse_index;
            let row = init.horses.get_mut(player).ok_or("player index outside the field")?;
            for facts in &self.ghosts {
                retail_initialization::apply_extra_skill(row, seed32, player, facts, course, self.ghost_chance)?;
            }
        }
        if let Some(reason) = self.fork_seed_refusal(&spec)? {
            return Ok(ForkReplies::refused(&reason));
        }
        let mut variant_specs = Vec::with_capacity(variants.len());
        for variant in &variants {
            let fallback = self.fork_variant_refusal(&spec, variant)?;
            variant_specs.push(fork::VariantSpec {
                id: variant.id.clone(), skills: variant.skills.clone(), fallback,
            });
        }
        let inputs = fork::RunInputs {
            spec: &spec,
            conditions: conditions(),
            retail: initialization.as_ref(),
            retail_sections: self.retail_sections,
            retail_runtime: self.retail_runtime,
            paired_streams: self.paired_streams,
            startup_pass: self.startup_pass,
            world_geometry: self.world_geometry.clone(),
            capture_frames,
            reduced_reply,
            retain_all_frames: self.retain_all_frames,
        };
        let gate_order_ref = order.clone();
        let mut variant_init = |variant_spec: &RaceSpec| {
            self.variant_initialization(variant_spec, seed32, gate_order_ref.as_deref())
        };
        let outcome = race_solver_builder::with_skills(self.skills.clone(), || {
            fork::run(&inputs, seed, &variant_specs, &mut variant_init)
        })?;
        // A gated reply keeps the gate order, like `run_gated`. Only a request
        // that was itself reordered at preparation (legacy gate key) restores.
        let perm = self.gate_perm.as_ref();
        let ack = |value: Value| self.acknowledge(value, initialization.is_some(), perm);
        let mut replies = Vec::with_capacity(outcome.variants.len());
        for variant in outcome.variants {
            replies.push(ForkVariantReply {
                id: variant.id,
                reply: variant.reply.map(|reply| split_reply(ack(reply))),
                fork_tick: variant.fork_tick,
                copied: variant.copied,
                fallback: variant.fallback,
                races: variant.races,
            });
        }
        Ok(ForkReplies {
            incumbent: Some(split_reply(ack(outcome.incumbent))),
            variants: replies,
            races: outcome.races,
            fallback: None,
        })
    }

    /// The reply keys a prepared run adds around `run_race`.
    fn acknowledge(&self, mut value: Value, initialization: bool, perm: Option<&Vec<usize>>) -> Value {
        if let Value::Object(map) = &mut value {
            map.insert("experimentalRetailInitialization".into(), Value::Bool(initialization));
            if self.paired_streams { map.insert("pairedRandomStreams".into(), Value::Bool(true)); }
            if let Some(signature) = &self.signature { map.insert("dataSignature".into(), signature.clone()); }
        }
        if let Some(perm) = perm { restore_request_order(&mut value, perm); }
        value
    }

    /// A fresh retail initialization for one variant's skill set. A plain run
    /// of that set reads its own start-delay factors and skill facts, so a
    /// fallback race cannot reuse the incumbent's row. Only the player's row is
    /// rebuilt and the seed-independent plan is shared with the incumbent.
    fn variant_initialization(&self, spec: &RaceSpec, seed: i32, order: Option<&[usize]>)
        -> Result<retail_initialization::Initialization, String> {
        let base = self.initialization.as_ref()
            .ok_or("fork requires retail initialization")?;
        let player = spec.player_horse_index;
        let horse = spec.horses.get(player).ok_or("player index outside the field")?;
        let horse_json = json::obj(vec![
            ("skills", Value::Array(horse.skills.iter().map(|(sid, level, _)| json::obj(vec![
                ("skill_id", json::num(sid.parse::<f64>().unwrap_or(0.))),
                ("level", json::num(*level as f64)),
            ])).collect())),
            ("base_wisdom", json::num(race_solver_builder::ranked_base_stat(
                horse.wisdom, horse.mood, horse.team_rank) as f64)),
            ("running_style", json::num(Strategy::parse_str(&horse.strategy_str)?.base_running_style() as f64)),
        ]);
        let parameters = bundled_parameters()?.get("parameters").ok_or("Missing retail parameters")?;
        let plan = base.with_player(self.spec.player_horse_index, &horse_json, &self.raw_skills, parameters)?;
        match order {
            Some(order) => plan.initialize_permuted(seed, order),
            None => plan.initialize(seed),
        }
    }

    /// Refuse the whole seed when a ghost changes a field-level skill count
    /// another runner's condition reads: the incumbent's record would not be
    /// the plain build's record.
    fn fork_seed_refusal(&self, spec: &RaceSpec) -> Result<Option<String>, String> {
        for (id, _, _) in &spec.ghosts {
            if self.skill_count_read_by_other(spec, id, spec.player_horse_index) {
                return Ok(Some(format!("ghost skill {id} changes same_skill_horse_count")));
            }
        }
        Ok(None)
    }

    fn fork_variant_refusal(&self, spec: &RaceSpec, variant: &ForkVariant)
        -> Result<Option<String>, String> {
        let player = spec.player_horse_index;
        let base: BTreeSet<&str> = spec.horses[player].skills.iter()
            .map(|(id, _, _)| id.as_str()).collect();
        let target: BTreeSet<&str> = variant.skills.iter()
            .map(|(id, _, _)| id.as_str()).collect();
        let adds: Vec<&str> = target.iter().copied().filter(|id| !base.contains(*id)).collect();
        let drops: Vec<&str> = base.iter().copied().filter(|id| !target.contains(*id)).collect();
        let ghosts: BTreeSet<&str> = spec.ghosts.iter().map(|(id, _, _)| id.as_str()).collect();
        for add in &adds {
            if !ghosts.contains(*add) {
                return Err(format!("fork: variant {} adds skill {add}, which ghostSkills does not list",
                    variant.id));
            }
        }
        let base_style = Strategy::parse_str(&spec.horses[player].strategy_str)?;
        let nige = base_style.base_running_style() == 1;
        let field_pool = self.field_has_random_pool(spec);
        for id in adds.iter().chain(drops.iter()) {
            let effects = self.raw_effect_types(id);
            if effects.iter().any(|&kind| kind == 6) && nige {
                return Ok(Some(format!("skill {id} flips the Runaway style")));
            }
            if effects.iter().any(|&kind| kind == 37 || kind == 38) {
                return Ok(Some(format!("skill {id} is a random-activation reservation")));
            }
            if field_pool && self.pool_eligible(id) {
                return Ok(Some(format!("skill {id} can enter a random-activation pool")));
            }
        }
        for drop in &drops {
            for runner in 0..spec.horses.len() {
                if runner == player { continue; }
                if spec.horses[runner].skills.iter().any(|(id, _, _)| id == drop)
                    && self.raw_reads_skill_count(drop) {
                    return Ok(Some(format!("dropping {drop} changes same_skill_horse_count")));
                }
            }
        }
        Ok(None)
    }

    fn skill_count_read_by_other(&self, spec: &RaceSpec, id: &str, player: usize) -> bool {
        self.raw_reads_skill_count(id) && spec.horses.iter().enumerate()
            .any(|(index, horse)| index != player && horse.skills.iter().any(|(sid, _, _)| sid == id))
    }

    fn raw_reads_skill_count(&self, id: &str) -> bool {
        let Some(definition) = self.raw_skills.get(id) else { return false; };
        let Some(alternatives) = definition.get("alternatives").and_then(Value::as_array) else { return false; };
        alternatives.iter().any(|alternative| {
            ["precondition", "condition"].iter().any(|key| {
                alternative.get(key).and_then(Value::as_str)
                    .is_some_and(|text| text.contains("same_skill_horse_count"))
            })
        })
    }

    fn raw_effect_types(&self, id: &str) -> Vec<i64> {
        let mut out = Vec::new();
        let Some(definition) = self.raw_skills.get(id) else { return out; };
        let Some(alternatives) = definition.get("alternatives").and_then(Value::as_array) else { return out; };
        for alternative in alternatives {
            if let Some(effects) = alternative.get("effects").and_then(Value::as_array) {
                for effect in effects {
                    if let Some(kind) = effect.get("type").and_then(Value::as_f64) {
                        out.push(kind as i64);
                    }
                }
            }
        }
        out
    }

    fn pool_eligible(&self, id: &str) -> bool {
        let Some(definition) = self.raw_skills.get(id) else { return false; };
        let rarity = definition.get("rarity").and_then(Value::as_f64).unwrap_or(0.) as i64;
        matches!(rarity, 1 | 2 | 6) && race_solver_builder::random_activation_is_general(id)
    }

    fn field_has_random_pool(&self, spec: &RaceSpec) -> bool {
        spec.horses.iter().any(|horse| horse.skills.iter().any(|(id, _, _)| {
            self.raw_effect_types(id).iter().any(|&kind| matches!(kind, 36 | 37 | 38))
        }))
    }
}

pub struct ForkVariant {
    pub id: String,
    pub skills: Vec<(String, i32, bool)>,
}

/// One reply split into metadata JSON plus the GSIMRP01 frame packet, which is
/// what the wrappers build a compact record from without materializing frames.
pub struct ForkRecord {
    pub meta: String,
    pub packet: Vec<u8>,
}

pub struct ForkVariantReply {
    pub id: String,
    pub reply: Option<ForkRecord>,
    pub fork_tick: i64,
    pub copied: bool,
    pub fallback: Option<String>,
    pub races: i64,
}

pub struct ForkReplies {
    pub incumbent: Option<ForkRecord>,
    pub variants: Vec<ForkVariantReply>,
    pub races: i64,
    /// Set when the seed was not raced at all and the caller must use the
    /// ordinary entry.
    pub fallback: Option<String>,
}

fn split_reply(mut value: Value) -> ForkRecord {
    let mut meta = String::new();
    let mut packet = Vec::new();
    crate::binary_replay::encode(&mut value, &mut meta, &mut packet);
    ForkRecord { meta, packet }
}

impl ForkReplies {
    fn refused(reason: &str) -> Self {
        Self { incumbent: None, variants: Vec::new(), races: 0, fallback: Some(reason.to_string()) }
    }
}

fn parse_fork_variants(text: &str) -> Result<Vec<ForkVariant>, String> {
    let value = json::parse(text)?;
    let entries = value.as_array().ok_or("fork variants must be an array")?;
    let mut variants = Vec::with_capacity(entries.len());
    let mut ids = BTreeSet::new();
    for (index, entry) in entries.iter().enumerate() {
        let id = match entry.get("id") {
            Some(Value::String(id)) => id.clone(),
            Some(_) => return Err("fork variant id must be a string".to_string()),
            None => format!("v{index}"),
        };
        if !ids.insert(id.clone()) {
            return Err(format!("fork variant id {id} is duplicated"));
        }
        let skills_raw = entry.get("skills").and_then(Value::as_array)
            .ok_or_else(|| format!("fork variant {id} needs a skills array"))?;
        let mut skills = Vec::with_capacity(skills_raw.len());
        for skill in skills_raw {
            skills.push(crate::skill_id_and_level(skill)?);
        }
        variants.push(ForkVariant { id, skills });
    }
    Ok(variants)
}

/// Owned output. Frame views borrow this result and remain valid until it drops.
pub struct Simulation { value: Value }

impl Simulation {
    pub fn frames(&self) -> &crate::ReplayFrames {
        match self.value.get("frames") {
            Some(Value::ReplayFrames(frames)) => frames,
            _ => unreachable!("Prepared runs always retain numeric replay storage"),
        }
    }

    pub fn write_json(&self, destination: &mut String) {
        json::to_string_into(&self.value, destination);
    }

    /// Consume the result, replacing both caller-owned buffers with its binary
    /// replay packet and JSON metadata. Existing capacity can be reused.
    pub fn into_binary(mut self, metadata: &mut String, packet: &mut Vec<u8>) {
        binary_replay::encode(&mut self.value, metadata, packet);
    }
}

#[cfg(test)]
mod ghost_tick_tests {
    use super::*;

    /// The example race with the retail runtime and the player's own skill list.
    fn request(skills: &[i64], ghosts: Option<&[i64]>, paired: bool) -> Value {
        let line = include_str!("../examples/race.jsonl").trim();
        let mut base = json::parse(line).expect("example request parses");
        if let Value::Object(map) = &mut base {
            map.insert("experimentalRetailRuntime".into(), Value::Bool(true));
            map.insert("experimentalRetailInitialization".into(), Value::Bool(true));
            map.insert("experimentalRetailSections".into(), Value::Bool(true));
            map.insert("pairedRandomStreams".into(), Value::Bool(paired));
            let pi = map.get("playerHorseIndex").and_then(Value::as_f64).unwrap_or(0.) as usize;
            if let Some(Value::Array(horses)) = map.get_mut("horses") {
                if let Some(Value::Object(horse)) = horses.get_mut(pi) {
                    horse.insert("skills".into(), json::arr(skills.iter().map(|&id| json::obj(vec![
                        ("skillId", json::num(id as f64)), ("level", json::num(1.))])).collect()));
                }
            }
            if let Some(ghosts) = ghosts {
                map.insert("ghostSkills".into(), json::arr(ghosts.iter().map(|&id| json::obj(vec![
                    ("skillId", json::num(id as f64)), ("level", json::num(1.))])).collect()));
            }
        }
        base
    }

    fn run(race: &mut PreparedRace, seed: i64) -> Value {
        let mut out = String::new();
        race.run(seed).expect("run").write_json(&mut out);
        json::parse(&out).expect("reply parses")
    }

    fn tick_of(reply: &Value, key: &str, id: i64) -> i64 {
        let rows = reply.get(key).and_then(Value::as_array).unwrap_or_else(|| panic!("{key} array"));
        for row in rows {
            let cells = row.as_array().expect("tick pair");
            let matches = cells[0].as_str() == Some(id.to_string().as_str())
                || cells[0].as_f64() == Some(id as f64);
            if matches { return cells[1].as_f64().unwrap() as i64; }
        }
        panic!("{key} has no row for {id}");
    }

    #[test]
    fn ghost_tick_matches_the_owned_first_fire_and_changes_nothing() {
        let seed = 20261115i64;
        let owned = [100011i64, 200011];
        let added = [203281i64, 200331];
        let mut incumbent = PreparedRace::new(&json::to_string(&request(&owned, None, true))).expect("incumbent");
        let added_owned: Vec<i64> = owned.iter().chain(added.iter()).copied().collect();
        let mut candidate = PreparedRace::new(&json::to_string(&request(&added_owned, Some(&[]), true))).expect("candidate");
        let mut ghost = PreparedRace::new(&json::to_string(&request(&owned, Some(&added), true))).expect("ghost");
        let inc = run(&mut incumbent, seed);
        let cand = run(&mut candidate, seed);
        let mut g = run(&mut ghost, seed);
        // 203281's condition is always==1, so it fires at the constructor pass.
        assert_eq!(tick_of(&g, "ghostTicks", 203281), 0, "a static ghost fires at tick 0");
        assert_eq!(tick_of(&cand, "skillFirstFire", 203281), 0, "ownership fires it at tick 0");
        assert_eq!(tick_of(&g, "ghostTicks", 200331), tick_of(&cand, "skillFirstFire", 200331),
            "a random-region gold's would-fire tick equals its owned first fire");
        for id in &owned {
            assert_eq!(tick_of(&g, "skillFirstFire", *id), tick_of(&cand, "skillFirstFire", *id));
        }
        // The ghost changes nothing a normal request produces.
        if let Value::Object(map) = &mut g {
            for key in ["ghostTickVersion", "ghostTicks", "skillFirstFire"] { map.remove(key); }
        }
        assert_eq!(json::to_string(&g), json::to_string(&inc), "a ghost must change no reply field");
        assert!(inc.get("ghostTicks").is_none(), "no ghost key, no tick fields");
        assert!(inc.get("skillFirstFire").is_none(), "no ghost key, no tick fields");
    }

    #[test]
    fn ghost_request_needs_paired_streams_and_owned_are_refused() {
        let unpaired = json::to_string(&request(&[100011], Some(&[200331]), false));
        let error = PreparedRace::new(&unpaired).err().expect("unpaired ghosts refuse");
        assert!(error.contains("ghostSkills requires pairedRandomStreams"), "{error}");
        let dup = json::to_string(&request(&[100011], Some(&[100011]), true));
        let error = PreparedRace::new(&dup).err().expect("owned ghosts refuse");
        assert!(error.contains("already owned"), "{error}");
    }
}

#[cfg(test)]
mod fork_tests {
    use super::*;

    /// The example race with the retail runtime and the player's skill list.
    fn request(skills: &[i64], ghosts: &[i64]) -> Value {
        let line = include_str!("../examples/race.jsonl").trim();
        let mut base = json::parse(line).expect("example request parses");
        if let Value::Object(map) = &mut base {
            map.insert("experimentalRetailRuntime".into(), Value::Bool(true));
            map.insert("experimentalRetailInitialization".into(), Value::Bool(true));
            map.insert("experimentalRetailSections".into(), Value::Bool(true));
            map.insert("pairedRandomStreams".into(), Value::Bool(true));
            map.insert("retainAllFrames".into(), Value::Bool(true));
            let pi = map.get("playerHorseIndex").and_then(Value::as_f64).unwrap_or(0.) as usize;
            if let Some(Value::Array(horses)) = map.get_mut("horses") {
                if let Some(Value::Object(horse)) = horses.get_mut(pi) {
                    horse.insert("skills".into(), json::arr(skills.iter().map(|&id| json::obj(vec![
                        ("skillId", json::num(id as f64)), ("level", json::num(1.))])).collect()));
                }
            }
            if !ghosts.is_empty() {
                map.insert("ghostSkills".into(), json::arr(ghosts.iter().map(|&id| json::obj(vec![
                    ("skillId", json::num(id as f64)), ("level", json::num(1.))])).collect()));
            }
        }
        base
    }

    /// The example race with one player stat overridden.
    fn with_power(mut base: Value, power: f64) -> Value {
        if let Value::Object(map) = &mut base {
            let pi = map.get("playerHorseIndex").and_then(Value::as_f64).unwrap_or(0.) as usize;
            if let Some(Value::Array(horses)) = map.get_mut("horses") {
                if let Some(Value::Object(horse)) = horses.get_mut(pi) {
                    horse.insert("power".into(), json::num(power));
                }
            }
        }
        base
    }

    fn fork_reply(race: &mut PreparedRace, seed: i64) -> (String, Vec<u8>) {
        let mut meta = String::new();
        let mut packet = Vec::new();
        race.run(seed).expect("run").into_binary(&mut meta, &mut packet);
        (meta, packet)
    }

    fn variants_json(entries: &[(String, Vec<i64>)]) -> String {
        json::to_string(&json::arr(entries.iter().map(|(id, skills)| json::obj(vec![
            ("id", Value::String(id.clone())),
            ("skills", json::arr(skills.iter().map(|&sid| json::obj(vec![
                ("skillId", json::num(sid as f64)), ("level", json::num(1.))])).collect())),
        ])).collect()))
    }

    /// Every forked reply is byte-identical to a plain run of its own skill
    /// set, including a copy (no changed skill fires) and a fallback (a
    /// constructor-tick change).
    #[test]
    fn forked_replies_match_full_runs() {
        let owned = [100011i64, 200011];
        let ghosts = [203281i64, 200331];
        let base = request(&owned, &ghosts);
        let mut fork = PreparedRace::new(&json::to_string(&base)).expect("fork prepare");
        let plans: Vec<(String, Vec<i64>)> = vec![
            ("add-random".into(), owned.iter().copied().chain([200331]).collect()),
            ("add-static".into(), owned.iter().copied().chain([203281]).collect()),
            ("drop-first".into(), owned[1..].to_vec()),
            ("multi".into(), owned[1..].iter().copied().chain([200331]).collect()),
            ("unchanged".into(), owned.to_vec()),
        ];
        let payload = variants_json(&plans);
        for seed in [20261115i64, 20261123, 1] {
            let replies = fork.run_fork(seed, &payload, true, false).expect("fork run");
            assert!(replies.fallback.is_none(), "seed {seed} fell back: {:?}", replies.fallback);
            for (variant, (_, skills)) in replies.variants.iter().zip(&plans) {
                let mut plain = PreparedRace::new(&json::to_string(&request(skills, &[])))
                    .expect("plain prepare");
                let (expected_meta, expected_packet) = fork_reply(&mut plain, seed);
                let actual = variant.reply.as_ref().expect("variant reply");
                assert_eq!(actual.meta, expected_meta, "seed {seed} variant {} metadata", variant.id);
                assert_eq!(actual.packet, expected_packet, "seed {seed} variant {} frames", variant.id);
                if variant.copied { assert_eq!(variant.fork_tick, -1); }
            }
        }
    }

    /// The incumbent reply is exactly what the same prepared request answers
    /// on the ordinary entry.
    #[test]
    fn fork_incumbent_matches_a_plain_run() {
        let owned = [100011i64, 200011, 200331];
        let base = request(&owned, &[203281]);
        let mut fork = PreparedRace::new(&json::to_string(&base)).expect("fork prepare");
        let mut plain = PreparedRace::new(&json::to_string(&base)).expect("plain prepare");
        let payload = variants_json(&[("v".into(), owned.iter().copied().chain([203281]).collect())]);
        for seed in [20261115i64, 1] {
            let replies = fork.run_fork(seed, &payload, true, false).expect("fork run");
            let actual = replies.incumbent.as_ref().expect("incumbent");
            let (expected_meta, expected_packet) = fork_reply(&mut plain, seed);
            assert_eq!(actual.meta, expected_meta, "seed {seed} incumbent metadata");
            assert_eq!(actual.packet, expected_packet, "seed {seed} incumbent frames");
        }
    }


    fn gate_order(count: usize, gate: usize) -> Vec<usize> {
        (0..count).map(|k| if k < gate { k + 1 } else if k == gate { 0 } else { k }).collect()
    }

    fn gate_request(base: &Value, gate: usize) -> String {
        let horses = base.get_array("horses").expect("example horses").to_vec();
        let order = gate_order(horses.len(), gate);
        let mut reordered = Vec::with_capacity(horses.len());
        for (position, &source) in order.iter().enumerate() {
            let mut horse = horses[source].clone();
            if let Value::Object(map) = &mut horse {
                map.insert("gateIndex".into(), json::num(position as f64));
            }
            reordered.push(horse);
        }
        let mut value = base.clone();
        if let Value::Object(map) = &mut value {
            map.insert("horses".into(), Value::Array(reordered));
            map.insert("playerHorseIndex".into(), json::num(gate as f64));
        }
        json::to_string(&value)
    }

    /// A gated fork keeps the gate order, exactly like `run_gated`. Only a
    /// request reordered at preparation time is restored.
    #[test]
    fn gated_fork_replies_match_gate_prepared_runs() {
        let owned = [100011i64, 200011, 100031];
        let ghost = 200331i64;
        let base = request(&owned, &[ghost]);
        let seed = 20261115i64;
        let gate = 3usize;
        let mut fork = PreparedRace::new(&json::to_string(&base)).expect("fork prepare");
        let payload = variants_json(&[("add".into(), owned.iter().copied().chain([ghost]).collect())]);
        let replies = fork.run_fork_gated(seed, gate as i32, &payload, true, false).expect("gated fork");
        let incumbent = replies.incumbent.as_ref().expect("incumbent");
        let mut plain = PreparedRace::new(&gate_request(&base, gate)).expect("plain incumbent");
        let (expected_meta, expected_packet) = fork_reply(&mut plain, seed);
        assert_eq!(incumbent.meta, expected_meta, "gated incumbent metadata");
        assert_eq!(incumbent.packet, expected_packet, "gated incumbent frames");
        let variant_skills: Vec<i64> = owned.iter().copied().chain([ghost]).collect();
        let plain_variant = gate_request(&request(&variant_skills, &[]), gate);
        let mut plain = PreparedRace::new(&plain_variant).expect("plain variant");
        let (expected_meta, expected_packet) = fork_reply(&mut plain, seed);
        let variant = &replies.variants[0];
        assert!(!variant.copied && variant.fallback.is_none(), "the added skill forks");
        let actual = variant.reply.as_ref().expect("variant reply");
        assert_eq!(actual.meta, expected_meta, "gated variant metadata");
        assert_eq!(actual.packet, expected_packet, "gated variant frames");
    }

    #[test]
    fn fork_refuses_variants_with_unlisted_adds() {
        let owned = [100011i64, 200011];
        let base = request(&owned, &[203281]);
        let mut fork = PreparedRace::new(&json::to_string(&base)).expect("fork prepare");
        let payload = variants_json(&[("v".into(), owned.iter().copied().chain([200331]).collect())]);
        let error = fork.run_fork(20261115, &payload, true, true).err().expect("unlisted add refused");
        assert!(error.contains("ghostSkills does not list"), "{error}");
    }

    /// A conserve-power release ("asitame") is a pseudo record that exists for
    /// every horse. A variant that drops a wire skill must keep it, else the
    /// last spurt loses its release and the record diverges.
    #[test]
    fn forked_reply_keeps_the_conserve_power_record() {
        let owned = [100011i64, 200011, 200331];
        let mut base = with_power(request(&owned, &[]), 1600.);
        if let Value::Object(map) = &mut base {
            map.insert("ghostSkills".into(), Value::Array(Vec::new()));
        }
        let mut fork = PreparedRace::new(&json::to_string(&base)).expect("fork prepare");
        let skills = owned[..2].to_vec();
        let payload = variants_json(&[("drop-last".into(), skills.clone())]);
        let replies = fork.run_fork(1, &payload, true, false).expect("fork run");
        let variant = &replies.variants[0];
        let actual = variant.reply.as_ref().expect("variant reply");
        assert!(!variant.copied && variant.fallback.is_none(), "the drop forks (tick {}, copied {}, fallback {:?})", variant.fork_tick, variant.copied, variant.fallback);
        assert!(actual.meta.contains("\"conservePowerEvents\":[{"), "the incumbent releases conserve power");
        let mut plain = PreparedRace::new(&json::to_string(&with_power(request(&skills, &[]), 1600.))).expect("plain prepare");
        let (expected_meta, expected_packet) = fork_reply(&mut plain, 1);
        assert_eq!(actual.meta, expected_meta, "conserve-power metadata");
        assert_eq!(actual.packet, expected_packet, "conserve-power frames");
    }
}

#[cfg(test)]
mod gated_run_tests {
    use super::*;

    /// The app's field shape: request position k rides gate k. A gate-g field
    /// puts the gate-0 player at position g and moves each mob one gate down.
    fn gate_order(count: usize, gate: usize) -> Vec<usize> {
        (0..count).map(|k| if k < gate { k + 1 } else if k == gate { 0 } else { k }).collect()
    }

    /// A request for one gate, rebuilt the way the app's field builder does it:
    /// the same runners, the gate reassigned to each runner's new position.
    fn gate_request(base: &Value, gate: usize) -> String {
        let horses = base.get_array("horses").expect("example horses").to_vec();
        let order = gate_order(horses.len(), gate);
        let mut reordered = Vec::with_capacity(horses.len());
        for (position, &source) in order.iter().enumerate() {
            let mut horse = horses[source].clone();
            if let Value::Object(map) = &mut horse {
                map.insert("gateIndex".into(), json::num(position as f64));
            }
            reordered.push(horse);
        }
        let mut value = base.clone();
        if let Value::Object(map) = &mut value {
            map.insert("horses".into(), Value::Array(reordered));
            map.insert("playerHorseIndex".into(), json::num(gate as f64));
        }
        json::to_string(&value)
    }

    /// A base request where the runners differ, so a wrong field order shows up
    /// in the initialization draws.
    fn distinct_field() -> Value {
        let line = include_str!("../examples/race.jsonl").trim();
        let mut base = json::parse(line).expect("example request parses");
        let styles = ["Nige", "Senkou", "Sasi", "Oikomi", "Senkou"];
        let skills = ["100011", "200011", "100031"];
        let mut horses = base.get_array("horses").expect("example horses").to_vec();
        for (index, horse) in horses.iter_mut().enumerate() {
            if let Value::Object(map) = horse {
                map.insert("speed".into(), json::num(900.0 + index as f64));
                map.insert("strategy".into(), Value::String(styles[index % styles.len()].into()));
                let entries: Vec<Value> = skills.iter().map(|id| json::obj(vec![
                    ("skillId", json::num(id.parse::<f64>().unwrap_or(0.))),
                    ("level", json::num(1.0)),
                ])).collect();
                map.insert("skills".into(), Value::Array(entries));
            }
        }
        if let Value::Object(map) = &mut base {
            map.insert("horses".into(), Value::Array(horses));
            map.insert("playerHorseIndex".into(), json::num(0.0));
            map.insert("experimentalRetailInitialization".into(), Value::Bool(true));
        }
        base
    }

    fn reply(race: &mut PreparedRace, seed: i64) -> String {
        let mut out = String::new();
        race.run(seed).expect("run").write_json(&mut out);
        out
    }

    #[test]
    fn gated_run_matches_a_request_prepared_for_that_gate() {
        let base = distinct_field();
        let count = base.get_array("horses").expect("example horses").len();
        let mut gated = PreparedRace::new(&json::to_string(&base)).expect("gate-0 prepare");
        for gate in 0..count {
            let mut specific = PreparedRace::new(&gate_request(&base, gate)).expect("gate prepare");
            for seed in [1i64, 20261115, 20261123] {
                let expected = reply(&mut specific, seed);
                let mut actual = String::new();
                gated.run_gated(seed, gate as i32).expect("gated run").write_json(&mut actual);
                if actual != expected {
                    let at = actual.as_bytes().iter().zip(expected.as_bytes()).position(|(a, b)| a != b)
                        .unwrap_or(actual.len().min(expected.len()));
                    let from = at.saturating_sub(120);
                    panic!("gate {gate} seed {seed} differs at {at} of {}/{}\nactual: {}\nexpected: {}",
                        actual.len(), expected.len(),
                        &actual[from..(at + 160).min(actual.len())], &expected[from..(at + 160).min(expected.len())]);
                }
            }
        }
    }

    #[test]
    fn gated_run_restores_the_gate_zero_field() {
        let base = distinct_field();
        let count = base.get_array("horses").expect("example horses").len();
        let mut gated = PreparedRace::new(&json::to_string(&base)).expect("gate-0 prepare");
        let mut reference = PreparedRace::new(&json::to_string(&base)).expect("second gate-0 prepare");
        let mut actual = String::new();
        gated.run_gated(20261115, (count - 1) as i32).expect("gated run").write_json(&mut actual);
        let mut expected = String::new();
        gated.run(20261115).expect("plain run").write_json(&mut expected);
        let mut direct = String::new();
        reference.run(20261115).expect("reference run").write_json(&mut direct);
        assert_eq!(expected, direct, "a gated run leaves the gate-0 field in place");
    }
}

#[cfg(test)]
mod session_table_tests {
    use super::*;

    fn reply(race: &mut PreparedRace, seed: i64) -> (String, Vec<u8>) {
        let mut meta = String::new();
        let mut packet = Vec::new();
        race.run(seed).expect("run").into_binary(&mut meta, &mut packet);
        (meta, packet)
    }

    #[test]
    fn session_skill_table_answers_sparse_requests_identically() {
        let line = include_str!("../examples/race.jsonl").trim();
        let sparse = json::parse(line).expect("example request parses");
        // The example omits skillData, so it answers from the bundled table: make
        // that table the session's and compare the two prep paths on it.
        let table = bundled_skills().expect("bundled table").clone();
        register_skill_table(&json::to_string(&table)).expect("table registers");
        let mut full = sparse.clone();
        if let Value::Object(map) = &mut full {
            map.insert("skillData".into(), table);
        }
        let mut direct = PreparedRace::new(&json::to_string(&full)).expect("direct prepare");
        let mut session = PreparedRace::new(&json::to_string(&sparse)).expect("session prepare");
        for seed in [1i64, 20261115] {
            assert_eq!(reply(&mut direct, seed), reply(&mut session, seed), "seed {seed} differs");
        }
        clear_skill_table();
    }
}




