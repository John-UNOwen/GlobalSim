//! Single-thread sampling profiler for the app-like prepared workload.
//!
//! A sampler thread suspends the workload thread, reads its RIP/RSP from
//! GetThreadContext, and walks the stack with dbghelp StackWalk64. Samples land
//! in a preallocated buffer through an atomic index, so the sampler never
//! allocates or takes a lock while the workload thread is stopped. After the
//! run, every address is resolved with SymFromAddr and the tool prints self and
//! inclusive percentages as JSON.
//!
//! This exists because the sampling tools that need ETW (samply, wpr) require
//! administrator rights on Windows, and this session has none.
//!
//! Usage: profile_native --request <file> --mode compact|reduced_binary|run_json
//!        [--table <file>] [--geometry-dir <dir>] [--seconds 20] [--rate 500]
//!        [--seeds <file>]

use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    GetThreadContext, ReadProcessMemory, StackWalk64, SymFromAddr, SymFunctionTableAccess64,
    SymGetLineFromAddr64, SymGetModuleBase64, SymGetModuleInfo64, SymInitialize, SymSetOptions,
    CONTEXT, CONTEXT_ALL_AMD64, IMAGEHLP_LINE64, IMAGEHLP_MODULE64, SYMBOL_INFO,
    SYMBOL_INFO_PACKAGE, SYMOPT_DEFERRED_LOADS, SYMOPT_DISABLE_SYMSRV_AUTODETECT,
    SYMOPT_LOAD_LINES, SYMOPT_NO_PROMPTS, SYMOPT_UNDNAME,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread,
    THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

const MAX_SAMPLES: usize = 120_000;
const MAX_DEPTH: usize = 40;
const STRIDE: usize = MAX_DEPTH + 1;

static mut SAMPLES: *mut u64 = std::ptr::null_mut();
static SAMPLE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn usage() -> ! {
    eprintln!("usage: profile_native --request <file> --mode compact|reduced_binary|run_json [--table <file>] [--geometry-dir <dir>] [--seeds <file>] [--seconds 20] [--rate 500]");
    std::process::exit(64);
}

struct Args {
    request: String,
    mode: String,
    table: Option<String>,
    geometry_dir: Option<String>,
    seeds: Option<String>,
    seconds: f64,
    rate: f64,
    track: String,
    second: i32,
    distance: f64,
}

fn parse_args() -> Args {
    let mut args = std::env::args().skip(1);
    let mut request = None;
    let mut mode = None;
    let mut table = None;
    let mut geometry_dir = None;
    let mut seeds = None;
    let mut seconds = 20.0;
    let mut rate = 500.0;
    let mut track = String::new();
    let mut second = -1i32;
    let mut distance = 0f64;
    while let Some(flag) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match flag.as_str() {
            "--request" => request = Some(value()),
            "--mode" => mode = Some(value()),
            "--table" => table = Some(value()),
            "--geometry-dir" => geometry_dir = Some(value()),
            "--seeds" => seeds = Some(value()),
            "--seconds" => seconds = value().parse().unwrap_or_else(|_| usage()),
            "--rate" => rate = value().parse().unwrap_or_else(|_| usage()),
            "--track" => track = value(),
            "--second" => second = value().parse().unwrap_or_else(|_| usage()),
            "--distance" => distance = value().parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
    }
    Args {
        request: request.unwrap_or_else(|| usage()),
        mode: mode.unwrap_or_else(|| usage()),
        table,
        geometry_dir,
        seeds,
        seconds,
        rate,
        track,
        second,
        distance,
    }
}

unsafe extern "system" fn read_memory(
    process: HANDLE,
    base: u64,
    buffer: *mut core::ffi::c_void,
    size: u32,
    read: *mut u32,
) -> i32 {
    let mut copied = 0usize;
    let ok = ReadProcessMemory(process, base as *const core::ffi::c_void, buffer, size as usize, &mut copied);
    *read = copied as u32;
    ok
}

struct SendHandle(HANDLE);
unsafe impl Send for SendHandle {}

struct Walk {
    thread: HANDLE,
    process: HANDLE,
}

unsafe fn record(context: &mut CONTEXT, thread: HANDLE) -> usize {
    if unsafe { SAMPLES.is_null() } {
        return 0;
    }
    let slot = SAMPLE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if slot >= MAX_SAMPLES {
        return 0;
    }
    let walk = Walk { thread, process: GetCurrentProcess() };
    let mut frame: windows_sys::Win32::System::Diagnostics::Debug::STACKFRAME64 = std::mem::zeroed();
    frame.AddrPC.Offset = context.Rip;
    frame.AddrPC.Mode = 3;
    frame.AddrStack.Offset = context.Rsp;
    frame.AddrStack.Mode = 3;
    frame.AddrFrame.Offset = context.Rbp;
    frame.AddrFrame.Mode = 3;
    let mut depth = 0usize;
    let base = unsafe { SAMPLES.add(slot * STRIDE) };
    unsafe { *base = 0 };
    while depth < MAX_DEPTH {
        let ok = StackWalk64(
            0x8664,
            walk.process,
            walk.thread,
            &mut frame,
            context as *mut CONTEXT as *mut core::ffi::c_void,
            Some(read_memory),
            Some(SymFunctionTableAccess64),
            Some(SymGetModuleBase64),
            None,
        );
        if ok == 0 || frame.AddrPC.Offset == 0 {
            break;
        }
        depth += 1;
        unsafe { *base.add(depth) = frame.AddrPC.Offset };
    }
    unsafe { *base = depth as u64 };
    depth
}

fn sampler(thread: HANDLE, interval: Duration) {
    let mut context: CONTEXT = unsafe { std::mem::zeroed() };
    context.ContextFlags = CONTEXT_ALL_AMD64;
    while !STOP.load(std::sync::atomic::Ordering::Relaxed) {
        unsafe {
            if SuspendThread(thread) != u32::MAX {
                if GetThreadContext(thread, &mut context) != 0 {
                    record(&mut context, thread);
                }
                ResumeThread(thread);
            }
        }
        std::thread::sleep(interval);
    }
}

struct Symbolizer {
    process: HANDLE,
    cache: std::collections::HashMap<u64, (String, String)>,
    lines: std::collections::HashMap<u64, Option<(String, u32)>>,
}

impl Symbolizer {
    fn new() -> Self {
        let process = unsafe { GetCurrentProcess() };
        let exe = std::env::current_exe().expect("current exe");
        let directory = exe.parent().map(|path| path.to_path_buf()).unwrap_or_default();
        let directory_c = std::ffi::CString::new(directory.to_string_lossy().as_bytes()).unwrap();
        let exe_c = std::ffi::CString::new(exe.to_string_lossy().as_bytes()).unwrap();
        unsafe {
            SymSetOptions(
                SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES | SYMOPT_NO_PROMPTS
                    | SYMOPT_DISABLE_SYMSRV_AUTODETECT,
            );
            if SymInitialize(process, directory_c.as_ptr() as *const u8, 1) == 0 {
                eprintln!("warning: SymInitialize failed");
            }
            // fInvadeProcess enumerates modules, but the main module's PDB is
            // only found reliably when the image is loaded explicitly.
            let _loaded = windows_sys::Win32::System::Diagnostics::Debug::SymLoadModuleEx(
                process,
                std::ptr::null_mut(),
                exe_c.as_ptr() as *const u8,
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
                0,
            );

        }
        Self { process, cache: std::collections::HashMap::new(), lines: std::collections::HashMap::new() }
    }

    /// Source location of an address, as `src/<file>:<line>`. Kept apart from
    /// `resolve` because only leaf frames are attributed to lines.
    fn line(&mut self, address: u64) -> Option<(String, u32)> {
        if let Some(hit) = self.lines.get(&address) {
            return hit.clone();
        }
        let mut info: IMAGEHLP_LINE64 = unsafe { std::mem::zeroed() };
        info.SizeOfStruct = std::mem::size_of::<IMAGEHLP_LINE64>() as u32;
        let mut displacement = 0u32;
        let found = unsafe { SymGetLineFromAddr64(self.process, address, &mut displacement, &mut info) } != 0;
        let value = if found {
            let raw = unsafe { std::ffi::CStr::from_ptr(info.FileName as *const i8) }
                .to_string_lossy();
            // PDB paths are absolute and carry the build machine's layout, so
            // keep only the crate-relative tail.
            let text = raw.replace('\\', "/");
            let short = match text.rfind("/src/") {
                Some(at) => text[at + 1..].to_string(),
                None => text.rsplit('/').next().unwrap_or(&text).to_string(),
            };
            Some((short, info.LineNumber))
        } else {
            None
        };
        self.lines.insert(address, value.clone());
        value
    }

    fn resolve(&mut self, address: u64) -> (String, String) {
        if let Some(hit) = self.cache.get(&address) {
            return hit.clone();
        }
        let mut buffer = vec![0u8; std::mem::size_of::<SYMBOL_INFO>() + 2048];
        let symbol = buffer.as_mut_ptr() as *mut SYMBOL_INFO;
        let mut displacement = 0u64;
        let name = unsafe {
            (*symbol).SizeOfStruct = std::mem::size_of::<SYMBOL_INFO>() as u32;
            (*symbol).MaxNameLen = 2000;
            if SymFromAddr(self.process, address, &mut displacement, symbol) != 0 {
                let length = (*symbol).NameLen as usize;
                // The name sits at the offset of SYMBOL_INFO::Name, which the
                // struct pads past its declared one-byte array.
                let start = std::mem::offset_of!(SYMBOL_INFO, Name);
                String::from_utf8_lossy(&buffer[start..start + length.min(2048)]).into_owned()
            } else {
                String::from("<unknown>")
            }
        };
        let mut module_info: IMAGEHLP_MODULE64 = unsafe { std::mem::zeroed() };
        module_info.SizeOfStruct = std::mem::size_of::<IMAGEHLP_MODULE64>() as u32;
        let module = unsafe {
            if SymGetModuleInfo64(self.process, address, &mut module_info) != 0 {
                std::ffi::CStr::from_ptr(module_info.ModuleName.as_ptr() as *const i8)
                    .to_string_lossy()
                    .into_owned()
            } else {
                String::from("<module>")
            }
        };
        let name = if name == "<unknown>" { format!("<unknown@{module}>") } else { name };
        let value = (name, module);
        self.cache.insert(address, value.clone());
        value
    }
}

fn main() {
    let a = parse_args();
    unsafe {
        let buffer = vec![0u64; MAX_SAMPLES * STRIDE];
        let leaked: &'static mut Vec<u64> = Box::leak(Box::new(buffer));
        SAMPLES = leaked.as_mut_ptr();
    }
    let text = std::fs::read_to_string(&a.request).expect("request file");
    let course_id = {
        let value: serde_json::Value = serde_json::from_str(&text).expect("request json");
        value.get("courseId").and_then(|v| v.as_i64()).expect("courseId") as i32
    };
    if let Some(dir) = &a.geometry_dir {
        let path = std::path::Path::new(dir).join(format!("{course_id}.json"));
        globalsim::register_course_geometry(course_id, std::fs::read_to_string(&path).expect("geometry"));
    }
    if let Some(table) = &a.table {
        globalsim::register_skill_table(&std::fs::read_to_string(table).expect("table")).expect("table");
    }
    let seeds: Vec<i64> = match &a.seeds {
        Some(path) => std::fs::read_to_string(path)
            .expect("seeds")
            .lines()
            .map(|line| line.trim().parse().expect("seed"))
            .collect(),
        None => (0..2000).map(|index| 1_000_003 + index * 7919).collect(),
    };
    let mut race = globalsim::PreparedRace::new(&text).expect("prepare");
    let mut meta = String::new();
    let mut packet: Vec<u8> = Vec::new();
    let mut reply = String::new();

    let mut symbolizer = Symbolizer::new();

    let thread_id = unsafe { GetCurrentThreadId() };
    let thread = unsafe {
        OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, thread_id)
    };
    if thread.is_null() {
        eprintln!("OpenThread failed");
        std::process::exit(1);
    }
    let interval = Duration::from_secs_f64(1.0 / a.rate);
    let sendable = SendHandle(thread);
    let handle = std::thread::spawn(move || {
        let owned = sendable;
        sampler(owned.0, interval)
    });

    let started = Instant::now();
    let mut index = 0usize;
    while started.elapsed().as_secs_f64() < a.seconds {
        let seed = seeds[index % seeds.len()];
        index += 1;
        match a.mode.as_str() {
            "compact" => {
                meta.clear();
                packet.clear();
                race.run_reduced(seed).expect("run").into_binary(&mut meta, &mut packet);
                let built = compact_record(&meta, &packet, seed as f64, &a.track, a.second, a.distance)
                    .unwrap_or_default();
                std::hint::black_box(built.len());
            }
            "reduced_binary" => {
                meta.clear();
                packet.clear();
                race.run_reduced(seed).expect("run").into_binary(&mut meta, &mut packet);
                std::hint::black_box(packet.len());
            }
            "run_json" => {
                reply.clear();
                race.run(seed).expect("run").write_json(&mut reply);
                std::hint::black_box(reply.len());
            }
            _ => usage(),
        }
    }
    STOP.store(true, std::sync::atomic::Ordering::Relaxed);
    handle.join().unwrap();

    let written = SAMPLE_COUNT.load(std::sync::atomic::Ordering::Relaxed).min(MAX_SAMPLES);
    let mut self_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut inclusive: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut line_counts: std::collections::HashMap<(String, String, u32), usize> =
        std::collections::HashMap::new();
    let mut caller_counts: std::collections::HashMap<(String, String), usize> =
        std::collections::HashMap::new();
    let samples = unsafe { std::slice::from_raw_parts(SAMPLES, written * STRIDE) };
    for slot in 0..written {
        let depth = samples[slot * STRIDE] as usize;
        if depth == 0 {
            continue;
        }
        let leaf = samples[slot * STRIDE + 1];
        let leaf_name = symbolizer.resolve(leaf);
        *self_counts.entry(leaf_name.0.clone()).or_insert(0) += 1;
        if let Some((file, line)) = symbolizer.line(leaf) {
            *line_counts.entry((leaf_name.0.clone(), file, line)).or_insert(0) += 1;
        }
        if depth >= 2 {
            let caller = symbolizer.resolve(samples[slot * STRIDE + 2]).0;
            if caller != leaf_name.0 {
                *caller_counts.entry((leaf_name.0.clone(), caller)).or_insert(0) += 1;
            }
        }
        let mut seen = std::collections::HashSet::new();
        for frame in 1..=depth {
            let address = samples[slot * STRIDE + frame];
            let (name, _module) = symbolizer.resolve(address);
            if seen.insert(name.clone()) {
                *inclusive.entry(name).or_insert(0) += 1;
            }
        }
    }
    let total = written.max(1) as f64;
    let mut self_rows: Vec<(String, f64)> =
        self_counts.into_iter().map(|(name, count)| (name, 100.0 * count as f64 / total)).collect();
    self_rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut inclusive_rows: Vec<(String, f64)> =
        inclusive.into_iter().map(|(name, count)| (name, 100.0 * count as f64 / total)).collect();
    inclusive_rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    // Line and caller detail: self time alone cannot say which statement of a
    // 4000-line function is hot, or who calls an allocator or memchr leaf.
    let mut line_rows: Vec<((String, String, u32), usize)> = line_counts.into_iter().collect();
    line_rows.sort_by(|a, b| b.1.cmp(&a.1));
    let mut lines_json = String::from("[");
    for (position, ((name, file, line), count)) in line_rows.iter().take(160).enumerate() {
        if position > 0 { lines_json.push(','); }
        lines_json.push_str(&format!(
            "{{\"name\":{},\"file\":{},\"line\":{},\"pct\":{:.2}}}",
            serde_json::to_string(name).unwrap(), serde_json::to_string(file).unwrap(), line,
            100.0 * *count as f64 / total));
    }
    lines_json.push(']');
    let mut caller_rows: Vec<((String, String), usize)> = caller_counts.into_iter().collect();
    caller_rows.sort_by(|a, b| b.1.cmp(&a.1));
    let mut callers_json = String::from("[");
    for (position, ((callee, caller), count)) in caller_rows.iter().take(160).enumerate() {
        if position > 0 { callers_json.push(','); }
        callers_json.push_str(&format!(
            "{{\"callee\":{},\"caller\":{},\"pct\":{:.2}}}",
            serde_json::to_string(callee).unwrap(), serde_json::to_string(caller).unwrap(),
            100.0 * *count as f64 / total));
    }
    callers_json.push(']');

    // Stack signatures let the analyser attribute every sample to exactly one
    // phase (deepest known frame), which aggregated counts cannot do.
    const SIGNATURE_DEPTH: usize = 6;
    let mut signatures: std::collections::HashMap<Vec<u64>, usize> = std::collections::HashMap::new();
    for slot in 0..written {
        let depth = samples[slot * STRIDE] as usize;
        let take = depth.min(SIGNATURE_DEPTH);
        let key: Vec<u64> = (1..=take).map(|frame| samples[slot * STRIDE + frame]).collect();
        *signatures.entry(key).or_insert(0) += 1;
    }
    let mut signature_rows: Vec<(Vec<u64>, usize)> = signatures.into_iter().collect();
    signature_rows.sort_by(|a, b| b.1.cmp(&a.1));
    let mut stack_json = String::from("[\n");
    for (position, (key, count)) in signature_rows.iter().take(20000).enumerate() {
        if position > 0 { stack_json.push(','); }
        let names: Vec<String> = key
            .iter()
            .map(|&address| {
                let (name, _module) = symbolizer.resolve(address);
                serde_json::to_string(&name).unwrap()
            })
            .collect();
        stack_json.push_str(&format!("{{\"frames\":[{}],\"count\":{}}}", names.join(","), count));
    }
    stack_json.push(']');

    let mut out = String::from("{\n");
    out.push_str(&format!("\"mode\":\"{}\",\"samples\":{},\"seconds\":{:.2},\"races\":{},\n", a.mode, written, started.elapsed().as_secs_f64(), index));
    out.push_str("\"self\":[");
    for (position, (name, pct)) in self_rows.iter().take(60).enumerate() {
        if position > 0 { out.push(','); }
        out.push_str(&format!("{{\"name\":{},\"pct\":{:.2}}}", serde_json::to_string(name).unwrap(), pct));
    }
    out.push_str("],\n\"inclusive\":[");
    for (position, (name, pct)) in inclusive_rows.iter().take(120).enumerate() {
        if position > 0 { out.push(','); }
        out.push_str(&format!("{{\"name\":{},\"pct\":{:.2}}}", serde_json::to_string(name).unwrap(), pct));
    }
    out.push_str("],\n\"lines\":");
    out.push_str(&lines_json);
    out.push_str(",\n\"callers\":");
    out.push_str(&callers_json);
    out.push_str(",\n\"signatures\":");
    out.push_str(&stack_json);
    out.push_str("\n}\n");
    print!("{out}");
    unsafe { CloseHandle(thread) };
}

// The compact builder is the app wrapper's code; this build links the same
// extracted source through GLOBALSIM_WRAPPER_COMPACT.
include!(env!("GLOBALSIM_WRAPPER_COMPACT"));




