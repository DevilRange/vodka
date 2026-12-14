//! The warm manifest: for each title pipeline made in an earlier run of the
//! same build, the name of its blob on disk (`super::blobs::name`), so that a
//! start after the first passes over a pipeline made only for its blob
//! (`super::make`, `Pending::make`) without translating its shaders or
//! describing its host pipeline (`HostPipeline::new`) to learn that name.
//!
//! Ported from LarpCity (`gamingwithhomie69/larpcity` `pipeline/manifest.rs`,
//! GPL-3.0-or-later) and adapted to VODKA's shader-cache identity and runtime
//! switches. Per-identity storage adapted from wh0am-i
//! (skuza-oss/vodka#1314).
//!
//! A blob's name is a hash of the host description, which follows from the
//! title pipeline's key only for one build of everything between them: the
//! executable (translator, root signatures, the host's description of the
//! state), the translation's settings ([`translation_settings`]), the
//! screen effects left out (`crate::shader_cache::postfx_asked`), the
//! shader replacements, the static samplers' places (`super::samplers`), the
//! host's D3D12 runtime and the environment's switches. The file holds a hash
//! of all of them ([`Parts`]); each identity has its own file and its header
//! must still match. A name with this run's own sampler places is never
//! kept ([`note`]). A pipeline passed over by the manifest still has its blob
//! checked on disk (`super::blobs::on_disk`), so a missing or deleted blob is
//! made as before.
//!
//! Each `warm-manifest-v2-<identity>.bin` beside the blobs holds [`MAGIC`], the
//! identity (32 bytes), then records in strictly increasing key order. Each
//! record pairs a 16-byte title pipeline key with a 16-byte blob name. The
//! final 32 bytes are the BLAKE3 digest of the header and all records. A
//! damaged manifest is discarded in full because even an incorrect name can
//! refer to a usable blob for a different pipeline. When entries change,
//! `super::blobs::save_created` publishes the whole file by atomic rename.
//!
//! `LARP_WARM_MANIFEST` (read as `larp_core::switch::word_in` reads a word):
//! unset, empty, `1`, `on`, `true` or `yes` on; `0`, `off`, `false` or `no`
//! off; `verify` makes each pipeline the manifest would pass over anyway and
//! warns of an entry whose name differs. Any other value warns and is on.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, Once, OnceLock};

use larp_shader::emit::Strips;

const FILE_PREFIX: &str = "warm-manifest-v2-";
/// Keep a few configurations across upgrades without accumulating a file per executable forever.
const KEEP_MANIFESTS: usize = 8;
const MAGIC: &[u8; 8] = b"VICMAN02";
/// The first of the identity's parts: a change of the format or of what a
/// name follows from changes it.
const VERSION: &[u8] = b"warm-manifest-v2";
const IDENTITY: usize = 32;
const HEADER: usize = MAGIC.len() + IDENTITY;
const RECORD: usize = 32;

/// Variables of these names change nothing a blob's name follows from:
/// runtime knobs, logging, UI/presentation toggles, stall and crash
/// diagnostics, and this switch itself.
const RUNTIME_ONLY: &[&str] = &[
    // Profile storage is independent of pipeline descriptions. The actual
    // post-processing settings are hashed separately in identity_now.
    "LARP_DATA_DIR",
    "LARP_UPLOAD_ARENA_SHARED",
    "LARP_UPLOAD_ARENA_AHEAD",
    "LARP_HEAP_GROW_ONE",
    "LARP_UPLOAD_HEAP_RETAIN",
    "LARP_HOST_RAM_FLOOR_MB",
    "LARP_ASYNC_RESIDENT",
    "LARP_MIPS_READ_POOL",
    "LARP_ADAPTIVE_MIP_LIMITS",
    "LARP_TEXTURE_ALLOC_INFO_CACHE",
    "LARP_TEXTURE_AT_CACHE",
    "LARP_TEXHEAP_FAST_SEARCH",
    "LARP_CARD_HEAP_MB",
    "LARP_TEX_BLOCK_MB",
    "LARP_RECORD_PRIORITY",
    "LARP_TITLE_PRIORITY_MAX",
    "LARP_AUDIO_LOGICAL_CAP",
    "LARP_AUDIO_TIMING",
    "LARP_MIXER_CADENCE",
    "LARP_THIN_PRIORITY",
    "LARP_THIN_CORES",
    "LARP_THIN_THREADS",
    "LARP_THIN_EARLY_PRIORITY",
    "LARP_THIN_LARGEST_FIRST",
    "LARP_THIN_TRACE_MS",
    "LARP_PSO_BIND_TRACE_US",
    "LARP_PSO_PREBIND",
    "LARP_BG_ECORES",
    "LARP_PIPELINE_BANNER",
    // Scheduling and input switches do not change a PSO (hodenbaer #1201).
    "LARP_PIPELINE_WORKERS",
    "LARP_PIPELINE_RECOVERY",
    "LARP_NV_COMPILER_PRIO",
    "LARP_LAZY_PIPELINES",
    "LARP_LAZY_DRAWN_REPLAY",
    "LARP_CUT_PSO_PRELOAD",
    "LARP_WARM_SIBLINGS",
    "LARP_IN_WORLD_PIPELINE_WORKERS",
    "LARP_HITCH_MS",
    "LARP_RR_PREWARM_SR",
    "LARP_RR_FRESH_FRAMES",
    "LARP_PRELOAD",
    "LARP_KEEP_GRAPHICS_PIPELINES",
    "LARP_DRIVER_CACHE_TRIM", "LARP_KEEP_MIN_FREE_MB",
    "LARP_TILES_AFTER_COPIES", "LARP_COMPILER_GUARD",
    // Resource placement and which thread records the same command lists.
    "LARP_SHADOW_SLABS", "LARP_COPY_SLAB", "LARP_DEFER_LISTS",
    // Whether pooled command allocators are let go, not what is recorded.
    "LARP_ALLOCATOR_RETIRE",
    "LARP_KEEP_DRAWN_PIPELINES",
    "LARP_KEEP_WORLD_LOAD",
    "LARP_KEPT_MIPS_MB",
    "LARP_QUAD_PREWARM",
    "LARP_QUAD_VARIANT_WAIT",
    "LARP_PIPELINE_WAIT_MS",
    "LARP_PIPELINE_HOLD_PRIORITY",
    "LARP_PIPELINE_BLOBS_MEMORY_MB",
    "LARP_WORKER_STACK_MB",
    "LARP_LOG",
    "LARP_LOG_FILE",
    "LARP_CARD_TIMES",
    // Private recording paths, sample position and pacing have no effect
    // on translated title shaders or the pipeline descriptions they use.
    "LARP_CAPTURE",
    "LARP_CAPTURE_FULLRES",
    "LARP_CAPTURE_WORLD",
    "LARP_CAPTURE_WORLD_EVERY",
    "LARP_CAPTURE_FRAMES",
    "LARP_REPLAY_CAPTURE",
    "LARP_REPLAY_AFTER",
    "LARP_REPLAY_LIVE",
    "LARP_REPLAY_UNPACED",
    "LARP_TABLE_REPLAY_CAPTURE",
    "LARP_TABLE_REPLAY_AFTER",
    "LARP_TRACY_FINE",
    "LARP_TRACY_WAIT",
    "LARP_WARM_MANIFEST",
    "LARP_STALL_S",
    "LARP_STACKS",
    "LARP_STACKS_AT_KILL",
    "LARP_TITLE_WATCHDOG",
    "LARP_SUBMIT_AHEAD",
    "LARP_HIDE_PIPELINE_BANNER",
    "LARP_GAME_LANGUAGE",
    "LARP_WEATHER_FIX",
    "LARP_VSYNC",
    "LARP_NO_TEARING",
    "LARP_PERF_OVERLAY",
    "LARP_PANEL_SCALE",
    "LARP_OVERLAY_THEME",
    "LARP_DLSS_PRESET",
    "LARP_XESS_FG",
    // Frame pacing and memory reporting do not change pipeline descriptions.
    "LARP_FRAME_RATE",
    "LARP_MEM_LOG",
    // Input and prompts. Keep these exact so an unrelated new switch
    // still participates in the identity by default.
    "LARP_MOUSE_RAW_THREAD",
    "LARP_INPUT_SCRIPT",
    "LARP_CONTROLS",
    "LARP_PROMPTS",
    "LARP_MNK_BINDINGS",
    "LARP_DS_TRIGGERS",
    "LARP_DS_TRIGGER_STRENGTH",
    "LARP_DS_TRIGGER_RUMBLE",
    "LARP_DS_HAPTICS",
    "LARP_DS_LIGHTBAR",
    "LARP_DS_TOUCHPAD",
    "LARP_DS_SDL",
    // Store entitlements, the DirectStorage cap and queue/thread layout.
    "LARP_OWNED",
    "LARP_DSTORAGE_CACHE_GB",
    "LARP_DSTORAGE_PRIORITY",
    "LARP_INFLATE_CACHE_MB",
    "LARP_INFLATE_STATS",
    "LARP_ARENA_KEEP",
    "LARP_SUBRENDER_WORKERS",
    "LARP_ASYNC_COMPUTE",
    "LARP_HEAP_DIRECT",
    "LARP_OBJECT_DIRECT",
    "LARP_BARRIER_MERGE",
    "LARP_TRANSITION_RUNS",
    "LARP_COALESCE_LIST_BARRIERS",
    "LARP_STRIPED_SWEEP",
    "LARP_UPLOAD_TAILS",
    "LARP_SHED_DXIL",
    "LARP_COMPACT_TEXTURES",
    "LARP_COMPACT_TIMING",
    "LARP_GPU_DETILE",
    "LARP_DLSS_KEEP_SR",
    "LARP_DLSS_BIAS_MASK",
    "LARP_MMCSS_RELAY",
    "LARP_ALIAS_TILED",
    "LARP_ALIAS_SHARE",
    "LARP_ALIAS_OWN",
    "LARP_ALIAS_WHOLE",
    "LARP_ALIAS_SHARE_MIN",
    "LARP_LATEWARP_PATH",
];
/// Nor do those with these prefixes.
const RUNTIME_ONLY_PREFIXES: [&str; 3] = ["LARP_PRELOAD_", "LARP_LOG_", "LARP_FRAME_WARP"];

/// `LARP_WARM_MANIFEST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

/// The words `LARP_WARM_MANIFEST` takes.
const WORDS: [&str; 9] = ["0", "off", "false", "no", "1", "on", "true", "yes", "verify"];

/// `LARP_WARM_MANIFEST`'s mode: on unless an off word or `verify`; a value
/// that is none of [`WORDS`] warns and is on.
fn parse_mode(value: Option<&OsStr>) -> Mode {
    let Some(raw) = value else { return Mode::On };
    let lossy = raw.to_string_lossy();
    let said = lossy.trim();
    if said.is_empty() {
        return Mode::On;
    }
    match WORDS.iter().copied().find(|w| w.eq_ignore_ascii_case(said)) {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("verify") => Mode::Verify,
        Some(_) => Mode::On,
        None => {
            tracing::warn!(
                "LARP_WARM_MANIFEST: {raw:?} is none of {}; ignored",
                WORDS.join(", ")
            );
            Mode::On
        }
    }
}

/// What `Pending::make` does with a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warm {
    /// Describes and makes it as without a manifest (`blobs::unless_on_disk`).
    Normal,
    /// Passes it over: its blob is on disk under the name the manifest has.
    Skip,
    /// Describes it as without a manifest and checks the name against it.
    Verify,
}

/// What `Pending::make` does with a pipeline made only for its blob
/// (`warming`), given whether the manifest has a name for it (`listed`) and
/// whether a blob of that name is on disk.
pub(crate) fn warm_decision(mode: Mode, warming: bool, listed: bool, on_disk: bool) -> Warm {
    if !warming || !listed || !on_disk {
        return Warm::Normal;
    }
    match mode {
        Mode::Off => Warm::Normal,
        Mode::On => Warm::Skip,
        Mode::Verify => Warm::Verify,
    }
}

/// Pipelines passed over by the manifest, and entries `verify` found wrong.
pub(crate) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

type Entries = HashMap<[u8; 16], [u8; 16]>;

struct Loaded {
    mode: Mode,
    path: PathBuf,
    identity: [u8; IDENTITY],
    state: Mutex<State>,
    trimmed: Once,
}

struct State {
    entries: Entries,
    /// Changed since the file was read or written.
    dirty: bool,
}

static MANIFEST: OnceLock<Loaded> = OnceLock::new();
/// One save at a time, in the order their contents were taken.
static FLUSHING: Mutex<()> = Mutex::new(());

fn state(loaded: &Loaded) -> std::sync::MutexGuard<'_, State> {
    loaded.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Reads the manifest of this build, if it is on (`make::listed`, before
/// the listed pipelines are queued; until then every pipeline is made as
/// without one). Hashes the executable, on the calling thread.
pub(crate) fn load() {
    if MANIFEST.get().is_some() {
        return;
    }
    let mode = parse_mode(std::env::var_os("LARP_WARM_MANIFEST").as_deref());
    if mode == Mode::Off {
        tracing::info!("pipeline warm manifest: off (LARP_WARM_MANIFEST)");
        return;
    }
    let Some(dir) = super::blobs::entries_dir() else {
        tracing::debug!("pipeline warm manifest: off, the pipelines' blobs are not kept on disk");
        return;
    };
    let began = std::time::Instant::now();
    let Some(identity) = identity_now(dir) else { return };
    let (loaded, found) = load_from(dir, identity, mode);
    let count = state(&loaded).entries.len();
    if MANIFEST.set(loaded).is_err() {
        return;
    }
    let ms = began.elapsed().as_millis() as u64;
    if count > 0 {
        tracing::info!(
            entries = count,
            file = found,
            ?mode,
            ms,
            "pipeline warm manifest: loaded, pipelines with a blob on disk are passed over undescribed"
        );
    } else {
        tracing::info!(file = found, ?mode, ms, "pipeline warm manifest: no entries");
    }
}

fn manifest_path(dir: &Path, identity: &[u8; IDENTITY]) -> PathBuf {
    let hex = blake3::Hash::from_bytes(*identity).to_hex();
    dir.join(format!("{FILE_PREFIX}{hex}.bin"))
}

/// Rebuild missing or invalid manifests from the usual pipeline descriptions.
/// Leave both forms of unchecked v1 manifest untouched for downgrades.
fn load_from(dir: &Path, identity: [u8; IDENTITY], mode: Mode) -> (Loaded, &'static str) {
    let path = manifest_path(dir, &identity);
    let read = match std::fs::read(&path) {
        Ok(bytes) => decode(&bytes, &identity).ok_or("invalid manifest"),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Err("none"),
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "pipeline warm manifest: not read, written anew");
            Err("unreadable")
        }
    };
    let (entries, found) = match read {
        Ok(entries) => {
            // A fully warm configuration can run for months without a
            // checkpoint. Count a successful load for retention too, once
            // per process. Read-only caches remain usable.
            if path.symlink_metadata().is_ok_and(|m| m.is_file())
                && let Ok(file) = File::options().write(true).open(&path)
            {
                let _ = file.set_modified(std::time::SystemTime::now());
            }
            (entries, "current")
        }
        Err(reason) => (Entries::new(), reason),
    };
    let state = Mutex::new(State { entries, dirty: false });
    (Loaded { mode, path, identity, state, trimmed: Once::new() }, found)
}

/// The mode of a loaded manifest; [`Mode::Off`] without one.
pub(crate) fn mode() -> Mode {
    MANIFEST.get().map_or(Mode::Off, |loaded| loaded.mode)
}

/// The blob's name the manifest has for the title pipeline with `key`.
pub(crate) fn expected(key: &str) -> Option<String> {
    let loaded = MANIFEST.get()?;
    let key = hex16(key)?;
    let name = *state(loaded).entries.get(&key)?;
    Some(to_hex(&name))
}

/// The title pipeline with `key` was made, loaded or passed over under the
/// blob's name `name` (`blobs::take_last_name`). A key or name that is not
/// 32 lower-case hex digits is not kept. A name that holds this run's own
/// static sampler places (`run_own`, `super::samplers::take_run_own`) is not
/// kept either, and drops the key's entry: a later run never reads that blob,
/// and would pass the pipeline over for an older one of another name.
pub(crate) fn note(key: &str, name: Option<String>, run_own: bool) {
    let Some(loaded) = MANIFEST.get() else { return };
    let mut state = state(loaded);
    if described_into(&mut state.entries, key, name.as_deref(), run_own) {
        state.dirty = true;
    }
}

/// [`note`] in `entries`; whether that changed them.
fn described_into(entries: &mut Entries, key: &str, name: Option<&str>, run_own: bool) -> bool {
    if run_own {
        return hex16(key).is_some_and(|key| entries.remove(&key).is_some());
    }
    name.is_some_and(|name| note_into(entries, key, name))
}

/// Puts `key`'s `name` in `entries`; whether that changed them.
fn note_into(entries: &mut Entries, key: &str, name: &str) -> bool {
    let (Some(key), Some(name)) = (hex16(key), hex16(name)) else { return false };
    entries.insert(key, name) != Some(name)
}

/// Drops the entry of the title pipeline with `key`.
pub(crate) fn forget(key: &str) {
    let (Some(loaded), Some(key)) = (MANIFEST.get(), hex16(key)) else { return };
    let mut state = state(loaded);
    if state.entries.remove(&key).is_some() {
        state.dirty = true;
    }
}

/// `verify`: whether the name the pipeline with `key` was described under
/// (`actual`) is the one the manifest has; a mismatch is counted and said.
pub(crate) fn verified(key: &str, expected: &str, actual: Option<&str>) -> bool {
    if actual == Some(expected) {
        return true;
    }
    let n = MISMATCHED.fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        tracing::warn!(
            pipeline = key,
            expected,
            actual = actual.unwrap_or("none"),
            "pipeline warm manifest: an entry names another blob than the pipeline's (LARP_WARM_MANIFEST=verify), it is replaced"
        );
    }
    false
}

/// An executable change can rebuild the manifest entirely from existing
/// blobs. Neither new blob writes nor new title creations are required.
pub(super) fn waiting() -> bool {
    MANIFEST.get().is_some_and(|loaded| state(loaded).dirty)
}

/// Writes the manifest if it changed (`blobs::save_created`): the number of
/// entries written, `None` without a manifest or a change. A failed write
/// is tried again at the next save.
pub(crate) fn flush() -> Option<io::Result<usize>> {
    flush_loaded(MANIFEST.get()?)
}

fn flush_loaded(loaded: &Loaded) -> Option<io::Result<usize>> {
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let entries: Vec<([u8; 16], [u8; 16])> = {
        let mut state = state(loaded);
        if !state.dirty {
            return None;
        }
        state.dirty = false;
        state.entries.iter().map(|(k, v)| (*k, *v)).collect()
    };
    let count = entries.len();
    let bytes = encode(&loaded.identity, entries);
    match write_whole(&loaded.path, &bytes) {
        Ok(()) => {
            loaded.trimmed.call_once(|| trim_manifests(&loaded.path));
            tracing::debug!(
                entries = count,
                skipped = SKIPPED.load(Ordering::Relaxed),
                mismatched = MISMATCHED.load(Ordering::Relaxed),
                "pipeline warm manifest: written"
            );
            Some(Ok(count))
        }
        Err(e) => {
            state(loaded).dirty = true;
            Some(Err(e))
        }
    }
}

/// Retention only needs to recognize our own files. Reuse also requires the digest.
fn matches_header(header: &[u8; HEADER], identity: &[u8; IDENTITY]) -> bool {
    header.starts_with(MAGIC) && header[MAGIC.len()..] == identity[..]
}

/// Verify the entire snapshot before trusting any mapping.
fn decode(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<Entries> {
    let (body, digest) = bytes.split_last_chunk::<{ blake3::OUT_LEN }>()?;
    let (header, payload) = body.split_first_chunk::<HEADER>()?;
    let (records, tail) = payload.as_chunks::<RECORD>();
    if !matches_header(header, identity) || !tail.is_empty() || blake3::hash(body).as_bytes() != digest {
        return None;
    }
    let mut entries = Entries::with_capacity(records.len());
    let mut previous = None;
    for record in records {
        let (key, name) = record.split_first_chunk::<16>()?;
        if previous.is_some_and(|last| last >= key) {
            return None;
        }
        previous = Some(key);
        entries.insert(*key, name.try_into().ok()?);
    }
    Some(entries)
}

/// The file of `entries` (in sorted order, so that one content is one file).
fn encode(identity: &[u8; IDENTITY], mut entries: Vec<([u8; 16], [u8; 16])>) -> Vec<u8> {
    entries.sort_unstable();
    let mut bytes = Vec::with_capacity(HEADER + entries.len() * RECORD + blake3::OUT_LEN);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(identity);
    for (key, name) in entries {
        bytes.extend_from_slice(&key);
        bytes.extend_from_slice(&name);
    }
    let digest = blake3::hash(&bytes);
    bytes.extend_from_slice(digest.as_bytes());
    bytes
}

/// Writes `bytes` to a temporary name beside `path`, renamed over it when
/// whole: the file under `path` is always a whole one.
fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// Best effort after the first successful publication. Keep this file and
/// the most recently used others. Never walk blob buckets or touch the
/// older formats, temporary files, links or a file whose header doesn't match.
fn trim_manifests(current: &Path) {
    let Some(dir) = current.parent() else { return };
    let Ok(files) = std::fs::read_dir(dir) else { return };
    let mut others: Vec<_> = files.flatten().filter_map(|file| {
        let name = file.file_name();
        let hex = name.to_str()?.strip_prefix(FILE_PREFIX)?.strip_suffix(".bin")?;
        let identity = *blake3::Hash::from_hex(hex).ok()?.as_bytes();
        let path = file.path();
        if path == current || path != manifest_path(dir, &identity) || !file.file_type().ok()?.is_file() {
            return None;
        }
        Some((file.metadata().ok()?.modified().ok()?, path, identity))
    }).collect();
    if others.len() < KEEP_MANIFESTS {
        return;
    }
    others.sort_unstable();
    let mut kept = 1;
    for (modified, path, identity) in others.into_iter().rev() {
        let mut header = [0; HEADER];
        if File::open(&path).and_then(|mut f| f.read_exact(&mut header)).is_err()
            || !matches_header(&header, &identity)
        {
            continue;
        }
        if kept < KEEP_MANIFESTS {
            kept += 1;
            continue;
        }
        // Another process may have replaced this manifest during the scan.
        if std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_file() && m.modified().ok() == Some(modified)) {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// 32 lower-case hex digits as 16 bytes; `None` for anything else.
fn hex16(text: &str) -> Option<[u8; 16]> {
    let digits = text.as_bytes();
    if digits.len() != 32 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0u8; 16];
    for (byte, pair) in bytes.iter_mut().zip(digits.chunks_exact(2)) {
        *byte = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

fn to_hex(bytes: &[u8; 16]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(32), |mut text, b| {
        let _ = write!(text, "{b:02x}");
        text
    })
}

/// What a blob's name follows from, beyond the title pipeline's key.
#[derive(Clone)]
struct Parts {
    /// The blobs' folder (adapter, driver and PIX mode, or vkd3d-proton's host).
    dir: Vec<u8>,
    /// The executable's hash: the translator, the host's description of a
    /// pipeline and every other compiled part.
    exe: [u8; 32],
    /// The translation's settings ([`translation_settings`]); its sources
    /// are in [`Parts::exe`].
    translation: [u8; 32],
    /// The screen effects left out (`crate::shader_cache::postfx_asked`):
    /// given by the settings file, not the environment, they change the
    /// translation of the programs they strip and drop their replacements.
    postfx: Strips,
    diagnostics: bool,
    /// The shader replacements (`crate::shader_replace::identity`).
    replacements: [u8; 32],
    /// What the static samplers' places in a name are this run
    /// (`super::samplers::identity`): the list's, none, or this run's own.
    samplers: &'static [u8],
    /// The loaded D3D12 runtime's modules: path and bytes.
    modules: [Vec<u8>; 2],
    /// The `LARP_` and `VKD3D_` variables that may change a description.
    env: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Parts {
    fn identity(&self) -> [u8; IDENTITY] {
        let mut hash = blake3::Hasher::new();
        let mut part = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        part(VERSION);
        part(&self.dir);
        part(&self.exe);
        part(&self.translation);
        let postfx = self.postfx;
        part(&[postfx.vignette, postfx.gradient, postfx.dof, postfx.heat_haze].map(u8::from));
        part(&[u8::from(self.diagnostics)]);
        part(&self.replacements);
        part(self.samplers);
        for module in &self.modules {
            part(module);
        }
        part(&(self.env.len() as u64).to_le_bytes());
        for (key, value) in &self.env {
            part(key);
            part(value);
        }
        *hash.finalize().as_bytes()
    }
}

/// This run's identity, `None` (no manifest) if the executable cannot be read.
fn identity_now(dir: &Path) -> Option<[u8; IDENTITY]> {
    let exe = match exe_hash() {
        Ok(exe) => exe,
        Err(e) => {
            tracing::warn!(error = %e, "pipeline warm manifest: off, the executable cannot be read");
            return None;
        }
    };
    // Key the same active shadow variant as the pipeline workers. Without a
    // selected adapter there is no reliable replacement identity to reuse.
    crate::host::host()?;
    let parts = Parts {
        dir: dir.as_os_str().as_encoded_bytes().to_vec(),
        exe,
        translation: translation_settings(),
        // The settings file is read before the title runs (`larp_hle::settings::load`),
        // so before its first pipeline loads the manifest (`make::listed`).
        postfx: crate::shader_cache::postfx_asked(),
        diagnostics: cfg!(feature = "diagnostics"),
        replacements: crate::shader_replace::identity(),
        // After the host is made: its device primes the samplers.
        samplers: super::samplers::identity(),
        modules: [module("d3d12.dll"), module("D3D12Core.dll")],
        env: blob_env(std::env::vars_os()),
    };
    Some(parts.identity())
}

/// The settings a translation runs with, matching `crate::shader_cache::build`.
fn translation_settings() -> [u8; 32] {
    translation_settings_for(larp_shader::emit::host_float_bits())
}

fn translation_settings_for(float_bits: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&larp_shader::emit::loop_limit().to_le_bytes());
    crate::descriptor::host::probe_view_limit();
    hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
    hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
    hash.update(&larp_shader::emit::host_max_wave().to_le_bytes());
    hash.update(&float_bits.to_le_bytes());
    crate::shader_cache::hash_amd_settings(&mut hash);
    hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
    hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
    hash.update(&(larp_shader::SWITCHES.len() as u64).to_le_bytes());
    for name in larp_shader::SWITCHES {
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        match std::env::var_os(name) {
            Some(value) => {
                let value = value.as_encoded_bytes();
                hash.update(&[1]);
                hash.update(&(value.len() as u64).to_le_bytes());
                hash.update(value);
            }
            None => {
                hash.update(&[0]);
            }
        }
    }
    *hash.finalize().as_bytes()
}

fn exe_hash() -> io::Result<[u8; 32]> {
    let file = File::open(std::env::current_exe()?)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(file)?;
    Ok(*hash.finalize().as_bytes())
}

/// The loaded module `name`: its path and the bytes of its file, or that it
/// is not loaded.
fn module(name: &str) -> Vec<u8> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const ROOM: usize = 32_768;
    let mut out = name.as_bytes().to_vec();
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    // SAFETY: a terminated name; no reference is taken.
    let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if handle.is_null() {
        out.extend_from_slice(b": not loaded");
        return out;
    }
    let mut path = vec![0u16; ROOM];
    // SAFETY: a module's handle and a buffer of the length given.
    let length = unsafe { GetModuleFileNameW(handle, path.as_mut_ptr(), ROOM as u32) } as usize;
    let Some(path) = path.get(..length).filter(|p| !p.is_empty() && p.len() < ROOM) else {
        out.extend_from_slice(b": no path");
        return out;
    };
    let path = PathBuf::from(OsString::from_wide(path));
    out.extend_from_slice(b": ");
    out.extend_from_slice(path.as_os_str().as_encoded_bytes());
    match module_bytes(&path) {
        Ok(identity) => {
            out.push(1);
            out.extend_from_slice(&identity);
        }
        Err(e) => {
            out.push(0);
            out.extend_from_slice(format!(" unreadable {:?}", e.kind()).as_bytes());
        }
    }
    out
}

/// The bytes of the file at `path`, hashed: a replaced module changes this
/// even when its size and modification time are put back.
fn module_bytes(path: &Path) -> std::io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(&mut file)?;
    Ok(*hash.finalize().as_bytes())
}

/// Whether the variable `key` may change what a pipeline is described as.
fn affects_blobs(key: &OsStr) -> bool {
    let key = key.to_string_lossy().to_ascii_uppercase();
    (key.starts_with("LARP_") || key.starts_with("VKD3D_"))
        // translation_settings_for already hashes the selected pass mask.
        // For example, RX 9070 auto and an explicit "on" emit the same DXIL.
        && key != "LARP_AMD_FAST_FP"
        && !RUNTIME_ONLY.contains(&key.as_str())
        && !RUNTIME_ONLY_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
}

/// Those of `vars` that [`affects_blobs`], sorted by name and value.
fn blob_env(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut env: Vec<_> = vars
        .filter(|(key, _)| affects_blobs(key))
        .map(|(key, value)| (key.as_encoded_bytes().to_vec(), value.as_encoded_bytes().to_vec()))
        .collect();
    env.sort();
    env
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> Parts {
        Parts {
            dir: b"F:/cache/pipelines/blobs".to_vec(),
            exe: [1; 32],
            translation: [2; 32],
            postfx: Strips::default(),
            diagnostics: false,
            replacements: [3; 32],
            samplers: b"title places",
            modules: [b"d3d12.dll: C:/w/d3d12.dll".to_vec(), b"D3D12Core.dll: not loaded".to_vec()],
            env: vec![(b"LARP_X".to_vec(), b"1".to_vec())],
        }
    }

    #[test]
    fn a_host_float_mode_changes_the_translation_identity() {
        assert_ne!(translation_settings_for(0), translation_settings_for(1));
        assert_ne!(translation_settings_for(1), translation_settings_for(0b111));
        assert_eq!(translation_settings_for(0b101), translation_settings_for(0b101));
    }

    #[test]
    fn every_part_changes_the_identity() {
        type Flip = fn(&mut Parts);
        let flips: [(&str, Flip); 16] = [
            ("dir", |p| p.dir.push(b'2')),
            ("exe", |p| p.exe[31] ^= 1),
            ("translation settings", |p| p.translation[0] ^= 1),
            ("depth of field left out", |p| p.postfx.dof = true),
            ("vignette left out", |p| p.postfx.vignette = true),
            ("dark edges left out", |p| p.postfx.gradient = true),
            ("heat haze left out", |p| p.postfx.heat_haze = true),
            ("diagnostics", |p| p.diagnostics = true),
            ("replacements", |p| p.replacements[5] ^= 1),
            ("samplers refused", |p| p.samplers = b"this run's places"),
            ("samplers unordered", |p| p.samplers = b"unordered"),
            ("d3d12", |p| p.modules[0].push(b'!')),
            ("d3d12core", |p| p.modules[1] = b"D3D12Core.dll: C:/w/D3D12Core.dll".to_vec()),
            ("env value", |p| p.env[0].1 = b"2".to_vec()),
            ("env added", |p| p.env.push((b"VKD3D_CONFIG".to_vec(), b"fault".to_vec()))),
            ("env split", |p| p.env[0] = (b"LARP_X1".to_vec(), Vec::new())),
        ];
        let base = parts().identity();
        assert_eq!(base, parts().identity(), "deterministic");
        let mut seen = std::collections::HashSet::from([base]);
        for (name, flip) in flips {
            let mut p = parts();
            flip(&mut p);
            assert!(seen.insert(p.identity()), "{name} did not change the identity");
        }
    }

    #[test]
    fn the_environment_leaves_out_runtime_knobs() {
        let vars = [
            "LARP_UPLOAD_ARENA_SHARED", "LARP_UPLOAD_ARENA_AHEAD", "LARP_HEAP_GROW_ONE", "LARP_UPLOAD_HEAP_RETAIN",
            "LARP_ASYNC_RESIDENT", "LARP_MIPS_READ_POOL", "LARP_TEXTURE_ALLOC_INFO_CACHE", "LARP_TEXHEAP_FAST_SEARCH",
            "LARP_CARD_HEAP_MB", "LARP_TEX_BLOCK_MB", "LARP_COMPACT_TIMING", "LARP_COMPACT_TEXTURES",
            "LARP_PRELOAD", "LARP_PRELOAD_FLUSH_S", "LARP_KEEP_GRAPHICS_PIPELINES", "LARP_KEEP_DRAWN_PIPELINES",
            "LARP_KEEP_WORLD_LOAD", "LARP_QUAD_PREWARM", "LARP_QUAD_VARIANT_WAIT", "LARP_PIPELINE_BLOBS_MEMORY_MB",
            "LARP_PIPELINE_WAIT_MS", "LARP_PIPELINE_HOLD_PRIORITY", "LARP_WORKER_STACK_MB", "LARP_LOG",
            "LARP_LOG_FILE", "LARP_CARD_TIMES", "LARP_WARM_MANIFEST", "LARP_HIDE_PIPELINE_BANNER",
            "LARP_GAME_LANGUAGE", "LARP_WEATHER_FIX", "LARP_VSYNC", "LARP_NO_TEARING", "larp_log", "PATH", "LARPX",
            "LARP_SHADER_REPLACE", "VKD3D_CONFIG", "LARP_PRELOADX", "Larp_Pipeline_Blobs",
        ];
        let env = blob_env(vars.iter().rev().map(|k| (OsString::from(k), OsString::from("v"))));
        let names: Vec<&[u8]> = env.iter().map(|(k, _)| k.as_slice()).collect();
        assert_eq!(names, [&b"LARP_PRELOADX"[..], b"LARP_SHADER_REPLACE", b"Larp_Pipeline_Blobs", b"VKD3D_CONFIG"]);
    }

    #[test]
    fn runtime_changes_reuse_entries_but_description_inputs_do_not() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), name(2))]);
        let with = |key: &str| {
            let mut changed = base.clone();
            changed.env.extend(blob_env([(OsString::from(key), OsString::from("1"))].into_iter()));
            decode(&bytes, &changed.identity())
        };
        for key in [
            "LARP_NO_TEARING", "LARP_PERF_OVERLAY", "LARP_PANEL_SCALE", "LARP_OVERLAY_THEME", "LARP_DLSS_PRESET",
            "LARP_XESS_FG", "Larp_Input_Script", "LARP_PROMPTS", "LARP_MNK_BINDINGS", "LARP_DS_TRIGGERS",
            "LARP_DS_TRIGGER_STRENGTH", "LARP_DS_TRIGGER_RUMBLE", "LARP_DS_HAPTICS", "LARP_DS_LIGHTBAR",
            "LARP_DS_TOUCHPAD", "LARP_DS_SDL", "LARP_OWNED", "LARP_DSTORAGE_CACHE_GB", "LARP_DSTORAGE_PRIORITY",
            "LARP_SUBRENDER_WORKERS", "LARP_ADAPTIVE_MIP_LIMITS",
            "LARP_ASYNC_COMPUTE", "LARP_HOST_RAM_FLOOR_MB", "LARP_RECORD_PRIORITY", "LARP_TEXTURE_AT_CACHE",
            "LARP_TITLE_PRIORITY_MAX", "LARP_AUDIO_LOGICAL_CAP", "LARP_AUDIO_TIMING",
            "LARP_MIXER_CADENCE", "LARP_PIPELINE_RECOVERY",
            "LARP_PIPELINE_WORKERS", "LARP_IN_WORLD_PIPELINE_WORKERS", "LARP_PRELOAD_THREADS", "LARP_PRELOAD_CPU",
            "LARP_CONTROLS", "LARP_NV_COMPILER_PRIO", "LARP_LAZY_PIPELINES", "LARP_LAZY_DRAWN_REPLAY",
            "LARP_CUT_PSO_PRELOAD", "LARP_WARM_SIBLINGS",
            "LARP_DATA_DIR", "LARP_TILES_AFTER_COPIES", "LARP_COMPILER_GUARD", "LARP_AMD_FAST_FP",
            "LARP_SHADOW_SLABS", "LARP_COPY_SLAB", "LARP_DEFER_LISTS", "LARP_ALLOCATOR_RETIRE",
            "LARP_DLSS_BIAS_MASK", "LARP_ALIAS_SHARE", "LARP_ALIAS_OWN", "LARP_ALIAS_WHOLE", "LARP_ALIAS_SHARE_MIN",
            "LARP_THIN_THREADS", "LARP_THIN_EARLY_PRIORITY", "LARP_THIN_LARGEST_FIRST", "LARP_THIN_TRACE_MS",
            "LARP_DRIVER_CACHE_TRIM", "LARP_KEEP_MIN_FREE_MB", "LARP_INFLATE_CACHE_MB", "LARP_INFLATE_STATS", "LARP_ARENA_KEEP",
            "LARP_CAPTURE", "LARP_CAPTURE_FULLRES", "LARP_CAPTURE_WORLD", "LARP_CAPTURE_WORLD_EVERY",
            "LARP_CAPTURE_FRAMES",
            "LARP_REPLAY_CAPTURE", "LARP_REPLAY_AFTER", "LARP_REPLAY_LIVE", "LARP_REPLAY_UNPACED",
            "LARP_TABLE_REPLAY_CAPTURE", "LARP_TABLE_REPLAY_AFTER",
            "LARP_RR_FRESH_FRAMES", "LARP_PSO_BIND_TRACE_US", "LARP_PSO_PREBIND",
            "LARP_FRAME_RATE", "LARP_MEM_LOG", "LARP_LOG_FILE",
            "LARP_TRANSITION_RUNS", "LARP_COALESCE_LIST_BARRIERS",
            "LARP_STRIPED_SWEEP", "LARP_UPLOAD_TAILS",
        ] {
            let entries = with(key).unwrap_or_else(|| panic!("{key} invalidated the manifest"));
            assert_eq!(entries.get(&name(1)), Some(&name(2)));
        }
        for key in [
            "LARP_INPUT_SCRIPT_2", "LARP_DS_UNKNOWN", "LARP_MIP_BIAS", "LARP_SHADER_REPLACE", "LARP_DLSS_INT8",
            "LARP_MODS_DIR", "LARP_NO_MODS", "LARP_MNK",
            "LARP_CAPTURE_UNKNOWN", "LARP_CAPTURE_WORLD_UNKNOWN", "LARP_CAPTUREX",
            "LARP_REPLAY_UNKNOWN", "LARP_TABLE_REPLAY_UNKNOWN",
            "LARP_MIXER_CADENCE_UNKNOWN", "LARP_PIPELINE_RECOVERY_UNKNOWN",
            "LARP_FRAME_RATE_UNKNOWN", "LARP_MEM_LOG_UNKNOWN",
            "LARP_MFG_UNLOCKER", "LARP_RT", "LARP_AMD_GLASS_PREPASS", "VKD3D_CONFIG",
        ] {
            assert!(with(key).is_none(), "{key} must stay in the identity");
        }
    }

    #[test]
    fn runtime_knobs_never_name_a_description_input() {
        let inputs = larp_shader::SWITCHES.iter().copied().chain(["LARP_SHADER_REPLACE", "LARP_PIPELINE_BLOBS"]);
        for input in inputs {
            assert!(affects_blobs(OsStr::new(input)), "{input} is left out of the identity");
            assert!(!RUNTIME_ONLY.contains(&input), "{input} is listed as runtime-only");
        }
        for knob in RUNTIME_ONLY {
            assert!(!affects_blobs(OsStr::new(knob)), "{knob}");
        }
    }

    fn name(n: u8) -> [u8; 16] {
        [n; 16]
    }

    fn fixture(label: &str) -> io::Result<PathBuf> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-manifest-{label}-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir)?;
        Ok(dir)
    }

    #[test]
    fn shared_blob_directory_keeps_both_identities_across_a_b_a() -> io::Result<()> {
        let dir = fixture("shared")?;
        let identity = |mods: &str| {
            let mut p = parts();
            p.env = blob_env([(OsString::from("LARP_MODS_DIR"), OsString::from(mods))].into_iter());
            p.identity()
        };
        let a = identity("mods/a");
        let b = identity("mods/b");
        assert_ne!(a, b);
        for (id, blob) in [(a, name(2)), (b, name(3))] {
            let (loaded, _) = load_from(&dir, id, Mode::On);
            assert!(state(&loaded).entries.is_empty());
            assert!(flush_loaded(&loaded).is_none());
            *state(&loaded) = State { entries: Entries::from([(name(1), blob)]), dirty: true };
            assert_eq!(flush_loaded(&loaded).unwrap()?, 1);
        }
        for (id, blob) in [(a, name(2)), (b, name(3))] {
            let (loaded, _) = load_from(&dir, id, Mode::On);
            let listed = state(&loaded).entries.get(&name(1)).copied();
            assert_eq!(listed, Some(blob));
            assert_eq!(warm_decision(loaded.mode, true, listed.is_some(), false), Warm::Normal);
            assert_eq!(warm_decision(loaded.mode, true, listed.is_some(), true), Warm::Skip);
            assert!(flush_loaded(&loaded).is_none());
        }
        assert_eq!(std::fs::read_dir(&dir)?.count(), 2);
        std::fs::remove_dir_all(dir)
    }

    #[test]
    fn v1_is_never_imported_or_overwritten_even_when_publication_retries() -> io::Result<()> {
        let dir = fixture("rollback")?;
        let identity = parts().identity();
        let hex = blake3::Hash::from_bytes(identity).to_hex();
        let v1_paths = [dir.join("warm-manifest-v1.bin"), dir.join(format!("warm-manifest-v1-{hex}.bin"))];
        let mut v1 = b"VICMAN01".to_vec();
        v1.extend_from_slice(&identity);
        v1.extend_from_slice(&name(1));
        v1.extend_from_slice(&name(2));
        for path in &v1_paths {
            std::fs::write(path, &v1)?;
        }

        let (loaded, found) = load_from(&dir, identity, Mode::Verify);
        assert_eq!(found, "none");
        assert_eq!(loaded.path, dir.join(format!("warm-manifest-v2-{hex}.bin")));
        assert!(state(&loaded).entries.is_empty());
        assert!(flush_loaded(&loaded).is_none());
        *state(&loaded) = State { entries: Entries::from([(name(1), name(3))]), dirty: true };
        // Block the final rename after the temporary file was written.
        std::fs::create_dir(&loaded.path)?;
        assert!(flush_loaded(&loaded).unwrap().is_err());
        assert!(state(&loaded).dirty);
        assert_eq!(std::fs::read_dir(&dir)?.count(), 3);
        std::fs::remove_dir(&loaded.path)?;
        assert_eq!(flush_loaded(&loaded).unwrap()?, 1);
        let bytes = encode(&identity, vec![(name(1), name(3))]);
        for _ in 0..2 {
            let (again, found) = load_from(&dir, identity, Mode::On);
            assert_eq!(found, "current");
            assert_eq!(state(&again).entries.get(&name(1)), Some(&name(3)));
            assert!(flush_loaded(&again).is_none());
            assert_eq!(std::fs::read(&loaded.path)?, bytes);
        }
        for path in v1_paths {
            assert_eq!(std::fs::read(path)?, v1);
        }
        std::fs::remove_dir_all(dir)
    }

    #[test]
    fn damaged_manifest_rebuilds_from_new_descriptions_only() -> io::Result<()> {
        let dir = fixture("recovery")?;
        let id = parts().identity();
        let path = manifest_path(&dir, &id);
        std::fs::create_dir(&path)?;
        let (unreadable, _) = load_from(&dir, id, Mode::On);
        assert!(state(&unreadable).entries.is_empty());
        assert!(flush_loaded(&unreadable).is_none());
        std::fs::remove_dir(&path)?;
        let mut damaged = encode(&id, vec![(name(1), name(2)), (name(5), name(6))]);
        let mut truncated = damaged.clone();
        truncated.drain(HEADER + RECORD..HEADER + 2 * RECORD);
        damaged[HEADER + RECORD + 16] ^= 1;
        for bytes in [damaged, truncated, vec![0; HEADER - 1], encode(&[8; IDENTITY], vec![(name(1), name(3))])] {
            std::fs::write(&path, bytes)?;
            let (loaded, found) = load_from(&dir, id, Mode::On);
            assert_eq!(found, "invalid manifest");
            assert!(state(&loaded).entries.is_empty());
            let listed = state(&loaded).entries.contains_key(&name(1));
            assert_eq!(warm_decision(loaded.mode, true, listed, true), Warm::Normal);
            assert!(flush_loaded(&loaded).is_none());
            *state(&loaded) = State { entries: Entries::from([(name(1), name(4))]), dirty: true };
            assert_eq!(flush_loaded(&loaded).unwrap()?, 1);
            let (recovered, _) = load_from(&dir, id, Mode::On);
            assert_eq!(state(&recovered).entries, Entries::from([(name(1), name(4))]));
            assert!(flush_loaded(&recovered).is_none());
        }
        std::fs::remove_dir_all(dir)
    }

    #[test]
    fn publication_bounds_only_recognized_manifests() -> io::Result<()> {
        use std::time::{Duration, UNIX_EPOCH};
        let dir = fixture("retention")?;
        let old = |i: usize| manifest_path(&dir, &[i as u8; IDENTITY]);
        for i in 1..=KEEP_MANIFESTS + 1 {
            std::fs::write(old(i), encode(&[i as u8; IDENTITY], vec![]))?;
            let time = UNIX_EPOCH + Duration::from_secs(1_700_000_000 + i as u64 * 60);
            File::options().write(true).open(old(i))?.set_modified(time)?;
        }
        let hex = blake3::Hash::from_bytes([92; IDENTITY]).to_hex();
        let untouched = [
            dir.join("warm-manifest-v1.bin"),
            dir.join(format!("warm-manifest-v1-{hex}.bin")),
            old(90),
            old(91).with_extension("123.tmp"),
        ];
        for path in &untouched {
            std::fs::write(path, encode(&[92; IDENTITY], vec![]))?;
            File::options().write(true).open(path)?.set_modified(UNIX_EPOCH + Duration::from_secs(1_600_000_000))?;
        }
        std::fs::create_dir(old(93))?;
        // The oldest file is still in use, without any new entries to save.
        let (warm, found) = load_from(&dir, [1; IDENTITY], Mode::On);
        assert_eq!(found, "current");
        assert!(flush_loaded(&warm).is_none());
        let (loaded, _) = load_from(&dir, [99; IDENTITY], Mode::On);
        state(&loaded).dirty = true;
        assert_eq!(flush_loaded(&loaded).unwrap()?, 0);
        assert!(loaded.path.is_file());
        for i in 1..=KEEP_MANIFESTS + 1 {
            assert_eq!(old(i).is_file(), i == 1 || i > 3, "file {i}");
        }
        assert!(old(93).is_dir());
        assert!(untouched.iter().all(|path| path.is_file()));
        std::fs::remove_dir_all(dir)
    }

    #[test]
    fn manifest_only_checkpoint_retries_after_a_write_error() -> io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-checkpoint-{}-{nonce}", std::process::id()));
        let entries = Entries::from([(name(1), name(2))]);
        let (loaded, _) = load_from(&dir, [7; IDENTITY], Mode::On);
        *state(&loaded) = State { entries: entries.clone(), dirty: true };
        // A file in the directory's place forces a real failed write.
        std::fs::write(&dir, b"occupied")?;
        assert!(flush_loaded(&loaded).unwrap().is_err());
        assert!(state(&loaded).dirty);
        std::fs::remove_file(&dir)?;
        assert_eq!(flush_loaded(&loaded).unwrap()?, 1);
        assert_eq!(decode(&std::fs::read(&loaded.path)?, &loaded.identity), Some(entries));
        assert!(!state(&loaded).dirty);
        assert!(flush_loaded(&loaded).is_none());
        std::fs::remove_file(&loaded.path)?;
        std::fs::remove_dir(dir)
    }

    #[test]
    fn v2_round_trips_deterministically_and_replaces_the_whole_file() -> io::Result<()> {
        let identity = [7u8; IDENTITY];
        let entries = vec![(name(1), name(2)), (name(3), name(4)), (name(5), name(6))];
        let bytes = encode(&identity, entries.clone());
        assert_eq!(bytes.len(), HEADER + 3 * RECORD + blake3::OUT_LEN);
        let (body, digest) = bytes.split_at(HEADER + 3 * RECORD);
        assert_eq!(&body[..MAGIC.len()], b"VICMAN02");
        assert_eq!(digest, blake3::hash(body).as_bytes());
        let expected: Entries = entries.iter().copied().collect();
        assert_eq!(decode(&bytes, &identity), Some(expected));
        assert_eq!(bytes, encode(&identity, entries.iter().rev().copied().collect()));
        assert_eq!(decode(&bytes, &[8u8; IDENTITY]), None);
        let empty = encode(&identity, vec![]);
        assert_eq!(decode(&empty, &identity), Some(Entries::new()));

        let dir = fixture("replace")?;
        let path = manifest_path(&dir, &identity);
        write_whole(&path, &bytes)?;
        write_whole(&path, &empty)?;
        assert_eq!(std::fs::read(&path)?, empty);
        assert_eq!(std::fs::read_dir(&dir)?.count(), 1, "no temporary file left");
        std::fs::remove_dir_all(dir)
    }

    #[test]
    fn any_damaged_byte_truncation_or_suffix_rejects_the_whole_snapshot() {
        let id = parts().identity();
        let mut bytes = encode(&id, vec![(name(1), name(2)), (name(3), name(4))]);
        for i in 0..bytes.len() {
            assert!(decode(&bytes[..i], &id).is_none(), "truncated to {i} bytes");
            bytes[i] ^= 1;
            assert!(decode(&bytes, &id).is_none(), "flipped byte {i}");
            bytes[i] ^= 1;
        }
        for n in 1..=RECORD {
            bytes.push(9);
            assert!(decode(&bytes, &id).is_none(), "{n} extra bytes");
        }
    }

    #[test]
    fn even_a_matching_digest_requires_a_v2_header_and_whole_sorted_unique_records() {
        let id = parts().identity();
        let check_invalid = |mut body: Vec<u8>| {
            let digest = blake3::hash(&body);
            body.extend_from_slice(digest.as_bytes());
            assert!(decode(&body, &id).is_none());
        };
        let mut body = encode(&id, vec![(name(1), name(2)), (name(3), name(4))]);
        body.truncate(HEADER + 2 * RECORD);
        let mut v1 = body.clone();
        v1[..MAGIC.len()].copy_from_slice(b"VICMAN01");
        check_invalid(v1);
        let mut torn = body.clone();
        torn.pop();
        check_invalid(torn);
        body[HEADER..HEADER + 16].copy_from_slice(&name(3));
        check_invalid(body.clone());
        body[HEADER..HEADER + 16].copy_from_slice(&name(5));
        check_invalid(body);
    }

    #[test]
    fn only_32_hex_digit_keys_and_names_are_kept() {
        let key = "0123456789abcdef0123456789abcdef";
        let name = "fedcba9876543210fedcba9876543210";
        assert_eq!(hex16(key).map(|b| to_hex(&b)).as_deref(), Some(key));
        let mut entries = Entries::new();
        assert!(note_into(&mut entries, key, name));
        assert!(!note_into(&mut entries, key, name), "the same entry is no change");
        for bad in [
            "",
            "abc",
            "0123456789abcdef0123456789abcde",
            "0123456789abcdef0123456789abcdef0",
            "0123456789ABCDEF0123456789abcdef",
            "0123456789abcdef0123456789abcdeg",
        ] {
            assert_eq!(hex16(bad), None, "{bad:?}");
            assert!(!note_into(&mut entries, bad, name));
            assert!(!note_into(&mut entries, key, bad));
        }
        assert_eq!(entries.len(), 1);
    }

    #[test]
    fn a_name_of_this_runs_own_is_never_kept_and_drops_the_entry() {
        let key = "0123456789abcdef0123456789abcdef";
        let name = "fedcba9876543210fedcba9876543210";
        let later = "00112233445566778899aabbccddeeff";
        let mut entries = Entries::new();
        assert!(!described_into(&mut entries, key, Some(name), true));
        assert!(described_into(&mut entries, key, Some(name), false));
        assert!(!described_into(&mut entries, key, None, false));
        assert!(described_into(&mut entries, key, Some(later), true));
        assert!(entries.is_empty());
    }

    #[test]
    fn the_decision_passes_over_only_a_listed_blob_only_pipeline_on_disk() {
        for mode in [Mode::Off, Mode::On, Mode::Verify] {
            for warming in [false, true] {
                for listed in [false, true] {
                    for on_disk in [false, true] {
                        let expected = match (mode, warming && listed && on_disk) {
                            (Mode::On, true) => Warm::Skip,
                            (Mode::Verify, true) => Warm::Verify,
                            _ => Warm::Normal,
                        };
                        assert_eq!(warm_decision(mode, warming, listed, on_disk), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn the_switch_reads_off_verify_and_on() {
        let mode = |value: Option<&str>| parse_mode(value.map(OsStr::new));
        for off in ["0", "off", "OFF", " false ", "no", "No", "0\r"] {
            assert_eq!(mode(Some(off)), Mode::Off, "{off:?}");
        }
        assert_eq!(mode(Some("verify")), Mode::Verify);
        assert_eq!(mode(Some(" Verify")), Mode::Verify);
        for on in [None, Some("1"), Some(""), Some(" "), Some("on"), Some("TRUE"), Some("yes")] {
            assert_eq!(mode(on), Mode::On, "{on:?}");
        }
        for bogus in ["2", "disabled", "verify-all", "\"0\""] {
            assert_eq!(mode(Some(bogus)), Mode::On, "{bogus:?}");
        }
    }
}
