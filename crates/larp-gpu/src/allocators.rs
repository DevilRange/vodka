//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and returned to the
//! thread that created it (or dropped if that thread has ended). Keeping
//! reset allocators affine to their thread prevents a thread that records
//! dozens of lists a frame from rotating its allocators into lighter
//! threads' pools and inflating every pool's command-buffer high-water
//! mark. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.
//!
//! **Letting go.** Under Wine an allocator's memory is the host driver's:
//! vkd3d-proton keeps the Vulkan command buffers of the lists opened on it
//! and resets its pool without releasing them, and RADV keeps each command
//! buffer's largest command stream and upload buffer, on the card where all
//! of its memory is CPU-visible. That is card memory no pool of the account
//! names, it only grows, and nothing but the allocator's release gives it
//! back. Each release costs: the driver frees hundreds of buffers at once
//! and the frame after it tends to come late. So an allocator is let go
//! only while the card is short of memory ([`short_of_memory`]), and then
//! at its reset once it is [`MAX_AGE`] old, or after [`IDLE`] kept with no
//! thread taking it; one a frame at most, on a thread of its own
//! ([`let_go`]). A card with room keeps its allocators, as on Windows.
//! (`LARP_ALLOCATOR_RETIRE`, a switch: on by default under Wine only. The
//! rule, its two times and the release thread are LarpCity PR #4460's, by
//! Bios2000; the per-thread pools are LarpCity PR #5573's, by brutalizer69.)

use std::cell::RefCell;
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: direct lists, copy queue lists, and compute queue lists.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 3] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
];

/// One thread's reset-and-free allocators, by kind (LIFO for hot reuse).
struct Home<T> {
    by_kind: Mutex<[Vec<T>; 3]>,
}

impl<T> Home<T> {
    fn new() -> Self {
        Self { by_kind: Mutex::new([Vec::new(), Vec::new(), Vec::new()]) }
    }

    fn push(&self, kind: usize, item: T, free_count: &AtomicUsize) {
        self.by_kind.lock().unwrap_or_else(|e| e.into_inner())[kind].push(item);
        free_count.fetch_add(1, Relaxed);
    }

    fn pop(&self, kind: usize, free_count: &AtomicUsize) -> Option<T> {
        let item = self.by_kind.lock().unwrap_or_else(|e| e.into_inner())[kind].pop();
        if item.is_some() {
            free_count.fetch_sub(1, Relaxed);
        }
        item
    }

    /// Takes the item of `kind` kept longest, if `idle` says so of it. A
    /// thread takes its newest first ([`Home::pop`]), so the oldest is the
    /// one it has needed least.
    fn pop_oldest_if(&self, kind: usize, free_count: &AtomicUsize, idle: impl FnOnce(&T) -> bool) -> Option<T> {
        let mut by_kind = self.by_kind.lock().unwrap_or_else(|e| e.into_inner());
        if !by_kind[kind].first().is_some_and(idle) {
            return None;
        }
        free_count.fetch_sub(1, Relaxed);
        Some(by_kind[kind].remove(0))
    }

    fn drain_all(&self, free_count: &AtomicUsize) -> Vec<T> {
        let mut by_kind = self.by_kind.lock().unwrap_or_else(|e| e.into_inner());
        let mut drained = Vec::with_capacity(by_kind.iter().map(Vec::len).sum());
        for q in &mut *by_kind {
            free_count.fetch_sub(q.len(), Relaxed);
            drained.append(q);
        }
        drained
    }
}

/// Reset allocators currently held across all threads' [`Home`] pools.
static FREE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    /// An exclusive native recording. Check busy allocators without
    /// acquiring their lease-state locks.
    recording: AtomicBool,
    home: Weak<Home<Arc<Pooled>>>,
    /// When it was made, and when it was last reset and kept ([`since`]).
    born: Duration,
    kept: AtomicU64,
    state: Mutex<State>,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// In a thread's allocators for the frame ([`Taken`]): lists may still
    /// be opened on it.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            self.pooled.recording.store(false, Release);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            self.pooled.recording.store(false, Release);
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Resets an allocator no lease and no thread holds and returns it to its
/// owning thread's [`Home`] pool, or drops it if that thread has ended.
/// (Nothing else can reach it: no thread takes it, no list is on it.)
fn free(pooled: Arc<Pooled>) {
    let Some(home) = pooled.home.upgrade() else {
        return;
    };
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
    let kind = pooled.kind;
    let now = since();
    let go = retire() && SHORT.load(Relaxed);
    if go && now.saturating_sub(pooled.born) >= MAX_AGE && one_this_frame() {
        let_go(pooled);
        return;
    }
    pooled.kept.store(now.as_millis() as u64, Relaxed);
    home.push(kind, pooled, &FREE_COUNT);
    if go {
        let idle = |p: &Arc<Pooled>| now.saturating_sub(Duration::from_millis(p.kept.load(Relaxed))) >= IDLE;
        // The frame's one is asked for only once an idle one is found.
        if let Some(p) = home.pop_oldest_if(kind, &FREE_COUNT, |p| idle(p) && one_this_frame()) {
            let_go(p);
        }
    }
}

/// How old an allocator is let go at its reset, and how long one is kept
/// with no thread taking it, while the card is short of memory (module
/// comment). LarpCity PR #4460's times: on its 8 GB cards 120 s held the
/// memory outside the pools under 1 GB where 600 s let the card fill first.
const MAX_AGE: Duration = Duration::from_secs(120);
const IDLE: Duration = Duration::from_secs(30);

/// The time since the first call: what [`Pooled`]'s times count from.
fn since() -> Duration {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed()
}

/// Whether allocators are let go at all (`LARP_ALLOCATOR_RETIRE`; unset:
/// under Wine only, module comment).
fn retire() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = retire_from(std::env::var_os("LARP_ALLOCATOR_RETIRE").as_deref(), crate::host::on_wine);
        if on {
            tracing::info!(
                "command allocators: while the card is short of memory, let go at their reset after {} s, and after \
                 {} s kept with no thread taking them (LARP_ALLOCATOR_RETIRE; on by default under Wine only)",
                MAX_AGE.as_secs(),
                IDLE.as_secs()
            );
        }
        on
    })
}

/// [`retire`] from the variable's value: a switch word decides (case and
/// surrounding whitespace ignored, as cmd keeps them), anything else
/// leaves it to `wine`.
fn retire_from(value: Option<&std::ffi::OsStr>, wine: impl FnOnce() -> bool) -> bool {
    let said = value.map(|v| v.to_string_lossy().trim().to_ascii_lowercase());
    match said.as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => wine(),
    }
}

/// The card is short of memory for the allocators, as [`card`] last found.
/// With no figures yet, or none at all, it is not: allocators are kept.
static SHORT: AtomicBool = AtomicBool::new(false);

/// The card's figures of the frame (`crate::cardmem::pressure_tick`, once a
/// frame): decides [`SHORT`], which [`free`] reads with no lock taken.
pub(crate) fn card(figures: Option<crate::cardmem::Figures>) {
    let Some(f) = figures else { return };
    let was = SHORT.load(Relaxed);
    let short = short_of_memory(&f, was);
    if short != was {
        SHORT.store(short, Relaxed);
        if retire() {
            // Info: the state changes seldom (a reserve of hysteresis).
            tracing::info!(
                "command allocators: the card is {} short of memory ({} MB in use, target {} MB, reserve {} MB); \
                 {} let go since the start",
                if short { "now" } else { "no longer" },
                f.used >> 20,
                f.target() >> 20,
                f.reserve() >> 20,
                COUNTS[GONE].load(Relaxed)
            );
        }
    }
}

/// Whether the card is short of memory for the allocators: its use came
/// within the layer's reserve of its target (`crate::cardmem::Figures`),
/// and, once short (`was`), until it is below that by another reserve, so
/// that the state does not flip with every frame. That is below the target,
/// so the allocators give way before the streamed textures are trimmed for
/// room. (LarpCity PR #4460.)
fn short_of_memory(f: &crate::cardmem::Figures, was: bool) -> bool {
    let reserve = f.reserve();
    let start = f.target().saturating_sub(reserve);
    let stop = start.saturating_sub(reserve);
    if was { f.used >= stop } else { f.used >= start }
}

/// The frame an allocator was last let go in.
static GONE_AT: AtomicU64 = AtomicU64::new(u64::MAX);

/// Whether no allocator was let go in this frame yet; it is one now. The
/// releases of a moment (every allocator made as the world loaded is
/// [`MAX_AGE`] old at once) are spread over as many frames.
fn one_this_frame() -> bool {
    let frame = crate::queue::presented();
    GONE_AT.swap(frame, Relaxed) != frame
}

/// Lets `pooled` go, on a thread of its own: the host driver frees the
/// command pool, its command buffers and their memory there (LarpCity PR
/// #4460 measured 4 ms at the median and 23 ms at most for one), not on
/// the thread that records or lands lists. The caller may hold one more
/// reference (a lease about to drop it); whichever is dropped last
/// releases the allocator, and either thread may.
fn let_go(pooled: Arc<Pooled>) {
    static TO: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Arc<Pooled>>>>> = OnceLock::new();
    COUNTS[GONE].fetch_add(1, Relaxed);
    let to = TO.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Arc<Pooled>>();
        let spawned = std::thread::Builder::new().name("larp allocator release".into()).spawn(move || {
            for pooled in receive {
                drop(pooled);
            }
        });
        spawned.ok().map(|_| Mutex::new(send))
    });
    if let Some(to) = to {
        // No thread, or it has ended: the allocator is dropped here.
        let _ = to.lock().unwrap_or_else(|e| e.into_inner()).send(pooled);
    }
}

/// A thread's allocators for the frame, by kind, and its affine free pool.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 3],
    home: Option<Arc<Home<Arc<Pooled>>>>,
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use std::ffi::OsStr;

    use super::{COPY, DIRECT, Home, drain_preserving_capacity, retire_from, short_of_memory};

    #[test]
    fn allocators_are_let_go_by_default_only_under_wine() {
        assert!(retire_from(None, || true));
        assert!(!retire_from(None, || false));
        assert!(!retire_from(Some(OsStr::new("")), || false));
        for off in ["0", " 0 ", "off", "FALSE", "no"] {
            assert!(!retire_from(Some(OsStr::new(off)), || true), "{off:?}");
        }
        for on in ["1", "on", " Yes ", "true"] {
            assert!(retire_from(Some(OsStr::new(on)), || false), "{on:?}");
        }
    }

    #[test]
    fn the_card_is_short_within_a_reserve_of_its_target_and_stays_so_for_another() {
        let short_at = |budget: u64, used: u64, was: bool| {
            let f = crate::cardmem::Figures { budget: budget << 20, system: budget << 20, used: used << 20 };
            short_of_memory(&f, was)
        };
        // 16 GB: target 15872 MB (a thirty-second off), reserve 1024 MB.
        // 8 GB: target 7936 MB, reserve 512 MB.
        for (budget, start, stop) in [(16384, 14848, 13824), (8192, 7424, 6912)] {
            assert!(!short_at(budget, start - 1, false), "{budget}");
            assert!(short_at(budget, start, false), "{budget}");
            assert!(short_at(budget, start - 1, true), "{budget}");
            assert!(short_at(budget, stop, true), "{budget}");
            assert!(!short_at(budget, stop - 1, true), "{budget}");
            assert!(!short_at(budget, stop, false), "{budget}");
        }
    }

    #[test]
    fn only_the_oldest_kept_goes_for_idling_and_only_of_its_kind() {
        let free_count = AtomicUsize::new(0);
        let home = Home::new();
        for item in [1, 2, 3] {
            home.push(DIRECT, item, &free_count);
        }
        home.push(COPY, 9, &free_count);

        assert_eq!(home.pop_oldest_if(DIRECT, &free_count, |_| false), None);
        assert_eq!(free_count.load(Relaxed), 4);
        assert_eq!(home.pop_oldest_if(DIRECT, &free_count, |&item| item == 1), Some(1));
        assert_eq!(home.pop_oldest_if(DIRECT, &free_count, |&item| item == 3), None, "2 is the oldest now");
        assert_eq!(free_count.load(Relaxed), 3);
        // The thread still takes its newest first.
        assert_eq!(home.pop(DIRECT, &free_count), Some(3));
        assert_eq!(home.pop_oldest_if(COPY, &free_count, |_| true), Some(9));
        assert_eq!(home.pop_oldest_if(COPY, &free_count, |_| true), None);
        assert_eq!(free_count.load(Relaxed), 1);
    }

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }

    #[test]
    fn home_keeps_allocators_affine_per_thread_and_tracks_free_count() {
        let free_count = AtomicUsize::new(0);
        let heavy = Arc::new(Home::new());
        let light = Arc::new(Home::new());

        heavy.push(DIRECT, "heavy-1", &free_count);
        heavy.push(DIRECT, "heavy-2", &free_count);
        light.push(DIRECT, "light-1", &free_count);
        light.push(COPY, "light-copy", &free_count);
        assert_eq!(free_count.load(Relaxed), 4);

        assert_eq!(light.pop(DIRECT, &free_count), Some("light-1"));
        assert_eq!(light.pop(DIRECT, &free_count), None);
        assert_eq!(heavy.pop(DIRECT, &free_count), Some("heavy-2"));
        assert_eq!(heavy.pop(DIRECT, &free_count), Some("heavy-1"));
        assert_eq!(light.pop(COPY, &free_count), Some("light-copy"));
        assert_eq!(free_count.load(Relaxed), 0);
    }

    #[test]
    fn dropping_home_drains_buffered_items_and_invalidates_weak_return() {
        let free_count = AtomicUsize::new(0);
        let home = Arc::new(Home::new());
        let weak = Arc::downgrade(&home);

        home.push(DIRECT, 10u32, &free_count);
        home.push(COPY, 20u32, &free_count);
        assert_eq!(free_count.load(Relaxed), 2);

        let drained = home.drain_all(&free_count);
        assert_eq!(drained, [10, 20]);
        assert_eq!(free_count.load(Relaxed), 0);

        drop(home);
        assert!(weak.upgrade().is_none());
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                let mut state = lock(&pooled);
                state.taken = false;
                if state.leases == 0 {
                    drop(state);
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
        if let Some(home) = self.home.take() {
            drop(home.drain_all(&FREE_COUNT));
        }
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const {
        RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new(), Vec::new()], home: None })
    };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let found = taken.by_kind[kind].iter().rev().find(|p| claim(p, frame)).cloned();
            match found {
                Some(p) => Ok(p),
                None => {
                    let home = taken.home.get_or_insert_with(|| Arc::new(Home::new())).clone();
                    let p = take(kind, true, Some(&home))?;
                    claim(&p, frame);
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            let p = take(kind, false, None)?;
            claim(&p, frame);
            Ok(p)
        })?;
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    if pooled.recording.load(Relaxed) || pooled.recording.swap(true, Acquire) {
        return false;
    }
    let mut state = lock(pooled);
    state.leases += 1;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept in this thread's [`Home`] pool or made,
/// taken by a thread (`taken`) or by one list alone.
fn take(kind: usize, taken: bool, home: Option<&Arc<Home<Arc<Pooled>>>>) -> windows::core::Result<Arc<Pooled>> {
    let kept = home.and_then(|h| h.pop(kind, &FREE_COUNT));
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                recording: AtomicBool::new(false),
                home: home.map(Arc::downgrade).unwrap_or_default(),
                born: since(),
                kept: AtomicU64::new(0),
                state: Mutex::default(),
            })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
const GONE: usize = 5;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); allocators alive; and, since the start, allocators let
/// go ([`let_go`]).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): host lists sent that hold no work
/// by `crate::host::HostList::untouched` (no draw, dispatch, copy, clear,
/// texture state or bottom-of-pipe write; barriers on no texture and state
/// alone do not count).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// A host list with no work by that measure was sent (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn sent_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = FREE_COUNT.load(Relaxed);
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists sent that hold no work (no draw, dispatch, copy, clear, texture state or bottom-of-pipe write) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free, {} let go since the start; host lists not sent as they held \
         nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        COUNTS[GONE].load(Relaxed),
        skipped as f64 / frames,
    );
}
