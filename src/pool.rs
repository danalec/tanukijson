// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-dependency persistent CAS work-stealing thread pool and bounded thread-local scratch pools.

#[cfg(feature = "std")]
mod imp {
    use crate::index_parser::ParserScratch;
    #[cfg(not(target_family = "wasm"))]
    use alloc::format;
    use alloc::vec::Vec;
    #[cfg(not(target_family = "wasm"))]
    use core::any::Any;
    use core::cell::{Cell, RefCell, UnsafeCell};
    use core::fmt;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::OnceLock;

    #[cfg(not(target_family = "wasm"))]
    use alloc::boxed::Box;
    #[cfg(not(target_family = "wasm"))]
    use alloc::sync::Arc;
    #[cfg(not(target_family = "wasm"))]
    use core::sync::atomic::{AtomicPtr, AtomicU64};
    #[cfg(not(target_family = "wasm"))]
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    #[cfg(not(target_family = "wasm"))]
    use std::sync::{Condvar, Mutex};
    #[cfg(not(target_family = "wasm"))]
    use std::thread::{self, JoinHandle};

    #[cfg(not(target_family = "wasm"))]
    const MAX_WORKERS: usize = 64;
    #[cfg(not(target_family = "wasm"))]
    const SPIN_CYCLES: usize = 256;
    const MAX_TLS_BYTES: usize = 4 * 1024 * 1024;

    static DEFAULT_THREADS: AtomicUsize = AtomicUsize::new(0);
    static GLOBAL_POOL: OnceLock<WorkerPool> = OnceLock::new();

    thread_local! {
        static IN_WORKER: Cell<bool> = const { Cell::new(false) };
        static TLS_SCRATCH: RefCell<ParserScratch> = RefCell::new(ParserScratch::new());
        #[cfg(feature = "venturi")]
        static TLS_BATCH: RefCell<crate::venturi::ColumnBatch> =
            RefCell::new(crate::venturi::ColumnBatch::empty());
    }

    #[cfg(not(target_family = "wasm"))]
    #[repr(align(64))]
    #[derive(Debug)]
    struct CachePaddedRange(AtomicU64);

    #[cfg(not(target_family = "wasm"))]
    impl CachePaddedRange {
        const fn new() -> Self {
            Self(AtomicU64::new(0))
        }

        #[inline]
        fn store_range(&self, start: u32, end: u32) {
            let packed = ((end as u64) << 32) | (start as u64);
            self.0.store(packed, Ordering::Release);
        }

        #[inline]
        fn pop_front(&self) -> Option<usize> {
            let mut cur = self.0.load(Ordering::Acquire);
            loop {
                let start = cur as u32;
                let end = (cur >> 32) as u32;
                if start >= end {
                    return None;
                }
                let next = ((end as u64) << 32) | ((start + 1) as u64);
                match self
                    .0
                    .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                {
                    Ok(_) => return Some(start as usize),
                    Err(v) => cur = v,
                }
            }
        }

        #[inline]
        fn steal_back(&self) -> Option<(u32, u32)> {
            let mut cur = self.0.load(Ordering::Acquire);
            loop {
                let start = cur as u32;
                let end = (cur >> 32) as u32;
                let rem = end.saturating_sub(start);
                if rem == 0 {
                    return None;
                }
                let take = (rem / 2).max(1);
                let mid = end - take;
                let next = ((mid as u64) << 32) | (start as u64);
                match self
                    .0
                    .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                {
                    Ok(_) => return Some((mid, end)),
                    Err(v) => cur = v,
                }
            }
        }
    }

    #[cfg(not(target_family = "wasm"))]
    struct SharedJob {
        queues: [CachePaddedRange; MAX_WORKERS],
        /// Packed `(epoch << 8) | active_workers` so workers observe epoch + participant count atomically.
        epoch_active: AtomicU64,
        done_workers: AtomicUsize,
        sleeping: AtomicUsize,
        func: AtomicPtr<()>,
        env: AtomicPtr<()>,
        panic: Mutex<Option<Box<dyn Any + Send>>>,
        park_lock: Mutex<()>,
        park_cv: Condvar,
        shutdown: std::sync::atomic::AtomicBool,
    }

    #[cfg(not(target_family = "wasm"))]
    #[inline(always)]
    fn unpack_epoch_active(packed: u64) -> (u64, usize) {
        (packed >> 8, (packed & 0xFF) as usize)
    }

    #[cfg(not(target_family = "wasm"))]
    // SAFETY: `SharedJob` synchronizes all mutable fields via atomics (`epoch_active`, `queues`, `done_workers`)
    // and mutexes (`panic`, `park_lock`). `func` and `env` only dereference `Sync` closures during an
    // active scoped dispatch guarded by `JoinGuard`.
    unsafe impl Sync for SharedJob {}

    #[cfg(not(target_family = "wasm"))]
    impl SharedJob {
        fn new() -> Self {
            Self {
                queues: std::array::from_fn(|_| CachePaddedRange::new()),
                epoch_active: AtomicU64::new(0),
                done_workers: AtomicUsize::new(0),
                sleeping: AtomicUsize::new(0),
                func: AtomicPtr::new(std::ptr::null_mut()),
                env: AtomicPtr::new(std::ptr::null_mut()),
                panic: Mutex::new(None),
                park_lock: Mutex::new(()),
                park_cv: Condvar::new(),
                shutdown: std::sync::atomic::AtomicBool::new(false),
            }
        }

        fn record_panic(&self, p: Box<dyn Any + Send>) {
            if let Ok(mut g) = self.panic.lock()
                && g.is_none()
            {
                *g = Some(p);
            }
        }
    }

    /// Persistent lock-free work-stealing thread pool using OS threads with zero external crates.
    pub struct WorkerPool {
        n_workers: usize,
        #[cfg(not(target_family = "wasm"))]
        dispatch_lock: Mutex<()>,
        #[cfg(not(target_family = "wasm"))]
        shared: Arc<SharedJob>,
        #[cfg(not(target_family = "wasm"))]
        _threads: Vec<JoinHandle<()>>,
    }

    impl fmt::Debug for WorkerPool {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("WorkerPool")
                .field("n_workers", &self.n_workers)
                .finish_non_exhaustive()
        }
    }

    #[cfg(not(target_family = "wasm"))]
    unsafe fn run_worker_range(job: &SharedJob, worker_id: usize, active_n: usize) {
        // SAFETY: Caller guarantees `job.func` & `job.env` stay alive for the entire scoped dispatch.
        let raw_fn = job.func.load(Ordering::Acquire);
        let raw_env = job.env.load(Ordering::Acquire);
        if raw_fn.is_null() {
            return;
        }
        let trampoline: unsafe fn(*const (), usize, usize) = unsafe { std::mem::transmute(raw_fn) };
        let env = raw_env.cast_const();

        loop {
            while let Some(task_idx) = job.queues[worker_id].pop_front() {
                unsafe { trampoline(env, worker_id, task_idx) };
            }
            let mut stole = false;
            for off in 1..active_n {
                let peer = (worker_id + off) % active_n;
                if let Some((mid, end)) = job.queues[peer].steal_back() {
                    let first = mid as usize;
                    if mid + 1 < end {
                        job.queues[worker_id].store_range(mid + 1, end);
                    }
                    unsafe { trampoline(env, worker_id, first) };
                    stole = true;
                    break;
                }
            }
            if !stole {
                break;
            }
        }
    }

    #[cfg(not(target_family = "wasm"))]
    struct InWorkerReset;
    #[cfg(not(target_family = "wasm"))]
    impl Drop for InWorkerReset {
        fn drop(&mut self) {
            IN_WORKER.set(false);
        }
    }

    #[cfg(not(target_family = "wasm"))]
    struct JoinGuard<'a> {
        shared: &'a SharedJob,
        expected_workers: usize,
    }

    #[cfg(not(target_family = "wasm"))]
    impl Drop for JoinGuard<'_> {
        fn drop(&mut self) {
            while self.shared.done_workers.load(Ordering::Acquire) < self.expected_workers {
                std::hint::spin_loop();
            }
            self.shared
                .func
                .store(std::ptr::null_mut(), Ordering::Release);
            self.shared
                .env
                .store(std::ptr::null_mut(), Ordering::Release);
        }
    }

    impl WorkerPool {
        fn new() -> Self {
            #[cfg(target_family = "wasm")]
            {
                Self { n_workers: 1 }
            }
            #[cfg(not(target_family = "wasm"))]
            {
                let n_workers = thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(4)
                    .clamp(1, MAX_WORKERS);
                let shared = Arc::new(SharedJob::new());
                let mut threads = Vec::with_capacity(n_workers.saturating_sub(1));
                for _ in 1..n_workers {
                    let wid = threads.len() + 1;
                    let sj = Arc::clone(&shared);
                    let h =
                        thread::Builder::new()
                            .name(format!("tanuki-w{wid}"))
                            .spawn(move || {
                                let mut seen_epoch = 0u64;
                                loop {
                                    let (mut cur_epoch, mut active) = unpack_epoch_active(
                                        sj.epoch_active.load(Ordering::Acquire),
                                    );
                                    if cur_epoch == seen_epoch {
                                        for _ in 0..SPIN_CYCLES {
                                            if sj.shutdown.load(Ordering::Acquire) {
                                                return;
                                            }
                                            (cur_epoch, active) = unpack_epoch_active(
                                                sj.epoch_active.load(Ordering::Acquire),
                                            );
                                            if cur_epoch != seen_epoch {
                                                break;
                                            }
                                            std::hint::spin_loop();
                                        }
                                    }
                                    if cur_epoch == seen_epoch {
                                        if let Ok(mut g) = sj.park_lock.lock() {
                                            sj.sleeping.fetch_add(1, Ordering::SeqCst);
                                            loop {
                                                (cur_epoch, active) = unpack_epoch_active(
                                                    sj.epoch_active.load(Ordering::SeqCst),
                                                );
                                                if cur_epoch != seen_epoch
                                                    || sj.shutdown.load(Ordering::Acquire)
                                                {
                                                    break;
                                                }
                                                g = match sj.park_cv.wait(g) {
                                                    Ok(next) => next,
                                                    Err(p) => p.into_inner(),
                                                };
                                            }
                                            sj.sleeping.fetch_sub(1, Ordering::SeqCst);
                                        }
                                        if sj.shutdown.load(Ordering::Acquire) {
                                            return;
                                        }
                                    }
                                    if cur_epoch == seen_epoch {
                                        continue;
                                    }
                                    seen_epoch = cur_epoch;
                                    if wid < active {
                                        IN_WORKER.set(true);
                                        let _reset = InWorkerReset;
                                        if let Err(err) =
                                            catch_unwind(AssertUnwindSafe(|| unsafe {
                                                run_worker_range(&sj, wid, active)
                                            }))
                                        {
                                            sj.record_panic(err);
                                        }
                                        sj.done_workers.fetch_add(1, Ordering::Release);
                                    }
                                }
                            });
                    match h {
                        Ok(handle) => threads.push(handle),
                        Err(_) => break,
                    }
                }
                Self {
                    n_workers: threads.len() + 1,
                    dispatch_lock: Mutex::new(()),
                    shared,
                    _threads: threads,
                }
            }
        }

        /// Execute `total_tasks` indexed items across active worker threads, invoking `f(worker_idx, task_idx)`.
        /// Falls back inline cleanly when called recursively from inside a worker or while another
        /// external thread owns the pool.
        pub fn scope_units<F>(&self, total_tasks: usize, min_par_tasks: usize, f: &F)
        where
            F: Fn(usize, usize) + Sync,
        {
            if total_tasks == 0 {
                return;
            }
            let max_threads = effective_threads_for(self.n_workers);
            #[cfg(target_family = "wasm")]
            {
                let _ = (min_par_tasks, max_threads);
                for t in 0..total_tasks {
                    f(0, t);
                }
            }
            #[cfg(not(target_family = "wasm"))]
            {
                let active = max_threads.min(total_tasks);
                if active <= 1 || total_tasks < min_par_tasks.max(2) || IN_WORKER.get() {
                    for t in 0..total_tasks {
                        f(0, t);
                    }
                    return;
                }
                let Ok(_dispatch_guard) = self.dispatch_lock.try_lock() else {
                    for t in 0..total_tasks {
                        f(0, t);
                    }
                    return;
                };

                unsafe fn call_trampoline<F: Fn(usize, usize) + Sync>(
                    env: *const (),
                    wid: usize,
                    tid: usize,
                ) {
                    let f = unsafe { &*env.cast::<F>() };
                    f(wid, tid);
                }

                assert!(
                    total_tasks <= u32::MAX as usize,
                    "total_tasks exceeds u32::MAX"
                );
                let base = total_tasks / active;
                let rem = total_tasks % active;
                let mut offset = 0usize;
                for (wid, queue) in self.shared.queues.iter().enumerate().take(active) {
                    let count = base + usize::from(wid < rem);
                    let end = offset + count;
                    queue.store_range(offset as u32, end as u32);
                    offset = end;
                }
                self.shared.done_workers.store(0, Ordering::Release);
                self.shared
                    .func
                    .store(call_trampoline::<F> as *mut (), Ordering::Release);
                self.shared
                    .env
                    .store((f as *const F).cast::<()>() as *mut (), Ordering::Release);
                let next_epoch =
                    unpack_epoch_active(self.shared.epoch_active.load(Ordering::Relaxed))
                        .0
                        .wrapping_add(1);
                self.shared
                    .epoch_active
                    .store((next_epoch << 8) | (active as u64), Ordering::SeqCst);
                if self.shared.sleeping.load(Ordering::SeqCst) > 0
                    && let Ok(_pg) = self.shared.park_lock.lock()
                {
                    self.shared.park_cv.notify_all();
                }

                // Declare `_join_guard` strictly after `_dispatch_guard` so all peers join before lock drop.
                let join_guard = JoinGuard {
                    shared: &self.shared,
                    expected_workers: active - 1,
                };
                {
                    IN_WORKER.set(true);
                    let _reset = InWorkerReset;
                    if let Err(err) = catch_unwind(AssertUnwindSafe(|| unsafe {
                        run_worker_range(&self.shared, 0, active)
                    })) {
                        self.shared.record_panic(err);
                    }
                }
                drop(join_guard);
                let captured = self.shared.panic.lock().ok().and_then(|mut g| g.take());
                drop(_dispatch_guard);
                if let Some(p) = captured {
                    resume_unwind(p);
                }
            }
        }

        /// Execute `0..total` tasks in parallel with per-worker scratch `S`, preserving `0..total` output order.
        #[allow(dead_code)]
        pub fn par_map_indexed<T, S, F>(&self, total: usize, min_par_tasks: usize, f: &F) -> Vec<T>
        where
            T: Send,
            S: Default + Send,
            F: Fn(usize, &mut S) -> T + Sync,
        {
            struct SyncSlots<T>(Vec<UnsafeCell<Option<T>>>);
            // SAFETY: task `idx` writes exclusively to `slots.0[idx]`; workers never touch overlapping slots.
            unsafe impl<T: Send> Sync for SyncSlots<T> {}

            let slots: SyncSlots<T> =
                SyncSlots((0..total).map(|_| UnsafeCell::new(None)).collect());
            let active = effective_threads_for(self.n_workers).min(total.max(1));
            if active <= 1 || total < min_par_tasks.max(2) || IN_WORKER.get() {
                let mut scratch = S::default();
                for (idx, slot) in slots.0.iter().enumerate() {
                    // SAFETY: single-threaded sequential write to unique slot `idx`.
                    unsafe { *slot.get() = Some(f(idx, &mut scratch)) };
                }
            } else {
                #[repr(align(64))]
                struct CachePaddedCell<S>(RefCell<S>);
                struct WorkerStates<S>(Vec<CachePaddedCell<S>>);
                // SAFETY: each worker `wid` strictly indexes only `states.0[wid]`, and `S: Send` permits
                // transferring ownership of `states` across threads while scoped.
                unsafe impl<S: Send> Sync for WorkerStates<S> {}

                let states = WorkerStates(
                    (0..self.n_workers)
                        .map(|_| CachePaddedCell(RefCell::new(S::default())))
                        .collect(),
                );
                let (slots_ref, states_ref) = (&slots, &states);
                self.scope_units(total, min_par_tasks, &|wid, tid| {
                    let mut st = states_ref.0[wid].0.borrow_mut();
                    let val = f(tid, &mut st);
                    // SAFETY: `tid` is uniquely popped/stolen once per item across `scope_units`.
                    unsafe { *slots_ref.0[tid].get() = Some(val) };
                });
            }
            slots
                .0
                .into_iter()
                .map(|c| c.into_inner().expect("parallel task slot populated"))
                .collect()
        }
    }

    /// Access the process-wide persistent [`WorkerPool`].
    #[inline]
    pub fn global_pool() -> &'static WorkerPool {
        GLOBAL_POOL.get_or_init(WorkerPool::new)
    }

    /// Override global thread count (`0` = automatic `available_parallelism()`, nonzero clamped to `1..=max_workers`).
    #[inline]
    pub fn set_global_threads(n: usize) {
        DEFAULT_THREADS.store(n, Ordering::Relaxed);
    }

    #[inline]
    fn effective_threads_for(pool_workers: usize) -> usize {
        #[cfg(target_family = "wasm")]
        {
            let _ = pool_workers;
            1
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let v = DEFAULT_THREADS.load(Ordering::Relaxed);
            if v == 0 {
                pool_workers
            } else {
                v.clamp(1, pool_workers)
            }
        }
    }

    /// Current active thread target respected by [`WorkerPool`] calls.
    #[inline]
    pub fn effective_threads() -> usize {
        effective_threads_for(global_pool().n_workers)
    }

    /// Borrow a thread-local reusable [`ParserScratch`], shrinking oversized allocations (`> 4 MiB`) on exit.
    pub(crate) fn with_tls_scratch<R>(f: impl FnOnce(&mut ParserScratch) -> R) -> R {
        TLS_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                let res = f(&mut guard);
                let approx = guard.index.tokens.capacity() * 4
                    + guard.index.bs_block_bits.capacity() * 8
                    + guard.tape.words.capacity() * 8
                    + guard.tape.string_buf.capacity();
                if approx > MAX_TLS_BYTES {
                    *guard = ParserScratch::new();
                }
                res
            } else {
                let mut tmp = ParserScratch::new();
                f(&mut tmp)
            }
        })
    }

    /// Borrow a thread-local reusable [`crate::venturi::ColumnBatch`] reconfigured for `(plan, cap)`.
    #[cfg(feature = "venturi")]
    #[allow(dead_code)]
    pub(crate) fn with_tls_batch<R>(
        plan: &crate::venturi::ProjectionPlan,
        cap: usize,
        f: impl FnOnce(&mut crate::venturi::ColumnBatch) -> R,
    ) -> R {
        TLS_BATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                guard.reconfigure(plan, cap);
                let res = f(&mut guard);
                let approx = guard.approx_cap_bytes();
                guard.clear();
                if approx > MAX_TLS_BYTES {
                    *guard = crate::venturi::ColumnBatch::empty();
                }
                res
            } else {
                let mut tmp = crate::venturi::ColumnBatch::with_capacity(plan, cap);
                tmp.reconfigure(plan, cap);
                f(&mut tmp)
            }
        })
    }

    /// Free all thread-local scratch buffers on the current thread (useful for allocator benchmarks).
    pub fn clear_tls_pools() {
        TLS_SCRATCH.with(|c| {
            if let Ok(mut g) = c.try_borrow_mut() {
                *g = ParserScratch::new();
            }
        });
        #[cfg(feature = "venturi")]
        TLS_BATCH.with(|c| {
            if let Ok(mut g) = c.try_borrow_mut() {
                *g = crate::venturi::ColumnBatch::empty();
            }
        });
    }
}

#[cfg(all(feature = "std", feature = "venturi"))]
pub(crate) use imp::with_tls_batch;
#[cfg(feature = "std")]
pub(crate) use imp::with_tls_scratch;
#[cfg(feature = "std")]
pub use imp::{WorkerPool, clear_tls_pools, effective_threads, global_pool, set_global_threads};

#[cfg(not(feature = "std"))]
mod imp_nostd {
    use crate::index_parser::ParserScratch;
    use alloc::vec::Vec;
    use core::fmt;

    /// Single-threaded `no_std` fallback [`WorkerPool`].
    pub struct WorkerPool {
        n_workers: usize,
    }

    impl fmt::Debug for WorkerPool {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("WorkerPool")
                .field("n_workers", &self.n_workers)
                .finish_non_exhaustive()
        }
    }

    impl WorkerPool {
        pub fn scope_units<F>(&self, total_tasks: usize, _min_par_tasks: usize, f: &F)
        where
            F: Fn(usize, usize) + Sync,
        {
            for t in 0..total_tasks {
                f(0, t);
            }
        }

        pub fn par_map_indexed<T, S, F>(&self, total: usize, _min_par_tasks: usize, f: &F) -> Vec<T>
        where
            T: Send,
            S: Default + Send,
            F: Fn(usize, &mut S) -> T + Sync,
        {
            let mut scratch = S::default();
            (0..total).map(|idx| f(idx, &mut scratch)).collect()
        }
    }

    static GLOBAL_POOL: WorkerPool = WorkerPool { n_workers: 1 };

    #[inline]
    pub fn global_pool() -> &'static WorkerPool {
        &GLOBAL_POOL
    }

    #[inline]
    pub fn set_global_threads(_n: usize) {}

    #[inline]
    pub fn effective_threads() -> usize {
        1
    }

    #[inline]
    pub(crate) fn with_tls_scratch<R>(f: impl FnOnce(&mut ParserScratch) -> R) -> R {
        let mut tmp = ParserScratch::new();
        f(&mut tmp)
    }

    #[inline]
    pub fn clear_tls_pools() {}
}

#[cfg(not(feature = "std"))]
pub(crate) use imp_nostd::with_tls_scratch;
#[cfg(not(feature = "std"))]
pub use imp_nostd::{
    WorkerPool, clear_tls_pools, effective_threads, global_pool, set_global_threads,
};
