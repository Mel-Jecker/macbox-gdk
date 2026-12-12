use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use super::bridge;
use crate::descriptor::{DeferConfig, TestPlacedMetalHeap, create_cbv};
use crate::watch::{PAGE, is_read_only};

struct PoolMem {
    addr: usize,
}

impl PoolMem {
    fn new(pages: usize) -> Self {
        let addr = crate::watch::tests::pool(pages);
        crate::metal::memory::wrap(addr, pages * PAGE);
        Self { addr }
    }

    fn addr(&self) -> usize {
        self.addr
    }
}

impl Drop for PoolMem {
    fn drop(&mut self) {
        crate::metal::memory::unwrap(self.addr, 0);
        crate::watch::tests::free(self.addr);
    }
}

fn gpu_base(cbv_buf: &PoolMem) -> u64 {
    crate::metal::memory::translate(cbv_buf.addr() as u64, 256)
        .expect("wrapped CBV buffer")
        .gpu
}

/// Stage a CBV descriptor outside the heap and copy its 32 bytes into `slot_va`,
/// matching console titles that copy descriptors as raw bytes (`sync_heaps` path)
/// instead of calling `CreateConstantBufferView` directly on the shader-visible heap.
fn write_cbv(slot_va: u64, buf_va: u64, size: u32) {
    let mut staging = [0u8; 32];
    let desc = [buf_va as u32, (buf_va >> 32) as u32, size, 0];
    create_cbv(std::ptr::null(), &desc, staging.as_mut_ptr() as u64);
    // SAFETY: `staging` holds a valid 32-byte CBV record and `slot_va` is a valid heap slot.
    unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), slot_va as *mut u8, 32) };
}

#[test]
fn default_off_reguards_immediately_after_sync() {
    let Some(_m) = bridge("default_off_reguards_immediately_after_sync") else { return };
    let mem = PoolMem::new(2);
    let cbv = PoolMem::new(1);
    let base_gpu = gpu_base(&cbv);
    let p = mem.addr();
    let heap = TestPlacedMetalHeap::new(p as *mut u8, (2 * PAGE / 32) as u32).expect("placed Metal heap");
    let off = DeferConfig { enabled: false, max_submits: 64 };

    heap.sync(off, 1);
    assert!(is_read_only(p), "initial sync must guard page p");

    write_cbv(p as u64, cbv.addr() as u64 + 0x100, 256);
    assert!(!is_read_only(p), "write fault must open page p");
    heap.sync(off, 1);
    assert_eq!(heap.inspect(0).0, base_gpu + 0x100);
    assert!(is_read_only(p), "default OFF must re-guard page p immediately");
}

#[test]
fn deferred_mid_frame_writes_mirror_without_reguarding_while_sibling_stays_guarded() {
    let Some(_m) = bridge("deferred_mid_frame_writes_mirror_without_reguarding_while_sibling_stays_guarded") else {
        return;
    };
    let mem = PoolMem::new(2);
    let cbv = PoolMem::new(1);
    let base_gpu = gpu_base(&cbv);
    let p = mem.addr();
    let q = p + PAGE;
    let heap = TestPlacedMetalHeap::new(p as *mut u8, (2 * PAGE / 32) as u32).expect("placed Metal heap");
    let on = DeferConfig { enabled: true, max_submits: 64 };

    // Initial sync must guard both pages because track_heap starts unguarded.
    heap.sync(on, 1);
    assert!(is_read_only(p) && is_read_only(q), "initial sync guards all heap pages");

    // Submission 1 on frame 1: fault opens p; deferred sync keeps p writable and q guarded.
    write_cbv(p as u64, cbv.addr() as u64 + 0x100, 256);
    heap.sync(on, 1);
    assert_eq!(heap.inspect(0).0, base_gpu + 0x100);
    assert!(!is_read_only(p), "deferred sync must keep opened page p writable");
    assert!(is_read_only(q), "untouched sibling page q must remain guarded");

    // Submission 2 on frame 1: overwrite p directly without faulting; twin must mirror B.
    write_cbv(p as u64, cbv.addr() as u64 + 0x200, 512);
    assert_eq!(heap.inspect(0).0, base_gpu + 0x100, "byte copy must not mirror before sync_heaps");
    assert!(!is_read_only(p));
    heap.sync(on, 1);
    assert_eq!(heap.inspect(0).0, base_gpu + 0x200);
    assert!(!is_read_only(p), "p remains writable during same frame");
    assert!(is_read_only(q), "sibling q remains guarded");
}

#[test]
fn write_between_last_submission_and_frame_rollover_is_mirrored_and_reguarded() {
    let Some(_m) = bridge("write_between_last_submission_and_frame_rollover_is_mirrored_and_reguarded") else {
        return;
    };
    let mem = PoolMem::new(2);
    let cbv = PoolMem::new(1);
    let base_gpu = gpu_base(&cbv);
    let p = mem.addr();
    let heap = TestPlacedMetalHeap::new(p as *mut u8, (2 * PAGE / 32) as u32).expect("placed Metal heap");
    let on = DeferConfig { enabled: true, max_submits: 64 };

    heap.sync(on, 1);
    write_cbv(p as u64, cbv.addr() as u64 + 0x100, 256);
    heap.sync(on, 1);
    assert_eq!(heap.inspect(0).0, base_gpu + 0x100);
    assert!(!is_read_only(p));

    // Write B into open page p after frame 1's last submission, before frame 2 sync.
    write_cbv(p as u64, cbv.addr() as u64 + 0x200, 512);
    assert_eq!(heap.inspect(0).0, base_gpu + 0x100, "byte copy must not mirror before rollover sync");
    heap.sync(on, 2);
    assert_eq!(heap.inspect(0).0, base_gpu + 0x200, "rollover must mirror open-page write before clearing");
    assert!(is_read_only(p), "rollover must re-guard page p");

    // Subsequent write C on frame 2 must fault and mirror cleanly.
    write_cbv(p as u64, cbv.addr() as u64 + 0x300, 1024);
    heap.sync(on, 2);
    assert_eq!(heap.inspect(0).0, base_gpu + 0x300);
    assert!(!is_read_only(p));
}

#[test]
fn non_presenting_submission_cap_reguards_at_limit_and_zero() {
    let Some(_m) = bridge("non_presenting_submission_cap_reguards_at_limit_and_zero") else {
        return;
    };
    let mem = PoolMem::new(2);
    let cbv = PoolMem::new(1);
    let base_gpu = gpu_base(&cbv);
    let p = mem.addr();
    let heap = TestPlacedMetalHeap::new(p as *mut u8, (2 * PAGE / 32) as u32).expect("placed Metal heap");
    let cap2 = DeferConfig { enabled: true, max_submits: 2 };

    heap.sync(cap2, 1);
    assert!(is_read_only(p));

    write_cbv(p as u64, cbv.addr() as u64 + 0x100, 256);
    heap.sync(cap2, 1);
    assert!(!is_read_only(p), "deferred submit 1 of 2 stays open");

    write_cbv(p as u64, cbv.addr() as u64 + 0x200, 256);
    heap.sync(cap2, 1);
    assert!(!is_read_only(p), "deferred submit 2 of 2 stays open");

    write_cbv(p as u64, cbv.addr() as u64 + 0x300, 256);
    heap.sync(cap2, 1);
    assert_eq!(heap.inspect(0).0, base_gpu + 0x300);
    assert!(is_read_only(p), "reaching max_submits=2 must re-guard");

    // Zero cap must re-guard on every dirty sync even within the same frame.
    let mem0 = PoolMem::new(2);
    let p0 = mem0.addr();
    let heap0 = TestPlacedMetalHeap::new(p0 as *mut u8, (2 * PAGE / 32) as u32).expect("placed Metal heap 0");
    let cap0 = DeferConfig { enabled: true, max_submits: 0 };
    heap0.sync(cap0, 1);
    write_cbv(p0 as u64, cbv.addr() as u64 + 0x400, 256);
    heap0.sync(cap0, 1);
    assert_eq!(heap0.inspect(0).0, base_gpu + 0x400);
    assert!(is_read_only(p0), "max_submits=0 must re-guard immediately");
}

#[test]
fn concurrent_rollover_and_mid_frame_sync_never_drops_published_writes() {
    let Some(_m) = bridge("concurrent_rollover_and_mid_frame_sync_never_drops_published_writes") else {
        return;
    };
    let mem = PoolMem::new(2);
    let cbv = PoolMem::new(1);
    let base_gpu = gpu_base(&cbv);
    let p = mem.addr();
    let heap = Arc::new(TestPlacedMetalHeap::new(p as *mut u8, (2 * PAGE / 32) as u32).expect("placed Metal heap"));
    let defer = DeferConfig { enabled: true, max_submits: 8 };
    heap.sync(defer, 1);

    struct StopOnDrop {
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }
    impl Drop for StopOnDrop {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    let stop = Arc::new(AtomicBool::new(false));
    let frame = Arc::new(AtomicU64::new(1));
    let racer_heap = Arc::clone(&heap);
    let racer_stop = Arc::clone(&stop);
    let racer_frame = Arc::clone(&frame);
    let mut racer = StopOnDrop {
        stop: Arc::clone(&stop),
        handle: Some(std::thread::spawn(move || {
            while !racer_stop.load(Ordering::Relaxed) {
                let f = racer_frame.load(Ordering::Relaxed);
                racer_heap.sync(defer, f);
                std::thread::yield_now();
            }
        })),
    };

    for iter in 1u64..=120 {
        let cur_frame = 1 + (iter / 4);
        frame.store(cur_frame, Ordering::Relaxed);
        let offset = (iter * 16) % 0x800;
        let expected = base_gpu + offset;
        write_cbv(p as u64, cbv.addr() as u64 + offset, 256);
        heap.sync(defer, cur_frame);
        let got = heap.inspect(0).0;
        assert_eq!(got, expected, "iter {iter}: concurrent rollover/sync missed published descriptor");
    }

    stop.store(true, Ordering::Relaxed);
    racer.handle.take().expect("racer handle").join().expect("racer thread");
}

#[test]
fn unix_watch_pending_fault_drains_in_take_deferred() {
    let Some(_m) = bridge("unix_watch_pending_fault_drains_in_take_deferred") else {
        return;
    };
    let mem = PoolMem::new(2);
    let cbv = PoolMem::new(1);
    let p = mem.addr();
    let heap = TestPlacedMetalHeap::new(p as *mut u8, (2 * PAGE / 32) as u32).expect("placed Metal heap");
    let defer = DeferConfig { enabled: true, max_submits: 64 };
    heap.sync(defer, 1);
    assert!(is_read_only(p));

    // Write directly so Unix SIGSEGV handler (or VEH) opens p; call take_deferred
    // directly without calling clean() first.
    write_cbv(p as u64, cbv.addr() as u64 + 0x500, 256);
    let runs = heap.take_deferred(p, p + 2 * PAGE);
    assert!(
        runs.iter().any(|&(a, b)| a <= p && p < b),
        "take_deferred must drain pending opens and include faulted page p: runs={runs:?}"
    );
    assert!(!is_read_only(p), "take_deferred must leave faulted page p writable");
}

#[test]
fn synthetic_ten_submission_loop_cuts_mid_frame_reguards() {
    let Some(_m) = bridge("synthetic_ten_submission_loop_cuts_mid_frame_reguards") else {
        return;
    };
    let cbv = PoolMem::new(1);
    let base_gpu = gpu_base(&cbv);
    let run_loop = |defer: DeferConfig| -> (u32, u32) {
        let mem = PoolMem::new(2);
        let p = mem.addr();
        let heap = TestPlacedMetalHeap::new(p as *mut u8, (2 * PAGE / 32) as u32).expect("placed Metal heap");
        heap.sync(defer, 1);
        assert!(is_read_only(p));
        let mut mid_frame_reguards = 0u32;
        for i in 1u64..=10 {
            let offset = i * 16;
            write_cbv(p as u64, cbv.addr() as u64 + offset, 256);
            heap.sync(defer, 1);
            assert_eq!(heap.inspect(0).0, base_gpu + offset);
            if is_read_only(p) {
                mid_frame_reguards += 1;
            }
        }
        write_cbv(p as u64, cbv.addr() as u64 + 0x400, 256);
        heap.sync(defer, 2);
        assert_eq!(heap.inspect(0).0, base_gpu + 0x400);
        let rollover_reguard = u32::from(is_read_only(p));
        (mid_frame_reguards, rollover_reguard)
    };

    let (off_mid, off_roll) = run_loop(DeferConfig { enabled: false, max_submits: 64 });
    let (on_mid, on_roll) = run_loop(DeferConfig { enabled: true, max_submits: 64 });
    println!(
        "heap_defer_guard synthetic 10-submit loop: defer=0 mid_frame_reguards={off_mid} rollover_reguard={off_roll}; defer=1 mid_frame_reguards={on_mid} rollover_reguard={on_roll}"
    );
    assert_eq!(off_mid, 10);
    assert_eq!(on_mid, 0);
    assert_eq!(on_roll, 1);
}
