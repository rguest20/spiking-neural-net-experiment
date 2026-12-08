//! Does compact sensory retirement release memory, or only the reported live-node count?

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

mod common;

use common::plain_config;
use spikebrain_engine::brain::Brain;

struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::SeqCst);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::SeqCst);
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(new_size as isize - layout.size() as isize, Ordering::SeqCst);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn live() -> isize {
    LIVE.load(Ordering::SeqCst)
}

/// Grow `count` one-feature channels, let them fall idle, then retire them.
fn cycle(brain: &mut Brain, index: usize, count: usize) -> usize {
    for feature in 0..count {
        brain.sense(&[format!("c{index}:{feature}")], 0, true).unwrap();
    }
    brain.advance(60, true).unwrap();
    brain.sleep(true, 20, 0.65, 10_000).unwrap().unwrap().retired_channels
}

#[test]
fn repeated_retirement_and_regrowth_keeps_memory_bounded() {
    let mut brain = Brain::new(plain_config()).unwrap();
    cycle(&mut brain, 0, 40);
    let after_first = live();
    let mut retired = 0;
    for index in 1..=40 {
        retired += cycle(&mut brain, index, 40);
    }
    let after_many = live();
    let (neurons, _) = brain.network_size();
    eprintln!("live bytes after 1 cycle: {after_first}; after 41 cycles: {after_many}; growth: {}; \
               retired channels: {retired}; live neurons: {neurons}; id slots: {}",
              after_many - after_first, brain.lattice.nodes.len());
    assert_eq!(retired, 40 * 40);
    // Allow small amortised container slack, not growth proportional to retired cells.
    assert!(after_many - after_first < after_first / 10,
            "retired cells were not released: {after_first} -> {after_many} bytes");
}
