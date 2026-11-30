//! A store that reserved its growth appends that growth without allocating.
//!
//! This binary installs a counting allocator that counts only on a thread that
//! asked for it, so the test harness and other tests cannot add to the count.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cfglib::{Graph, NodeId, NodeOrder};

struct CountingAllocator;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn record() {
    if COUNTING.with(Cell::get) {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, old: Layout, new_size: usize) -> *mut u8 {
        record();
        unsafe { System.realloc(pointer, old, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

/// Allocation requests `operation` makes on this thread.
fn allocations_during<T>(operation: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.with(|count| count.set(0));
    COUNTING.with(|counting| counting.set(true));
    let result = operation();
    COUNTING.with(|counting| counting.set(false));
    (result, ALLOCATIONS.with(Cell::get))
}

/// A chain of `count` nodes, compacted into the base.
fn compacted_chain(count: u32) -> (Graph<u32, u32>, Vec<NodeId>) {
    let mut graph = Graph::new();
    let nodes: Vec<NodeId> = (0..count).map(|index| graph.add_node(index)).collect();
    for (index, pair) in (0..).zip(nodes.windows(2)) {
        graph.add_edge(pair[0], pair[1], index);
    }
    graph.compact(NodeOrder::Insertion);
    (graph, nodes)
}

/// Add `count` nodes to `graph`, each with an edge from a base node and one
/// to the node added before it, recording them in `added`.
fn grow(graph: &mut Graph<u32, u32>, base: &[NodeId], count: u32, added: &mut Vec<NodeId>) {
    for index in 0..count {
        let node = graph.add_node(1_000 + index);
        graph.add_edge(base[index as usize % base.len()], node, index);
        if let Some(&previous) = added.last() {
            graph.add_edge(node, previous, 1_000 + index);
        }
        added.push(node);
    }
}

#[test]
fn a_reserved_compacted_store_appends_without_allocating() {
    const ADDED: u32 = 300;
    let (mut graph, base) = compacted_chain(100);
    let mut unreserved = graph.clone();
    graph.reserve(ADDED as usize, 2 * ADDED as usize);

    let mut added = Vec::with_capacity(ADDED as usize);
    let ((), allocations) = allocations_during(|| grow(&mut graph, &base, ADDED, &mut added));
    assert_eq!(allocations, 0);
    assert_eq!(graph.node_count(), 100 + ADDED as usize);
    assert_eq!(graph.edge_count(), 99 + 2 * ADDED as usize - 1);
    assert_eq!(
        graph.predecessors(added[0]).collect::<Vec<_>>(),
        [base[0], added[1]]
    );

    // The same growth without the reservation grows the delta's arrays.
    added.clear();
    let ((), allocations) = allocations_during(|| grow(&mut unreserved, &base, ADDED, &mut added));
    assert!(allocations > 0);
    assert_eq!(unreserved, graph);
}

#[test]
fn a_reserved_store_with_a_delta_appends_without_allocating() {
    let (mut graph, base) = compacted_chain(50);
    // A delta that already holds edges, so its chains are materialized.
    let mut added = Vec::with_capacity(200);
    grow(&mut graph, &base, 70, &mut added);
    graph.reserve(130, 260);

    let ((), allocations) = allocations_during(|| grow(&mut graph, &base, 130, &mut added));
    assert_eq!(allocations, 0);
    assert_eq!(graph.node_count(), 250);
}

#[test]
fn reserving_nodes_alone_covers_node_appends() {
    let (mut graph, _) = compacted_chain(64);
    graph.reserve(200, 0);

    let (added, allocations) =
        allocations_during(|| (0..200).map(|index| graph.add_node(index)).count());
    assert_eq!(allocations, 0);
    assert_eq!(added, 200);
    assert!(
        !graph.is_compact(),
        "the appended nodes are in the delta until the next compaction"
    );
}

#[test]
fn reserving_changes_nothing_a_reader_sees() {
    let (mut graph, base) = compacted_chain(10);
    grow(&mut graph, &base, 5, &mut Vec::new());
    let before = graph.clone();
    graph.reserve(1_000, 1_000);
    assert_eq!(graph, before);

    let mut empty = Graph::<u8, u8>::new();
    empty.reserve(16, 64);
    assert_eq!(empty, Graph::with_capacity(16, 64));
    assert!(empty.is_empty());
}
