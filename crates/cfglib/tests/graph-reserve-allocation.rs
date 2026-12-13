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
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

fn record(bytes: usize) {
    if COUNTING.with(Cell::get) {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        BYTES.with(|total| total.set(total.get() + bytes));
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, old: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        unsafe { System.realloc(pointer, old, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

/// Allocation requests `operation` makes on this thread.
fn allocations_during<T>(operation: impl FnOnce() -> T) -> (T, usize) {
    let (result, allocations, _) = requests_during(operation);
    (result, allocations)
}

/// Allocation requests `operation` makes on this thread, and the bytes they
/// ask for.
fn requests_during<T>(operation: impl FnOnce() -> T) -> (T, usize, usize) {
    ALLOCATIONS.with(|count| count.set(0));
    BYTES.with(|total| total.set(0));
    COUNTING.with(|counting| counting.set(true));
    let result = operation();
    COUNTING.with(|counting| counting.set(false));
    (result, ALLOCATIONS.with(Cell::get), BYTES.with(Cell::get))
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
fn reserving_nodes_alone_adds_no_per_node_state_for_the_base() {
    // The delta chains keep one slot per node of the whole store once the
    // delta holds an edge. A reservation of nodes alone on a compacted store
    // must not size them, so its cost follows the reserved nodes, not the
    // ten thousand nodes of the base.
    const BASE: u32 = 10_000;
    let (mut graph, _) = compacted_chain(BASE);
    let ((), _, bytes) = requests_during(|| graph.reserve(16, 0));
    assert!(
        bytes < BASE as usize,
        "reserving 16 nodes asked for {bytes} bytes on a {BASE}-node base"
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

#[test]
fn compacting_a_fresh_exact_capacity_store_allocates_only_the_csr_arrays() {
    const NODES: usize = 256;
    const EDGES: usize = 512;

    let mut graph = Graph::<u32, u32>::with_capacity(NODES, EDGES);
    let nodes: Vec<NodeId> = (0..NODES)
        .map(|index| graph.add_node(u32::try_from(index).expect("small test index")))
        .collect();
    for edge in 0..EDGES {
        let source = nodes[edge % NODES];
        let target = nodes[(edge * 7 + 1) % NODES];
        graph.add_edge(
            source,
            target,
            u32::try_from(edge).expect("small test index"),
        );
    }

    let (renumbering, allocations, bytes) = requests_during(|| graph.compact(NodeOrder::Insertion));
    let expected_csr_bytes = 2 * ((NODES + 1) * size_of::<u32>() + EDGES * size_of::<u32>());
    assert!(renumbering.is_identity());
    assert!(graph.is_compact());
    assert_eq!(
        allocations, 4,
        "only out_offsets, out_edges, in_offsets, and in_edges should allocate"
    );
    assert_eq!(bytes, expected_csr_bytes);

    // A second insertion-order compaction on the already-compacted store
    // allocates nothing.
    let (second, allocations, bytes) = requests_during(|| graph.compact(NodeOrder::Insertion));
    assert!(second.is_identity());
    assert_eq!(allocations, 0);
    assert_eq!(bytes, 0);
}
