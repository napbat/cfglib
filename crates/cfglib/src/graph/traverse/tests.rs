use super::*;
use crate::graph::scc::{SccDecomposition, SccNumbering};
use crate::graph::store::{Graph, NodeId};
use crate::graph::view::Induced;
use crate::test_util::rng::Rng;
use alloc::collections::BTreeSet;
use alloc::vec;

/// The neighbors of `node` along `direction`, for the oracles below.
fn neighbors(graph: &Graph<(), ()>, node: NodeId, direction: Direction) -> Vec<NodeId> {
    match direction {
        Direction::Forward => GraphView::successors(graph, node).collect(),
        Direction::Backward => GraphView::predecessors(graph, node).collect(),
    }
}

/// Recursive depth-first search: the definition the walks must reproduce.
fn recursive_orders(
    graph: &Graph<(), ()>,
    node: NodeId,
    direction: Direction,
    seen: &mut [bool],
    orders: &mut (Vec<NodeId>, Vec<NodeId>),
) {
    seen[node.index()] = true;
    orders.0.push(node);
    for next in neighbors(graph, node, direction) {
        if !seen[next.index()] {
            recursive_orders(graph, next, direction, seen, orders);
        }
    }
    orders.1.push(node);
}

/// Breadth-first search over a plain queue.
fn queue_order(graph: &Graph<(), ()>, start: NodeId, direction: Direction) -> Vec<NodeId> {
    let mut seen = vec![false; graph.node_bound()];
    let mut queue = alloc::collections::VecDeque::from([start]);
    let mut order = Vec::new();
    seen[start.index()] = true;
    while let Some(node) = queue.pop_front() {
        order.push(node);
        for next in neighbors(graph, node, direction) {
            if !core::mem::replace(&mut seen[next.index()], true) {
                queue.push_back(next);
            }
        }
    }
    order
}

#[test]
fn the_walks_match_their_definitions_on_random_multigraphs() {
    let mut rng = Rng::new(97);
    for _ in 0..200 {
        let graph = random_graph(&mut rng);
        for start in graph.node_ids() {
            for direction in [Direction::Forward, Direction::Backward] {
                let mut orders = (Vec::new(), Vec::new());
                let mut seen = vec![false; graph.node_bound()];
                recursive_orders(&graph, start, direction, &mut seen, &mut orders);
                assert_eq!(depth_first_preorder(&graph, start, direction), orders.0);
                assert_eq!(depth_first_postorder(&graph, start, direction), orders.1);
                assert_eq!(
                    breadth_first(&graph, start, direction),
                    queue_order(&graph, start, direction)
                );
                let reached = reachable(&graph, [start], direction);
                assert!(
                    graph
                        .node_ids()
                        .all(|node| reached[node.index()] == seen[node.index()])
                );
            }
        }
    }
}
#[test]
fn directed_graph_can_be_walked_in_both_directions() {
    let mut graph = Graph::<&str, ()>::new();
    let first = graph.add_node("first");
    let second = graph.add_node("second");
    let third = graph.add_node("third");
    graph.add_edge(first, second, ());
    graph.add_edge(second, third, ());

    assert_eq!(
        breadth_first(&graph, first, Direction::Forward),
        vec![first, second, third]
    );
    assert_eq!(
        breadth_first(&graph, third, Direction::Backward),
        vec![third, second, first]
    );
}

/// `a -> b -> c` with a `c -> b` back edge, plus a disconnected `d`.
fn reach_fixture() -> (Graph<(), ()>, [NodeId; 4]) {
    let mut graph = Graph::<(), ()>::new();
    let a = graph.add_node(());
    let b = graph.add_node(());
    let c = graph.add_node(());
    let d = graph.add_node(());
    graph.add_edge(a, b, ());
    graph.add_edge(b, c, ());
    graph.add_edge(c, b, ());
    (graph, [a, b, c, d])
}

#[test]
fn reachable_from_no_seeds_marks_nothing() {
    let (graph, _) = reach_fixture();
    assert_eq!(reachable(&graph, [], Direction::Forward), vec![false; 4]);

    // An empty graph yields an empty table rather than panicking.
    let empty = Graph::<(), ()>::new();
    assert_eq!(reachable(&empty, [], Direction::Forward), [] as [bool; 0]);
}

#[test]
fn reachable_unions_multiple_sources_and_terminates_on_cycles() {
    let (graph, [a, _, c, d]) = reach_fixture();
    // The b <-> c cycle terminates; d stays unreached.
    assert_eq!(
        reachable(&graph, [a], Direction::Forward),
        vec![true, true, true, false]
    );
    // A second seed unions in, and duplicate seeds change nothing.
    assert_eq!(
        reachable(&graph, [a, d, a, d], Direction::Forward),
        vec![true; 4]
    );
    // Order-insensitive: the answer is a set.
    assert_eq!(
        reachable(&graph, [d, c], Direction::Forward),
        reachable(&graph, [c, d], Direction::Forward)
    );
    assert_eq!(
        reachable(&graph, [c], Direction::Forward),
        vec![false, true, true, false]
    );
}

#[test]
fn reachable_walks_predecessors_in_the_incoming_direction() {
    let (graph, [a, _, c, _]) = reach_fixture();
    assert_eq!(
        reachable(&graph, [c], Direction::Backward),
        vec![true, true, true, false]
    );
    assert_eq!(
        reachable(&graph, [a], Direction::Backward),
        vec![true, false, false, false]
    );
}

#[test]
fn reachable_handles_self_loops() {
    let mut graph = Graph::<(), ()>::new();
    let only = graph.add_node(());
    let other = graph.add_node(());
    graph.add_edge(only, only, ());
    assert_eq!(
        reachable(&graph, [only], Direction::Forward),
        vec![true, false]
    );
    // A self-loop is not a reason to be reachable from elsewhere.
    assert_eq!(
        reachable(&graph, [other], Direction::Forward),
        vec![false, true]
    );
}

#[test]
fn reachable_in_gives_the_answer_of_reachable_over_reused_buffers() {
    let (graph, [a, _, c, d]) = reach_fixture();
    // Buffers left over from a bigger graph and a different walk: the call
    // clears the one and resizes it to this graph's bound, and empties the
    // other.
    let mut visited = vec![true; 9];
    let mut stack = vec![7, 8];
    for (seeds, direction) in [
        (vec![a], Direction::Forward),
        (vec![c], Direction::Backward),
        (vec![d, a], Direction::Forward),
        (vec![], Direction::Backward),
    ] {
        reachable_in(
            &graph,
            seeds.iter().copied(),
            direction,
            None,
            &mut visited,
            &mut stack,
        );
        assert_eq!(visited, reachable(&graph, seeds, direction));
        assert!(stack.is_empty(), "the walk leaves its stack empty");
    }
}

#[test]
fn reachable_over_an_induced_view_stays_inside_its_set() {
    // a -> b -> c -> d, and the set leaves `c` out.
    let mut graph = Graph::<(), ()>::new();
    let [a, b, c, d] = [(); 4].map(|()| graph.add_node(()));
    graph.add_edge(a, b, ());
    graph.add_edge(b, c, ());
    graph.add_edge(c, d, ());
    let within = [true, true, false, true];
    let region = Induced::new(&graph, &within);

    assert_eq!(
        reachable(&region, [a], Direction::Forward),
        [true, true, false, false],
        "the walk cannot pass c"
    );
    // A seed outside the set is visited, and has no edges to walk on.
    assert_eq!(
        reachable(&region, [c], Direction::Forward),
        [false, false, true, false]
    );
    assert_eq!(
        reachable(&region, [d], Direction::Backward),
        [false, false, false, true],
        "c blocks the way back"
    );
}

#[test]
fn reachable_in_within_a_mask_matches_the_induced_view_from_inside_seeds() {
    // a -> b -> c -> d, and the mask leaves `c` out.
    let mut graph = Graph::<(), ()>::new();
    let [a, b, c, d] = [(); 4].map(|()| graph.add_node(()));
    graph.add_edge(a, b, ());
    graph.add_edge(b, c, ());
    graph.add_edge(c, d, ());
    let within = [true, true, false, true];
    let region = Induced::new(&graph, &within);
    let (mut visited, mut stack) = (Vec::new(), Vec::new());
    for (seed, direction) in [
        (a, Direction::Forward),
        (b, Direction::Forward),
        (d, Direction::Backward),
    ] {
        reachable_in(
            &graph,
            [seed],
            direction,
            Some(&within),
            &mut visited,
            &mut stack,
        );
        assert_eq!(visited, reachable(&region, [seed], direction));
    }
}

#[test]
#[should_panic(expected = "seed node is out of range")]
fn reachable_in_rejects_a_seed_beyond_the_node_bound() {
    let (graph, _) = reach_fixture();
    reachable_in(
        &graph,
        [NodeId::from_index(4)],
        Direction::Forward,
        None,
        &mut Vec::new(),
        &mut Vec::new(),
    );
}

#[test]
fn topological_sort_rejects_cycles() {
    let mut graph = Graph::<(), ()>::new();
    let left = graph.add_node(());
    let right = graph.add_node(());
    graph.add_edge(left, right, ());
    assert_eq!(topological_sort(&graph), Some(vec![left, right]));
    graph.add_edge(right, left, ());
    assert!(topological_sort(&graph).is_none());
}

/// A random multigraph of up to a dozen slots, about one in six of them
/// removed again. Half the graphs only have edges from a lower slot to a
/// higher one or to itself, so acyclic graphs are as common as cyclic ones;
/// self-loops and parallel edges occur in both halves.
fn random_graph(rng: &mut Rng) -> Graph<(), ()> {
    let node_count = 1 + rng.below(12);
    let forward_only = rng.one_in(2);
    let mut graph = Graph::new();
    let nodes: Vec<NodeId> = (0..node_count).map(|_| graph.add_node(())).collect();
    for _ in 0..rng.below(2 * node_count) {
        let (mut source, mut target) = (rng.below(node_count), rng.below(node_count));
        if forward_only && source > target {
            (source, target) = (target, source);
        }
        if forward_only && source == target && !rng.one_in(8) {
            continue;
        }
        graph.add_edge(nodes[source], nodes[target], ());
    }
    for &node in &nodes {
        if rng.one_in(6) {
            graph.remove_node(node);
        }
    }
    graph
}

/// Asserts that `cycle` is a cycle of `graph` in successor order, the last
/// node back to the first, with no node twice.
fn assert_cycle(graph: &Graph<(), ()>, cycle: &[NodeId]) {
    assert_ne!(cycle, []);
    let distinct: BTreeSet<NodeId> = cycle.iter().copied().collect();
    assert_eq!(distinct.len(), cycle.len(), "{cycle:?} repeats a node");
    for (position, &node) in cycle.iter().enumerate() {
        let next = cycle[(position + 1) % cycle.len()];
        assert!(
            graph.successors(node).any(|successor| successor == next),
            "{cycle:?}: {node:?} -> {next:?} is no edge"
        );
    }
}

#[test]
fn topological_sort_or_cycle_sorts_exactly_the_acyclic_graphs() {
    let (mut sorted, mut cyclic) = (0, 0);
    for seed in 0..800 {
        let graph = random_graph(&mut Rng::new(seed));
        let components = SccDecomposition::compute(&graph, SccNumbering::LeavesFirst);
        let result = topological_sort_or_cycle(&graph);
        match &result {
            Ok(order) => {
                sorted += 1;
                assert!(components.is_dag(&graph), "seed {seed}");
                assert_eq!(Some(order), topological_sort(&graph).as_ref());
            }
            Err(cycle) => {
                cyclic += 1;
                assert!(!components.is_dag(&graph), "seed {seed}");
                assert_eq!(topological_sort(&graph), None);
                assert_cycle(&graph, cycle);
                assert_eq!(cycle.first(), cycle.iter().min(), "starts at its smallest");
                let component = components.component(cycle[0]);
                assert!(component.is_cyclic(&graph));
                assert!(cycle.iter().all(|&node| component.contains(node)));
            }
        }
        let rebuilt = random_graph(&mut Rng::new(seed));
        assert_eq!(topological_sort_or_cycle(&rebuilt), result, "seed {seed}");
    }
    assert!(
        sorted > 200 && cyclic > 200,
        "{sorted} sorted, {cyclic} cyclic"
    );
}

#[test]
fn topological_sort_or_cycle_of_an_empty_graph_is_an_empty_order() {
    let mut graph = Graph::<(), ()>::new();
    assert_eq!(topological_sort_or_cycle(&graph), Ok(Vec::new()));
    let removed = graph.add_node(());
    graph.remove_node(removed);
    assert_eq!(topological_sort_or_cycle(&graph), Ok(Vec::new()));
}

#[test]
fn topological_sort_or_cycle_names_a_self_loop_as_a_one_node_cycle() {
    let mut graph = Graph::<(), ()>::new();
    let [a, b] = [(); 2].map(|()| graph.add_node(()));
    graph.add_edge(a, b, ());
    graph.add_edge(b, b, ());
    graph.add_edge(b, b, ());
    assert_eq!(topological_sort_or_cycle(&graph), Err(vec![b]));
}

#[test]
fn the_cycle_witness_leaves_out_the_nodes_the_cycle_only_reaches() {
    // A removed slot, then `d` which only the cycle `a <-> b` reaches: the
    // walk starts at `d`, the smallest unsorted node, and cuts it off again.
    let mut graph = Graph::<(), ()>::new();
    let [removed, d, a, b] = [(); 4].map(|()| graph.add_node(()));
    graph.remove_node(removed);
    graph.add_edge(a, b, ());
    graph.add_edge(b, a, ());
    graph.add_edge(b, d, ());
    assert_eq!(topological_sort_or_cycle(&graph), Err(vec![a, b]));
}
