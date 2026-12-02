//! `Reversed`, `reachable` and `reverse_postorder`.

use std::collections::BTreeSet;

use cfglib::{
    Direction, Graph, GraphView, NodeId, NodeView, Reversed, breadth_first, depth_first_postorder,
    depth_first_preorder, reachable, reverse_postorder, scan_predecessors,
};

use crate::graph_algorithms::digraph::Digraph;
use crate::rng::Rng;

const DIRECTIONS: [(Direction, bool); 2] =
    [(Direction::Forward, true), (Direction::Backward, false)];

fn indexes(nodes: Vec<NodeId>) -> Vec<usize> {
    nodes.into_iter().map(NodeId::index).collect()
}

/// A view that stores only forward adjacency.
struct ForwardOnly {
    successors: Vec<Vec<usize>>,
}

impl ForwardOnly {
    fn from_digraph(digraph: &Digraph) -> Self {
        Self {
            successors: (0..digraph.nodes)
                .map(|node| digraph.neighbors(node, true).to_vec())
                .collect(),
        }
    }
}

impl GraphView for ForwardOnly {
    type NodeId = usize;

    fn node_bound(&self) -> usize {
        self.successors.len()
    }

    fn node_ids(&self) -> impl Iterator<Item = usize> + '_ {
        0..self.successors.len()
    }

    fn successors(&self, node: usize) -> impl Iterator<Item = usize> + '_ {
        self.successors[node].iter().copied()
    }

    fn predecessors(&self, node: usize) -> impl Iterator<Item = usize> + '_ {
        scan_predecessors(self, node)
    }
}

/// Distinct edges `i -> j` with `i < j`, so the graph is acyclic and has no parallel edges.
fn random_dag(rng: &mut Rng, nodes: usize, wanted: usize) -> Digraph {
    let mut edges = BTreeSet::new();
    while edges.len() < wanted {
        let (first, second) = (rng.below(nodes), rng.below(nodes));
        if first != second {
            edges.insert((first.min(second), first.max(second)));
        }
    }
    Digraph::new(nodes, edges.into_iter().collect())
}

#[test]
fn reversing_swaps_the_two_adjacency_directions_and_nothing_else() {
    let digraph = Digraph::random(&mut Rng::lcg(4, 33), 14, 30);
    let graph = digraph.graph();
    let reversed = Reversed::new(&graph);

    assert_eq!(reversed.node_bound(), graph.node_bound());
    assert_eq!(
        reversed.node_ids().collect::<Vec<_>>(),
        graph.node_ids().collect::<Vec<_>>()
    );
    for node in graph.node_ids() {
        assert_eq!(
            reversed.successors(node).collect::<Vec<_>>(),
            graph.predecessors(node).collect::<Vec<_>>()
        );
        assert_eq!(
            reversed.predecessors(node).collect::<Vec<_>>(),
            graph.successors(node).collect::<Vec<_>>()
        );
    }
    let twice = Reversed::new(&reversed);
    for node in graph.node_ids() {
        assert_eq!(
            twice.successors(node).collect::<Vec<_>>(),
            graph.successors(node).collect::<Vec<_>>()
        );
    }
    assert_eq!(reversed.graph().edge_count(), graph.edge_count());
}

#[test]
fn a_reversed_view_forwards_node_payloads_and_leaves_removed_nodes_out() {
    let mut graph = Graph::<&str, ()>::new();
    let a = graph.add_node("a");
    let b = graph.add_node("b");
    let c = graph.add_node("c");
    graph.add_edge(a, b, ());
    graph.add_edge(b, c, ());
    graph.remove_node(b);

    let reversed = Reversed::new(&graph);
    assert_eq!(*reversed.node(a), "a");
    assert_eq!(
        *reversed.node(b),
        "b",
        "a removed payload is still readable through the view"
    );
    assert_eq!(reversed.node_ids().collect::<Vec<_>>(), [a, c]);
    assert_eq!(reversed.node_bound(), 3);
    assert_eq!(reversed.successors(c).count(), 0);
}

#[test]
fn walks_over_a_reversed_view_equal_the_incoming_walks_over_the_view_itself() {
    for seed in 1..=5 {
        let digraph = Digraph::random(&mut Rng::lcg(seed + 50, 33), 20, 40);
        let graph = digraph.graph();
        let reversed = Reversed::new(&graph);
        let outgoing = Direction::Forward;
        let incoming = Direction::Backward;
        for start in [0, 9, 19] {
            let id = NodeId::from_index(start);
            assert_eq!(
                breadth_first(&reversed, id, outgoing),
                breadth_first(&graph, id, incoming)
            );
            assert_eq!(
                depth_first_preorder(&reversed, id, outgoing),
                depth_first_preorder(&graph, id, incoming)
            );
            assert_eq!(
                reachable(&reversed, [id], outgoing),
                reachable(&graph, [id], incoming)
            );
        }

        // A view with no reverse index still reverses: its predecessors are scanned.
        let simple_edges: BTreeSet<(usize, usize)> = digraph.edges.iter().copied().collect();
        let simple = Digraph::new(20, simple_edges.into_iter().collect());
        let view = ForwardOnly::from_digraph(&simple);
        let reversed_view = Reversed::new(&view);
        let stored = simple.graph();
        for start in [0_usize, 9, 19] {
            assert_eq!(
                breadth_first(&reversed_view, start, outgoing),
                indexes(breadth_first(&stored, NodeId::from_index(start), incoming)),
                "seed {seed}, n{start}"
            );
        }
    }
}

/// Recursive postorder from the definition: successors in order, a node after all of them.
fn reference_postorder(
    digraph: &Digraph,
    node: usize,
    forward: bool,
    seen: &mut [bool],
    out: &mut Vec<usize>,
) {
    seen[node] = true;
    for &next in digraph.neighbors(node, forward) {
        if !seen[next] {
            reference_postorder(digraph, next, forward, seen, out);
        }
    }
    out.push(node);
}

#[test]
fn reverse_postorder_is_the_reversed_recursive_postorder_and_postorder_is_its_mirror() {
    for seed in 1..=6 {
        let digraph = Digraph::random(&mut Rng::lcg(seed + 70, 33), 20, 36);
        let view = ForwardOnly::from_digraph(&digraph);
        let graph = digraph.graph();
        for start in [0, 8, 16] {
            let mut seen = vec![false; 20];
            let mut postorder = Vec::new();
            reference_postorder(&digraph, start, true, &mut seen, &mut postorder);
            let mut expected = postorder.clone();
            expected.reverse();

            assert_eq!(
                depth_first_postorder(&view, start, Direction::Forward),
                postorder
            );
            assert_eq!(
                reverse_postorder(&view, start, Direction::Forward),
                expected,
                "seed {seed}"
            );
            assert_eq!(
                indexes(reverse_postorder(
                    &graph,
                    NodeId::from_index(start),
                    Direction::Forward
                )),
                expected
            );
            assert_eq!(
                expected.len(),
                seen.iter().filter(|&&yes| yes).count(),
                "only reached nodes appear"
            );
        }
    }
}

#[test]
fn over_an_acyclic_view_reverse_postorder_puts_every_source_before_its_targets() {
    for seed in 1..=8 {
        let digraph = random_dag(&mut Rng::lcg(seed + 90, 33), 18, 30);
        let view = ForwardOnly::from_digraph(&digraph);
        for (direction, forward) in DIRECTIONS {
            let start = if forward { 0 } else { 17 };
            let order = reverse_postorder(&view, start, direction);
            let mut position = vec![None; 18];
            for (index, &node) in order.iter().enumerate() {
                position[node] = Some(index);
            }
            for &(source, target) in &digraph.edges {
                let (first, second) = if forward {
                    (source, target)
                } else {
                    (target, source)
                };
                if let (Some(before), Some(after)) = (position[first], position[second]) {
                    assert!(
                        before < after,
                        "seed {seed}, {direction:?}: n{first} must precede n{second}"
                    );
                }
            }
            let mut seen = vec![false; 18];
            let mut postorder = Vec::new();
            reference_postorder(&digraph, start, forward, &mut seen, &mut postorder);
            assert_eq!(order.len(), postorder.len());
        }
    }
}

#[test]
fn reverse_postorder_of_a_unit_graph_and_a_cycle_are_hand_derived() {
    let single = ForwardOnly {
        successors: vec![vec![]],
    };
    assert_eq!(reverse_postorder(&single, 0, Direction::Forward), [0]);

    // 0 -> 1 -> 2 -> 0 and 0 -> 3
    let cycle = ForwardOnly {
        successors: vec![vec![1, 3], vec![2], vec![0], vec![]],
    };
    assert_eq!(
        depth_first_postorder(&cycle, 0, Direction::Forward),
        [2, 1, 3, 0]
    );
    assert_eq!(
        reverse_postorder(&cycle, 0, Direction::Forward),
        [0, 3, 1, 2]
    );
}

#[test]
fn multi_source_reachability_is_the_union_of_the_single_source_sets() {
    for seed in 1..=6 {
        let digraph = Digraph::random(&mut Rng::lcg(seed + 110, 33), 24, 34);
        let graph = digraph.graph();
        let view = ForwardOnly::from_digraph(&digraph);
        for (direction, forward) in DIRECTIONS {
            for seeds in [vec![], vec![3], vec![3, 3, 17], vec![0, 5, 11, 23]] {
                let mut expected = vec![false; 24];
                for &start in &seeds {
                    for (node, distance) in
                        digraph.distances(start, forward).into_iter().enumerate()
                    {
                        expected[node] |= distance.is_some();
                    }
                }
                let ids: Vec<NodeId> = seeds.iter().map(|&node| NodeId::from_index(node)).collect();
                assert_eq!(
                    reachable(&graph, ids, direction),
                    expected,
                    "seed {seed}, {direction:?}, {seeds:?}"
                );
                if forward {
                    assert_eq!(reachable(&view, seeds.clone(), direction), expected);
                }
            }
        }
    }
}

#[test]
fn reachability_skips_removed_nodes_and_every_seed_is_reached_itself() {
    let digraph = Digraph::random(&mut Rng::lcg(8, 33), 12, 20);
    let mut graph = digraph.graph();
    graph.remove_node(NodeId::from_index(4));
    let live = reachable(&graph, [NodeId::from_index(0)], Direction::Forward);
    assert!(live[0], "a seed is reached");
    assert!(!live[4], "a removed node is reached by nothing");
    assert_eq!(live.len(), graph.node_bound());
}

#[test]
#[should_panic(expected = "seed node is out of range")]
fn a_reachability_seed_outside_the_graph_panics() {
    let graph = Digraph::random(&mut Rng::lcg(1, 33), 5, 6).graph();
    let _ = reachable(&graph, [NodeId::from_index(5)], Direction::Forward);
}
