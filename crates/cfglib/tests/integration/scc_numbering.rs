//! Integration tests: strongly connected components, numbering contracts and
//! stores with removed slots.

use std::collections::BTreeSet;

use cfglib::{Cfg, DenseId, EdgeKind, Graph, NodeId, NodeOrder, SccDecomposition, SccNumbering};

fn partition<N: DenseId>(result: &SccDecomposition<N>) -> BTreeSet<BTreeSet<N>> {
    result
        .components()
        .map(|nodes| nodes.iter().copied().collect())
        .collect()
}

/// `a <-> b`, a removed slot `c`, and `d -> a`.
fn with_removed_slot() -> (Graph<(), ()>, [NodeId; 4]) {
    let mut graph = Graph::<(), ()>::new();
    let [a, b, c, d] = [(); 4].map(|()| graph.add_node(()));
    graph.add_edge(a, b, ());
    graph.add_edge(b, a, ());
    graph.add_edge(d, a, ());
    assert!(graph.remove_node(c));
    (graph, [a, b, c, d])
}

#[test]
fn both_numberings_agree_on_a_graph_with_a_removed_slot() {
    let (graph, [a, b, _, d]) = with_removed_slot();
    let expected = BTreeSet::from([BTreeSet::from([a, b]), BTreeSet::from([d])]);

    let leaves_first = SccDecomposition::compute(&graph, SccNumbering::LeavesFirst);
    assert_eq!(partition(&leaves_first), expected);
    let sources_first = SccDecomposition::compute(&graph, SccNumbering::SourcesFirst);
    assert_eq!(partition(&sources_first), expected);
    assert_eq!(leaves_first.condensation(&graph).node_count(), 2);
}

#[test]
#[should_panic(expected = "is not a node of the decomposed graph")]
fn leaves_first_refuses_to_place_a_removed_slot_in_a_component() {
    let (graph, [_, _, removed, _]) = with_removed_slot();
    let _ = SccDecomposition::compute(&graph, SccNumbering::LeavesFirst).component_index(removed);
}

#[test]
#[should_panic(expected = "is not a node of the decomposed graph")]
fn sources_first_refuses_to_place_a_removed_slot_in_a_component() {
    let (graph, [_, _, removed, _]) = with_removed_slot();
    let _ = SccDecomposition::compute(&graph, SccNumbering::SourcesFirst).component(removed);
}

#[test]
fn a_cfg_with_a_removed_block_decomposes_like_its_compacted_form() {
    let mut cfg = Cfg::<u32>::new();
    let entry = cfg.entry();
    let head = cfg.new_block();
    let body = cfg.new_block();
    let dead = cfg.new_block();
    let exit = cfg.new_block();
    cfg.add_edge(entry, head, EdgeKind::Fallthrough);
    cfg.add_edge(head, body, EdgeKind::ConditionalTrue);
    cfg.add_edge(body, head, EdgeKind::Back);
    cfg.add_edge(head, exit, EdgeKind::ConditionalFalse);
    assert!(cfg.remove_block(dead));

    for result in [
        SccDecomposition::compute(&cfg, SccNumbering::LeavesFirst),
        SccDecomposition::compute(&cfg, SccNumbering::SourcesFirst),
    ] {
        assert_eq!(result.component_count(), 3);
        assert_eq!(result.component(head).nodes(), [head, body]);
        assert!(!result.is_dag(&cfg));
    }

    let renumbering = cfg.compact(NodeOrder::Insertion);
    let compacted = SccDecomposition::compute(&cfg, SccNumbering::LeavesFirst);
    assert_eq!(compacted.component_count(), 3);
    let head = renumbering.node(head).expect("head survives");
    let body = renumbering.node(body).expect("body survives");
    assert_eq!(compacted.component(head).nodes(), [head, body]);
}
