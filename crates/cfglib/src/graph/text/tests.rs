extern crate alloc;

use alloc::string::{String, ToString};

use crate::graph::store::Graph;
use crate::test_util::golden::assert_golden;

use super::parse_text;

/// A store whose labels exercise every escape and whose indices have a hole.
fn awkward_store() -> Graph<String, String> {
    let mut graph = Graph::new();
    let first = graph.add_node("says \"hi\"\nand a back\\slash".to_string());
    let removed = graph.add_node("gone".to_string());
    let last = graph.add_node("-> not an arrow".to_string());
    graph.add_edge(first, last, "crosses the hole".to_string());
    graph.add_edge(last, first, String::new());
    graph.add_edge(first, first, "self".to_string());
    graph.remove_node(removed);
    graph
}

#[test]
fn a_store_writes_one_line_per_node_and_edge() {
    assert_golden("text/store-escaped-labels.txt", &awkward_store().to_text());
}

#[test]
fn a_label_that_starts_like_other_syntax_is_read_back() {
    let mut graph = Graph::new();
    let hash = graph.add_node("#not a comment".to_string());
    let space = graph.add_node(" leading space".to_string());
    let tab = graph.add_node("\tleading tab".to_string());
    let blank = graph.add_node("  ".to_string());
    graph.add_edge(hash, space, "#x".to_string());
    graph.add_edge(space, tab, "  indented".to_string());
    graph.add_edge(tab, blank, "-> not an arrow".to_string());

    let written = graph.to_text();
    let parsed = parse_text(&written).expect("the writer emits its own grammar");

    for node in graph.node_ids() {
        assert_eq!(parsed.node(node), graph.node(node), "{node:?}");
    }
    for edge in graph.edge_ids() {
        assert_eq!(parsed.edge(edge).payload(), graph.edge(edge).payload());
    }
    assert_eq!(parsed.to_text(), written);
}
