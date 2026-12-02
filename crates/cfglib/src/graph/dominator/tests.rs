//! Dominator and post-dominator trees over graphs, CFGs, and
//! consumer-defined views.

use super::*;
use crate::cfg::Cfg;
use crate::edge::EdgeKind;
use crate::graph::store::{Graph, NodeId};
use crate::graph::view::{GraphView, Rooted};
use crate::test_util::MockInst;

mod adversarial;
mod certificate;
mod determinism;
mod differential;
mod edge_dominance;
mod exhaustive;
mod forest;
mod frontier;
mod frontier_table;
mod incremental;
mod post;
mod support;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct BoundedNode(u8);

impl DenseId for BoundedNode {
    fn from_index(index: usize) -> Self {
        assert!(index < 4, "bounded ID cannot represent a synthetic node");
        Self(u8::try_from(index).expect("test node index fits in u8"))
    }

    fn index(self) -> usize {
        usize::from(self.0)
    }
}

struct BoundedDiamond;

impl GraphView for BoundedDiamond {
    type NodeId = BoundedNode;

    fn node_bound(&self) -> usize {
        4
    }

    fn node_ids(&self) -> impl Iterator<Item = Self::NodeId> + '_ {
        (0..4).map(BoundedNode)
    }

    fn successors(&self, node: Self::NodeId) -> impl Iterator<Item = Self::NodeId> + '_ {
        const EMPTY: &[u8] = &[];
        const ENTRY: &[u8] = &[1, 2];
        const TO_EXIT: &[u8] = &[3];
        let successors = match node.0 {
            0 => ENTRY,
            1 | 2 => TO_EXIT,
            _ => EMPTY,
        };
        successors.iter().copied().map(BoundedNode)
    }

    fn predecessors(&self, node: Self::NodeId) -> impl Iterator<Item = Self::NodeId> + '_ {
        const EMPTY: &[u8] = &[];
        const FROM_ENTRY: &[u8] = &[0];
        const MERGE: &[u8] = &[1, 2];
        let predecessors = match node.0 {
            1 | 2 => FROM_ENTRY,
            3 => MERGE,
            _ => EMPTY,
        };
        predecessors.iter().copied().map(BoundedNode)
    }
}

#[test]
fn diamond_idom_at_merge() {
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let a = cfg.new_block();
    let b = cfg.new_block();
    let merge = cfg.new_block();
    cfg.add_edge(cfg.entry(), a, EdgeKind::ConditionalTrue);
    cfg.add_edge(cfg.entry(), b, EdgeKind::ConditionalFalse);
    cfg.add_edge(a, merge, EdgeKind::Fallthrough);
    cfg.add_edge(b, merge, EdgeKind::Fallthrough);
    let dom = DominatorTree::compute(&cfg);
    // Merge block's idom should be entry (not a or b).
    assert_eq!(dom.idom(merge), Some(cfg.entry()));
    assert!(dom.dominates(cfg.entry(), a));
    assert!(dom.dominates(cfg.entry(), b));
    assert!(!dom.dominates(a, b));
    assert!(!dom.dominates(b, a));
}

#[test]
fn levels_and_preorder_follow_the_tree_when_parents_have_larger_ids() {
    let mut graph = Graph::<(), ()>::new();
    let leaf = graph.add_node(());
    let middle = graph.add_node(());
    let child = graph.add_node(());
    let root = graph.add_node(());
    let unreachable = graph.add_node(());
    graph.add_edge(root, child, ());
    graph.add_edge(child, middle, ());
    graph.add_edge(middle, leaf, ());

    let dom = DominatorTree::compute(&Rooted::new(&graph, root));
    for (node, level) in [(root, 0), (child, 1), (middle, 2), (leaf, 3)] {
        assert_eq!(dom.level(node), Some(level));
    }
    assert_eq!(dom.level(unreachable), None);
    assert_eq!(dom.preorder(), [root, child, middle, leaf]);
    assert_eq!(dom.subtree(child), [child, middle, leaf]);
    assert_eq!(dom.subtree(unreachable).len(), 0);
}

#[test]
fn nearest_common_dominator_among_skips_unreachable_nodes() {
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let a = cfg.new_block();
    let b = cfg.new_block();
    let merge = cfg.new_block();
    let unreachable = cfg.new_block();
    cfg.add_edge(cfg.entry(), a, EdgeKind::ConditionalTrue);
    cfg.add_edge(cfg.entry(), b, EdgeKind::ConditionalFalse);
    cfg.add_edge(a, merge, EdgeKind::Fallthrough);
    cfg.add_edge(b, merge, EdgeKind::Fallthrough);
    let dom = DominatorTree::compute(&cfg);

    assert_eq!(dom.nearest_common_dominator(a, b), Some(cfg.entry()));
    assert_eq!(dom.nearest_common_dominator(a, merge), Some(cfg.entry()));
    assert_eq!(dom.nearest_common_dominator(merge, merge), Some(merge));
    assert_eq!(
        dom.nearest_common_dominator_among([merge, unreachable, a]),
        Some(cfg.entry())
    );
    assert_eq!(
        dom.nearest_common_dominator_among([unreachable, merge]),
        Some(merge)
    );
    assert_eq!(dom.nearest_common_dominator_among([unreachable]), None);
    assert_eq!(dom.nearest_common_dominator_among([]), None);
}

#[cfg(target_pointer_width = "64")]
struct Oversized;

#[cfg(target_pointer_width = "64")]
impl GraphView for Oversized {
    type NodeId = usize;

    fn node_bound(&self) -> usize {
        usize::try_from(u32::MAX).expect("u32 fits a 64-bit usize") + 1
    }

    fn node_ids(&self) -> impl Iterator<Item = usize> + '_ {
        core::iter::once(0)
    }

    fn successors(&self, _node: usize) -> impl Iterator<Item = usize> + '_ {
        core::iter::empty()
    }

    fn predecessors(&self, _node: usize) -> impl Iterator<Item = usize> + '_ {
        core::iter::empty()
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
#[should_panic(expected = "node bound of a dominator tree exceeds the dense u32 range")]
fn a_node_bound_beyond_u32_is_rejected() {
    let _ = DominatorTree::compute(&Rooted::new(&Oversized, 0));
}

#[test]
#[should_panic(expected = "dominator root is not a node of the graph")]
fn a_root_outside_the_graph_is_rejected() {
    let mut graph = Graph::<(), ()>::new();
    graph.add_node(());
    let _ = DominatorTree::compute(&Rooted::new(&graph, NodeId::from_raw(1)));
}

#[test]
fn a_reused_scratch_computes_the_allocating_answer_from_any_root() {
    let cfg = crate::test_util::shapes::diamond_chain::<MockInst>(3);
    let mut scratch = DominatorScratch::default();
    let large = crate::test_util::shapes::diamond_chain::<MockInst>(30);
    // Grow the scratch past the graph under test first: a stale entry left
    // beyond the node bound must not reach the answer.
    drop(DominatorTree::compute_in(&mut scratch, &large));
    for root in cfg.block_ids() {
        assert_eq!(
            DominatorTree::compute_in(&mut scratch, &Rooted::new(&cfg, root)),
            DominatorTree::compute(&Rooted::new(&cfg, root)),
            "root {root:?}"
        );
    }
}

#[test]
fn a_scratch_crosses_node_id_types() {
    // One scratch, two graphs whose node identities are unrelated types,
    // which is the reuse a worker thread over a whole corpus needs.
    let cfg = crate::test_util::shapes::diamond_chain::<MockInst>(6);
    let mut graph = Graph::<(), ()>::new();
    let nodes: Vec<_> = (0..4).map(|_| graph.add_node(())).collect();
    graph.add_edge(nodes[0], nodes[1], ());
    graph.add_edge(nodes[0], nodes[2], ());
    graph.add_edge(nodes[1], nodes[3], ());

    let mut scratch = DominatorScratch::default();
    assert_eq!(
        DominatorTree::compute_in(&mut scratch, &cfg),
        DominatorTree::compute(&cfg)
    );
    assert_eq!(
        DominatorTree::compute_in(&mut scratch, &Rooted::new(&graph, nodes[0])),
        DominatorTree::compute(&Rooted::new(&graph, nodes[0]))
    );
    assert_eq!(
        DominatorTree::compute_in(&mut scratch, &cfg),
        DominatorTree::compute(&cfg)
    );
}
