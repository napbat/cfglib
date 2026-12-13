//! Kosaraju's two passes, numbering the components sources first.

extern crate alloc;
use alloc::vec::Vec;
use core::ops::ControlFlow;

use super::SccDecomposition;
use crate::graph::search::Visit;
use crate::graph::traverse::{
    DepthFirstStack, DepthFirstVisitor, Indexed, Outgoing, depth_first_core,
};
use crate::graph::view::{DenseId, GraphView};
use crate::identity::{NO_INDEX, slot, word};

/// Type-erased working buffers of Kosaraju's two passes, holding dense node
/// indices so one scratch serves graphs of any node-id type.
#[derive(Debug, Clone, Default)]
pub(super) struct KosarajuScratch {
    /// Visited flags for the forward depth-first forest.
    visited: Vec<bool>,
    /// Explicit frame stack and step arena for the forward pass.
    dfs: DepthFirstStack<u32, u32>,
    /// Dense node indices in ascending finish order from the forward pass.
    finish_order: Vec<u32>,
    /// Explicit traversal stack for the reverse component collection pass.
    stack: Vec<u32>,
}

#[cfg(test)]
impl KosarajuScratch {
    pub(super) fn visited_capacity(&self) -> usize {
        self.visited.capacity()
    }

    pub(super) fn finish_capacity(&self) -> usize {
        self.finish_order.capacity()
    }

    pub(super) fn stack_capacity(&self) -> usize {
        self.stack.capacity()
    }
}

/// Depth-first visitor that records each finished node's dense index.
struct FinishOrder<'a>(&'a mut Vec<u32>);

impl DepthFirstVisitor<u32, u32, ()> for FinishOrder<'_> {
    #[inline]
    fn discover(&mut self, _node: u32, _depth: usize) -> ControlFlow<(), Visit> {
        ControlFlow::Continue(Visit::Descend)
    }

    #[inline]
    fn finish(&mut self, node: u32) -> ControlFlow<()> {
        self.0.push(node);
        ControlFlow::Continue(())
    }
}

/// Decompose `graph` into `result` with Kosaraju's classic two passes.
///
/// 1. A depth-first forest over roots in node-id order, taking each node's
///    successors in adjacency order, recording nodes by finish time.
/// 2. A walk of the reverse graph over those roots in reverse finish order,
///    minting one component per root that is not yet assigned. The first
///    root is in a source component of the condensation, and every root after
///    it is in a source component of what remains, which is what makes the
///    minting order topological.
pub(super) fn sources_first_into<G: GraphView>(
    scratch: &mut KosarajuScratch,
    graph: &G,
    result: &mut SccDecomposition<G::NodeId>,
) {
    if !result.reset(graph.node_bound(), NO_INDEX) {
        return;
    }

    let node_bound = result.component_of.len();
    scratch.visited.clear();
    scratch.visited.resize(node_bound, false);
    scratch.finish_order.clear();
    scratch.finish_order.reserve(node_bound);
    depth_first_core(
        Indexed(Outgoing),
        graph,
        graph.node_ids().map(|node| word(node.index())),
        scratch.visited.as_mut_slice(),
        &mut scratch.dfs,
        &mut FinishOrder(&mut scratch.finish_order),
    );

    scratch.stack.clear();
    for &root_word in scratch.finish_order.iter().rev() {
        let root_index = slot(root_word);
        if result.component_of[root_index] != NO_INDEX {
            continue;
        }

        let index = word(result.component_count());
        result.component_of[root_index] = index;
        scratch.stack.push(root_word);
        while let Some(node_word) = scratch.stack.pop() {
            let node = G::NodeId::from_index(slot(node_word));
            result.nodes.push(node);
            for predecessor in graph.predecessors(node) {
                let pred_index = predecessor.index();
                if result.component_of[pred_index] == NO_INDEX {
                    result.component_of[pred_index] = index;
                    scratch.stack.push(word(pred_index));
                }
            }
        }
        result.close_component();
    }
    result.finish();
}
