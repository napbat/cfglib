//! Weak control-closure of a set of blocks, on any directed graph.
//!
//! Danicic et al. ("A unifying theory of control dependence and its
//! application to arbitrary program structures", TCS 412(49), 2011) close a
//! set `V'` of vertices under control without an exit, a root or a
//! post-dominator tree:
//!
//! - a `V'`-path is a nontrivial path whose last vertex is the only one in
//!   `V'`;
//! - a vertex is `V'`-weakly deciding when two `V'`-paths leave it that share
//!   no vertex but it, so it chooses which vertex of `V'` comes next;
//! - the weak control-closure of `V'` is `V'` with every `V'`-weakly deciding
//!   vertex reachable from `V'`: the smallest superset of `V'` none of whose
//!   reachable vertices decides for it (Léchenet, Kosmatov and Le Gall,
//!   "Efficient computation of arbitrary control dependencies", TCS 969,
//!   2023, lemma 3).
//!
//! The closure here is lDFS, the algorithm of Léchenet et al. proved in Why3.
//! Every vertex of the growing set is propagated once, backward, labeling the
//! vertices that reach it before any other vertex of the set. A vertex that
//! already carried another label and has two successors is a candidate, and
//! it is confirmed when one of its successors still carries a different
//! label; confirmed vertices join the set and are propagated in turn. At the
//! end the set is `V'` with every `V'`-weakly deciding vertex, and the closure
//! is what of it `V'` reaches.

extern crate alloc;
use alloc::vec::Vec;

use crate::graph::epoch::{EpochMarks, grow_to};
use crate::graph::view::{DenseId, GraphView};
use crate::identity::{NO_INDEX, check_bound, slot, word};

/// The buffers [`weak_control_closure_in`] fills, owned by the caller.
///
/// It starts empty ([`Default`]) and grows on entry to fit the graph. The
/// tables are restored by every call over the vertices it labeled, so a call
/// that closes a few blocks of a large graph costs only the blocks it visits
/// once the tables have grown.
#[derive(Debug, Clone, Default)]
pub struct ControlClosureScratch {
    /// Whether each vertex is in the growing set.
    closed: Vec<bool>,
    /// The vertex of the set each vertex last reached first, [`NO_INDEX`]
    /// for none.
    label: Vec<u32>,
    /// The vertices the current search has visited, so a search needs no
    /// clearing pass.
    visited: EpochMarks,
    /// Vertices of the set not propagated yet.
    work: Vec<u32>,
    /// Vertices a search has yet to expand.
    stack: Vec<u32>,
    /// Candidates of the current propagation.
    candidates: Vec<u32>,
    /// Every vertex labeled, each once, to read and restore.
    touched: Vec<u32>,
}

/// Return the weak control-closure of `seeds` in `graph`: the seeds, and
/// every block reachable from them that is seed-weakly deciding, ascending by
/// dense index.
///
/// A block is seed-weakly deciding when two paths leave it for two different
/// seeds, sharing no block but it and passing no other seed on the way. Any
/// directed graph will do: the closure needs no root, no exit and no
/// post-dominator tree, and it is a set, so it does not depend on the order
/// of successor lists or of `seeds`.
///
/// The closure takes no account of the choice between reaching a seed and
/// reaching none: a loop's exit test does not decide for a seed in the loop
/// body, because leaving the loop leads to no seed. It also keeps only what
/// the seeds reach, so a branch before every seed joins only when a seed
/// reaches it, as the entry does. On a graph whose reachable blocks all
/// reach an exit, the closure of a set that holds the entry and every exit
/// is that set with its iterated control-dependence frontier under
/// [`PostDominatorTree`](crate::PostDominatorTree), as the tests check on
/// every small graph.
///
/// The algorithm is lDFS (Léchenet, Kosmatov and Le Gall, TCS 969, 2023):
/// each block of the closure propagates once, backward, so the cost is
/// O(n·m) in the worst case, O(n²) for bounded out-degree. A pass that closes
/// many sets hands one scratch to [`weak_control_closure_in`] instead.
///
/// # Panics
///
/// Panics when a seed, or a block a successor or predecessor list names, has
/// an index beyond the graph's node bound.
///
/// # Examples
///
/// The branch decides which of two seeds runs next, so it joins their
/// closure:
///
/// ```
/// use cfglib::{Cfg, EdgeKind, weak_control_closure};
///
/// let mut cfg = Cfg::<u32>::new();
/// let entry = cfg.entry();
/// let branch = cfg.new_block();
/// let left = cfg.new_block();
/// let right = cfg.new_block();
/// let join = cfg.new_block();
/// cfg.add_edge(entry, branch, EdgeKind::Unconditional);
/// cfg.add_edge(branch, left, EdgeKind::ConditionalTrue);
/// cfg.add_edge(branch, right, EdgeKind::ConditionalFalse);
/// cfg.add_edge(left, join, EdgeKind::Unconditional);
/// cfg.add_edge(right, join, EdgeKind::Unconditional);
///
/// assert_eq!(
///     weak_control_closure(&cfg, [entry, left, right]),
///     [entry, branch, left, right]
/// );
///
/// // A seed after the join leaves the branch nothing to decide.
/// assert_eq!(weak_control_closure(&cfg, [entry, join]), [entry, join]);
/// ```
#[must_use]
pub fn weak_control_closure<G: GraphView>(
    graph: &G,
    seeds: impl IntoIterator<Item = G::NodeId>,
) -> Vec<G::NodeId> {
    let mut out = Vec::new();
    weak_control_closure_in(
        &mut ControlClosureScratch::default(),
        graph,
        seeds,
        &mut out,
    );
    out
}

/// Write to `out` the closure [`weak_control_closure`] returns, over
/// caller-owned working storage.
///
/// `out` is cleared first. A call allocates nothing once `scratch` and `out`
/// have grown to the graph.
///
/// # Panics
///
/// Panics under the conditions of [`weak_control_closure`].
///
/// # Examples
///
/// ```
/// use cfglib::{Cfg, ControlClosureScratch, EdgeKind, weak_control_closure_in};
///
/// let mut cfg = Cfg::<u32>::new();
/// let branch = cfg.entry();
/// let left = cfg.new_block();
/// let right = cfg.new_block();
/// cfg.add_edge(branch, left, EdgeKind::ConditionalTrue);
/// cfg.add_edge(branch, right, EdgeKind::ConditionalFalse);
///
/// let mut scratch = ControlClosureScratch::default();
/// let mut closure = Vec::new();
/// weak_control_closure_in(&mut scratch, &cfg, [branch, left, right], &mut closure);
/// assert_eq!(closure, [branch, left, right]);
/// weak_control_closure_in(&mut scratch, &cfg, [left], &mut closure);
/// assert_eq!(closure, [left]);
/// ```
pub fn weak_control_closure_in<G: GraphView>(
    scratch: &mut ControlClosureScratch,
    graph: &G,
    seeds: impl IntoIterator<Item = G::NodeId>,
    out: &mut Vec<G::NodeId>,
) {
    out.clear();
    let bound = graph.node_bound();
    check_bound(bound, "node bound of a weak control closure");
    grow_to(&mut scratch.closed, bound, false);
    grow_to(&mut scratch.label, bound, NO_INDEX);
    scratch.visited.grow_to(bound);
    // `out` holds the distinct seeds until the reachability search.
    for seed in seeds {
        let index = seed.index();
        assert!(index < bound, "a seed is not a node of the graph");
        if !scratch.closed[index] {
            scratch.close(index);
            out.push(seed);
        }
    }

    while let Some(own) = scratch.work.pop() {
        scratch.propagate(graph, own);
        let ControlClosureScratch {
            label, candidates, ..
        } = &mut *scratch;
        // A candidate decides when one of its successors still reaches
        // another vertex of the set first.
        candidates.retain(|&candidate| {
            graph
                .successors(G::NodeId::from_index(slot(candidate)))
                .any(|next| {
                    let next = label[next.index()];
                    next != NO_INDEX && next != own
                })
        });
        for position in 0..scratch.candidates.len() {
            scratch.close(slot(scratch.candidates[position]));
        }
    }

    // The set is now the seeds with every seed-weakly deciding vertex; the
    // closure keeps what the seeds reach.
    scratch.visited.reset();
    let ControlClosureScratch {
        closed,
        label,
        visited,
        stack,
        touched,
        ..
    } = &mut *scratch;
    stack.clear();
    for seed in out.iter() {
        let index = seed.index();
        visited.mark(index);
        stack.push(word(index));
    }
    while let Some(vertex) = stack.pop() {
        for next in graph.successors(G::NodeId::from_index(slot(vertex))) {
            let next = next.index();
            if !visited.is_marked(next) {
                visited.mark(next);
                stack.push(word(next));
            }
        }
    }
    out.clear();
    out.extend(
        touched
            .iter()
            .map(|&vertex| slot(vertex))
            .filter(|&vertex| closed[vertex] && visited.is_marked(vertex))
            .map(G::NodeId::from_index),
    );
    out.sort_unstable_by_key(|vertex| vertex.index());

    for &vertex in touched.iter() {
        let index = slot(vertex);
        closed[index] = false;
        label[index] = NO_INDEX;
    }
    touched.clear();
}

impl ControlClosureScratch {
    /// Put `vertex` in the set, as its own label, to be propagated.
    fn close(&mut self, vertex: usize) {
        let vertex_word = word(vertex);
        if self.label[vertex] == NO_INDEX {
            self.touched.push(vertex_word);
        }
        self.closed[vertex] = true;
        self.label[vertex] = vertex_word;
        self.work.push(vertex_word);
    }

    /// Label with `own` every vertex whose paths reach `own` before any other
    /// vertex of the set, and collect as candidates those of them that
    /// carried another label and have two successors.
    fn propagate<G: GraphView>(&mut self, graph: &G, own: u32) {
        let vertex = slot(own);
        self.visited.reset();
        self.candidates.clear();
        self.stack.clear();
        self.stack.push(own);
        self.visited.mark(vertex);
        while let Some(current) = self.stack.pop() {
            for before in graph.predecessors(G::NodeId::from_index(slot(current))) {
                let index = before.index();
                if self.closed[index] || self.visited.is_marked(index) {
                    continue;
                }
                self.visited.mark(index);
                let index_word = word(index);
                if self.label[index] == NO_INDEX {
                    self.touched.push(index_word);
                } else if graph.successors(before).nth(1).is_some() {
                    self.candidates.push(index_word);
                }
                self.label[index] = own;
                self.stack.push(index_word);
            }
        }
    }
}

#[cfg(test)]
mod tests;
