//! Hash-consed tries of the paths of unwind routes.
//!
//! A node stands for the state of the runtime after it entered one funclet:
//! the ways that go on from there. Nodes with the same funclet and the same
//! ways are one node, so two contexts that continue in the same way share one
//! instance of the funclet, and contexts that continue differently do not.

extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use super::{AddressSpace, UnwindEnd, UnwindRoute, UnwindStep};
use crate::identity::{NO_INDEX, word};

/// The position of a node in [`Tries::nodes`].
pub(super) type NodeId = usize;

/// One state of the runtime.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Node<A> {
    /// The funclet that the runtime entered, or `None` for the root of a
    /// route: the protected instruction.
    pub(super) funclet: Option<A>,
    /// The next funclets: the calls before the entry, and the node after it.
    /// Sorted.
    pub(super) edges: Vec<(Vec<u32>, NodeId)>,
    /// The ends: the calls before the end, and the end. Sorted.
    pub(super) ends: Vec<(Vec<u32>, UnwindEnd<A>)>,
    /// The node of the ways that go on when the funclet raised: it has no
    /// funclet of its own.
    pub(super) abandoned: Option<NodeId>,
}

impl<A> Node<A> {
    /// The nodes that this one leads to.
    fn children(&self) -> impl Iterator<Item = NodeId> + '_ {
        let after = self.edges.iter().map(|&(_, child)| child);
        after.chain(self.abandoned)
    }
}

/// All nodes of all routes.
#[derive(Debug)]
pub(super) struct Tries<A> {
    /// The nodes in creation order. A node follows its children.
    pub(super) nodes: Vec<Node<A>>,
    /// The root node of each route, in route order.
    pub(super) roots: Vec<NodeId>,
    /// The ways that end with [`UnwindEnd::Jump`] and run a funclet: the
    /// route, the target, and the node of the first funclet.
    pub(super) jumps: Vec<(usize, A, NodeId)>,
    index: BTreeMap<Node<A>, NodeId>,
}

type Remaining<'p, A> = (&'p [UnwindStep<A>], UnwindEnd<A>);

impl<A: AddressSpace> Tries<A> {
    pub(super) fn build(routes: &[UnwindRoute<A>]) -> Self {
        let mut tries = Self {
            nodes: Vec::new(),
            roots: Vec::with_capacity(routes.len()),
            jumps: Vec::new(),
            index: BTreeMap::new(),
        };
        for (index, route) in routes.iter().enumerate() {
            let mut paths: Vec<Remaining<'_, A>> = Vec::with_capacity(route.paths.len());
            for path in &route.paths {
                let UnwindEnd::Jump(target) = path.end else {
                    paths.push((path.steps.as_slice(), path.end));
                    continue;
                };
                // After the last funclet, control arrives as a way that
                // ends at a handler does.
                let end = UnwindEnd::Handler(target);
                if let Some((UnwindStep::Funclet(first), rest)) = path.steps.split_first() {
                    let node = tries.intern(Some(*first), &[(rest, end)]);
                    tries.jumps.push((index, target, node));
                }
            }
            let root = tries.intern(None, &paths);
            tries.roots.push(root);
        }
        tries
    }

    /// The handlers at which the ways of `node` end.
    pub(super) fn handlers(&self, node: NodeId) -> impl Iterator<Item = A> + '_ {
        self.nodes[node]
            .ends
            .iter()
            .filter_map(|(_, end)| match end {
                UnwindEnd::Handler(address) => Some(*address),
                _ => None,
            })
    }

    /// The nodes that `root` leads to, itself included.
    pub(super) fn reached(&self, root: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        let mut pending = Vec::from([root]);
        let mut seen = BTreeSet::from([root]);
        core::iter::from_fn(move || {
            let node = pending.pop()?;
            for child in self.nodes[node].children() {
                if seen.insert(child) {
                    pending.push(child);
                }
            }
            Some(node)
        })
    }

    /// The first route to reach each node, by node.
    pub(super) fn first_routes(&self) -> Vec<u32> {
        let mut first = vec![NO_INDEX; self.nodes.len()];
        for (route, &root) in self.roots.iter().enumerate() {
            let jumps = self.jumps.iter().filter(|&&(jump, ..)| jump == route);
            let mut pending = Vec::from([root]);
            pending.extend(jumps.map(|&(.., node)| node));
            while let Some(node) = pending.pop() {
                if first[node] != NO_INDEX {
                    continue;
                }
                first[node] = word(route);
                pending.extend(self.nodes[node].children());
            }
        }
        first
    }

    /// Builds the node for the runtime state that has these remaining paths.
    fn intern(&mut self, funclet: Option<A>, paths: &[Remaining<'_, A>]) -> NodeId {
        let mut ends = BTreeSet::new();
        let mut abandoned: Vec<Remaining<'_, A>> = Vec::new();
        let mut groups: BTreeMap<(Vec<u32>, A), Vec<Remaining<'_, A>>> = BTreeMap::new();
        for &(steps, end) in paths {
            if let Some((UnwindStep::Abandoned, rest)) = steps.split_first() {
                abandoned.push((rest, end));
                continue;
            }
            let next = steps
                .iter()
                .enumerate()
                .find_map(|(position, step)| match step {
                    UnwindStep::Funclet(address) => Some((position, *address)),
                    UnwindStep::Call(_) | UnwindStep::Abandoned => None,
                });
            match next {
                None => {
                    ends.insert((calls(steps), end));
                }
                Some((position, address)) => groups
                    .entry((calls(&steps[..position]), address))
                    .or_default()
                    .push((&steps[position + 1..], end)),
            }
        }
        let mut edges: Vec<(Vec<u32>, NodeId)> = groups
            .into_iter()
            .map(|((calls, address), rest)| (calls, self.intern(Some(address), &rest)))
            .collect();
        edges.sort_unstable();
        let abandoned = (!abandoned.is_empty()).then(|| self.intern(None, &abandoned));
        let node = Node {
            funclet,
            edges,
            ends: ends.into_iter().collect(),
            abandoned,
        };
        if let Some(&existing) = self.index.get(&node) {
            return existing;
        }
        let id = self.nodes.len();
        self.nodes.push(node.clone());
        self.index.insert(node, id);
        id
    }
}

/// The tags of the calls in `steps`, in order.
fn calls<A>(steps: &[UnwindStep<A>]) -> Vec<u32> {
    steps
        .iter()
        .filter_map(|step| match step {
            UnwindStep::Call(tag) => Some(*tag),
            UnwindStep::Funclet(_) | UnwindStep::Abandoned => None,
        })
        .collect()
}
