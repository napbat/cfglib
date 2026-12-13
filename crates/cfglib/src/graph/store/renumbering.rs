//! Old-to-new identities produced by one compaction.

extern crate alloc;

use alloc::vec::Vec;
use core::marker::PhantomData;

use super::id::{EdgeTag, Id, IdTag, NodeTag};
use crate::identity::{NO_INDEX, word};

/// One axis of a [`Renumbering`]: either the identity over `0..len` (stored
/// without allocating a table) or an explicit old-to-new map.
#[derive(Debug, Clone)]
pub(super) enum AxisMap {
    /// Every slot in `0..len` kept its own number.
    Identity(usize),
    /// Per-slot new number, or [`NO_INDEX`] when the slot did not survive.
    Table(Vec<u32>),
}

impl AxisMap {
    /// Number of old slots covered by this axis.
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Identity(len) => *len,
            Self::Table(table) => table.len(),
        }
    }

    /// Borrow the explicit mapping table when this axis is not stored as the
    /// identity.
    pub(super) fn as_table(&self) -> Option<&[u32]> {
        match self {
            Self::Identity(_) => None,
            Self::Table(table) => Some(table),
        }
    }

    /// Raw new slot for `old`, or [`NO_INDEX`] when removed or out of range.
    pub(super) fn get_raw(&self, old: usize) -> u32 {
        match self {
            Self::Identity(len) => {
                if old < *len {
                    word(old)
                } else {
                    NO_INDEX
                }
            }
            Self::Table(table) => table.get(old).copied().unwrap_or(NO_INDEX),
        }
    }

    fn translate<T: IdTag>(&self, old: usize) -> Option<Id<T>> {
        match self {
            Self::Identity(len) => (old < *len).then(|| Id::from_index(old)),
            Self::Table(table) => {
                let new = *table.get(old)?;
                if new == NO_INDEX {
                    return None;
                }
                Some(Id::from_raw(new))
            }
        }
    }

    fn is_identity(&self) -> bool {
        match self {
            Self::Identity(_) => true,
            Self::Table(table) => is_identity_axis(table),
        }
    }

    /// Chase every number of `self` through `next`, in place.
    fn compose(&mut self, next: &Self) {
        match (self, next) {
            (this @ Self::Identity(_), Self::Identity(second_len)) => {
                let Self::Identity(first_len) = *this else {
                    unreachable!("matched Identity arm")
                };
                if first_len <= *second_len {
                    return;
                }
                let mut table = Vec::with_capacity(first_len);
                table.extend((0..*second_len).map(word));
                table.resize(first_len, NO_INDEX);
                *this = Self::Table(table);
            }
            (this @ Self::Identity(_), Self::Table(second)) => {
                let Self::Identity(first_len) = *this else {
                    unreachable!("matched Identity arm")
                };
                let shared = first_len.min(second.len());
                let mut table = Vec::with_capacity(first_len);
                table.extend_from_slice(&second[..shared]);
                table.resize(first_len, NO_INDEX);
                *this = Self::Table(table);
            }
            (Self::Table(first), Self::Identity(second_len)) => {
                for number in first {
                    if *number != NO_INDEX && (*number as usize) >= *second_len {
                        *number = NO_INDEX;
                    }
                }
            }
            (Self::Table(first), Self::Table(second)) => {
                compose_axis(first, second);
            }
        }
    }
}

impl PartialEq for AxisMap {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Identity(left), Self::Identity(right)) => left == right,
            (Self::Table(left), Self::Table(right)) => left == right,
            (Self::Identity(len), Self::Table(table))
            | (Self::Table(table), Self::Identity(len)) => {
                table.len() == *len && is_identity_axis(table)
            }
        }
    }
}

impl Eq for AxisMap {}

/// Every old identity's replacement after one compaction.
///
/// Named for what it is: compaction assigns new dense numbers, and this is
/// the numbering. It is total over the old slot space rather than sparse like
/// [`Rewrite`](crate::Rewrite) — a compaction touches every identity,
/// so a lookup is an array read, not a tree descent, and "absent" can mean
/// only one thing: the entity was removed.
///
/// Renumberings [`compose`](Self::compose), so a consumer holding identities
/// from before several compactions folds them into one lookup instead of
/// replaying each step.
///
/// A [`compact`](super::Graph::compact) renumbering keeps relative order for
/// edges: a lower old identity gets a lower new one. It keeps it for nodes
/// too under [`NodeOrder::Insertion`](super::NodeOrder::Insertion), and may
/// map them to any order under every other [`NodeOrder`](super::NodeOrder);
/// every lookup, and [`compose`](Self::compose), works the same for all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Renumbering<NT: IdTag = NodeTag, ET: IdTag = EdgeTag> {
    nodes: AxisMap,
    edges: AxisMap,
    tags: PhantomData<fn() -> (NT, ET)>,
}

impl<NT: IdTag, ET: IdTag> Renumbering<NT, ET> {
    pub(super) const fn from_axes(nodes: AxisMap, edges: AxisMap) -> Self {
        Self {
            nodes,
            edges,
            tags: PhantomData,
        }
    }

    /// An identity renumbering over `0..nodes` and `0..edges`, allocating
    /// nothing.
    pub(super) const fn identity(nodes: usize, edges: usize) -> Self {
        Self::from_axes(AxisMap::Identity(nodes), AxisMap::Identity(edges))
    }

    /// The new identity of an old node, or `None` when it did not survive.
    ///
    /// An identity minted after the compaction this describes is also `None`:
    /// it has no old numbering to translate.
    #[must_use]
    pub fn node(&self, old: Id<NT>) -> Option<Id<NT>> {
        self.nodes.translate(old.index())
    }

    /// The new identity of an old edge, or `None` when it did not survive.
    #[must_use]
    pub fn edge(&self, old: Id<ET>) -> Option<Id<ET>> {
        self.edges.translate(old.index())
    }

    /// Fold `next`, which renumbered the result of this one, into this
    /// renumbering: afterwards it maps this renumbering's old identities to
    /// `next`'s new ones.
    ///
    /// # Examples
    ///
    /// ```
    /// use cfglib::{Graph, NodeOrder};
    ///
    /// let mut graph = Graph::<&'static str, ()>::new();
    /// let first = graph.add_node("first");
    /// let second = graph.add_node("second");
    /// graph.remove_node(first);
    ///
    /// let mut renumbering = graph.compact(NodeOrder::Insertion);
    /// renumbering.compose(&graph.compact(NodeOrder::Insertion));
    /// assert_eq!(renumbering.node(first), None);
    /// assert_eq!(graph.node(renumbering.node(second).unwrap()), &"second");
    /// ```
    pub fn compose(&mut self, next: &Self) {
        self.nodes.compose(&next.nodes);
        self.edges.compose(&next.edges);
    }

    /// Every old node slot with its new identity, or `None` when it did not
    /// survive, in old identity order.
    pub(crate) fn node_mappings(&self) -> impl Iterator<Item = (Id<NT>, Option<Id<NT>>)> + '_ {
        mappings(&self.nodes)
    }

    /// Every old edge slot with its new identity, or `None` when it did not
    /// survive, in old identity order.
    pub(crate) fn edge_mappings(&self) -> impl Iterator<Item = (Id<ET>, Option<Id<ET>>)> + '_ {
        mappings(&self.edges)
    }

    /// Whether every covered identity kept its number.
    ///
    /// For a [`compact`](super::Graph::compact) renumbering in
    /// [`NodeOrder::Insertion`](super::NodeOrder::Insertion) this is true
    /// exactly when nothing was removed: a removed entity has no new number,
    /// even when it was the last slot and nothing moved down behind it. A
    /// compaction that only folded the delta into the base removes nothing,
    /// and is the identity. Under any other order every surviving node must
    /// also have kept its number.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.nodes.is_identity() && self.edges.is_identity()
    }
}

fn mappings<T: IdTag>(mapping: &AxisMap) -> impl Iterator<Item = (Id<T>, Option<Id<T>>)> + '_ {
    (0..mapping.len()).map(|old| (Id::from_index(old), mapping.translate(old)))
}

/// Chase every number of `first` through `second`, in place.
fn compose_axis(first: &mut [u32], second: &[u32]) {
    for number in first {
        if *number != NO_INDEX {
            *number = second.get(*number as usize).copied().unwrap_or(NO_INDEX);
        }
    }
}

fn is_identity_axis(mapping: &[u32]) -> bool {
    mapping
        .iter()
        .enumerate()
        .all(|(old, &new)| u32::try_from(old).is_ok_and(|old| old == new))
}
