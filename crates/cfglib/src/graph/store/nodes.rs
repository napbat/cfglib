//! Whole-store operations on the node payloads: every slot mutably, a store
//! whose payloads are mapped to another type, an equality that compares the
//! payloads through the caller, and the serialized form with the payloads
//! written through the caller.
//!
//! A container that keeps part of a node's data outside the store, as
//! [`Cfg`](crate::Cfg) keeps its instructions in one list, needs these to
//! read, compare and write a node as the whole it means.

use super::Graph;
use super::id::IdTag;

impl<N, E, NT: IdTag, ET: IdTag> Graph<N, E, NT, ET> {
    /// Every node payload in slot order, removed nodes included.
    pub(crate) fn slots_mut(&mut self) -> impl Iterator<Item = &mut N> {
        self.base_nodes
            .iter_mut()
            .chain(self.delta_nodes.iter_mut())
    }

    /// The store with each node payload, removed nodes included, replaced by
    /// `map` of it, in slot order; edges and identities unchanged. A decoded
    /// document turns its node payloads into the stored ones this way.
    #[cfg(feature = "serde")]
    pub(crate) fn map_nodes<M>(self, mut map: impl FnMut(N) -> M) -> Graph<M, E, NT, ET> {
        let Self {
            base_nodes,
            base_edges,
            out_offsets,
            out_edges,
            in_offsets,
            in_edges,
            delta_nodes,
            delta_edges,
            chains,
            live_nodes,
            live_edges,
            live_node_count,
            live_edge_count,
            relocations,
            edge_tag,
        } = self;
        Graph {
            base_nodes: base_nodes.into_iter().map(&mut map).collect(),
            base_edges,
            out_offsets,
            out_edges,
            in_offsets,
            in_edges,
            delta_nodes: delta_nodes.into_iter().map(map).collect(),
            delta_edges,
            chains,
            live_nodes,
            live_edges,
            live_node_count,
            live_edge_count,
            relocations,
            edge_tag,
        }
    }

    /// Whether the two stores are equal, as the derived equality decides,
    /// with `node_eq` in place of the equality of node payloads.
    pub(crate) fn eq_by_nodes(&self, other: &Self, mut node_eq: impl FnMut(&N, &N) -> bool) -> bool
    where
        E: PartialEq,
    {
        let Self {
            base_nodes,
            base_edges,
            out_offsets,
            out_edges,
            in_offsets,
            in_edges,
            delta_nodes,
            delta_edges,
            chains,
            live_nodes,
            live_edges,
            live_node_count,
            live_edge_count,
            relocations,
            edge_tag: _,
        } = self;
        let mut same_payloads = |ours: &[N], theirs: &[N]| {
            ours.len() == theirs.len()
                && ours
                    .iter()
                    .zip(theirs)
                    .all(|(ours, theirs)| node_eq(ours, theirs))
        };
        *live_node_count == other.live_node_count
            && *live_edge_count == other.live_edge_count
            && *out_offsets == other.out_offsets
            && *out_edges == other.out_edges
            && *in_offsets == other.in_offsets
            && *in_edges == other.in_edges
            && *chains == other.chains
            && *live_nodes == other.live_nodes
            && *live_edges == other.live_edges
            && *relocations == other.relocations
            && *base_edges == other.base_edges
            && *delta_edges == other.delta_edges
            && same_payloads(base_nodes, &other.base_nodes)
            && same_payloads(delta_nodes, &other.delta_nodes)
    }
}

#[cfg(feature = "serde")]
mod format {
    extern crate alloc;

    use alloc::boxed::Box;

    use serde::{Serialize, Serializer};

    use super::super::adjacency::DeltaChains;
    use super::super::edge::EdgeRecord;
    use super::super::liveness::LiveSet;
    use super::super::relocate::Relocations;
    use super::{Graph, IdTag};

    /// The columns of a [`Graph`] as they are written, borrowed, with the
    /// node payloads written through a map. It is the one definition of the
    /// serialized form, and `validate::Stored` reads it back.
    #[derive(Serialize)]
    #[serde(rename = "Graph", bound(serialize = "Nodes: Serialize, E: Serialize"))]
    struct Columns<'g, Nodes, E, NT: IdTag> {
        base_nodes: Nodes,
        base_edges: &'g [EdgeRecord<E, NT>],
        out_offsets: &'g [u32],
        out_edges: &'g [u32],
        in_offsets: &'g [u32],
        in_edges: &'g [u32],
        delta_nodes: Nodes,
        delta_edges: &'g [EdgeRecord<E, NT>],
        chains: &'g DeltaChains,
        live_nodes: &'g LiveSet,
        live_edges: &'g LiveSet,
        live_node_count: usize,
        live_edge_count: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        relocations: &'g Option<Box<Relocations>>,
    }

    /// Node payloads written as a sequence of `map` of each.
    struct Mapped<'g, 'f, N, F>(&'g [N], &'f F);

    impl<'g, N, M: Serialize, F: Fn(&'g N) -> M> Serialize for Mapped<'g, '_, N, F> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.collect_seq(self.0.iter().map(self.1))
        }
    }

    impl<N, E, NT: IdTag, ET: IdTag> Graph<N, E, NT, ET> {
        /// Write the store with `map` of each node payload in its place.
        pub(crate) fn serialize_nodes_with<'g, S: Serializer, M: Serialize>(
            &'g self,
            serializer: S,
            map: impl Fn(&'g N) -> M,
        ) -> Result<S::Ok, S::Error>
        where
            E: Serialize,
        {
            Columns {
                base_nodes: Mapped(&self.base_nodes, &map),
                base_edges: &self.base_edges,
                out_offsets: &self.out_offsets,
                out_edges: &self.out_edges,
                in_offsets: &self.in_offsets,
                in_edges: &self.in_edges,
                delta_nodes: Mapped(&self.delta_nodes, &map),
                delta_edges: &self.delta_edges,
                chains: &self.chains,
                live_nodes: &self.live_nodes,
                live_edges: &self.live_edges,
                live_node_count: self.live_node_count,
                live_edge_count: self.live_edge_count,
                relocations: &self.relocations,
            }
            .serialize(serializer)
        }
    }

    impl<N: Serialize, E: Serialize, NT: IdTag, ET: IdTag> Serialize for Graph<N, E, NT, ET> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            self.serialize_nodes_with(serializer, |node| node)
        }
    }
}
