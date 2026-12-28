//! Structural fidelity reporting for control-tree structuring.

extern crate alloc;
use alloc::vec::Vec;

use crate::block::BlockId;
use crate::region::RegionId;

/// Why one [`ControlNode::Goto`](super::ControlNode::Goto) was emitted.
///
/// A forward transfer to code that two or more arms reach is a `break` out
/// of a [`ControlNode::Labeled`](super::ControlNode::Labeled) block, and a
/// back edge is a `continue`, so the tree of a reducible graph without
/// exception regions has no goto for either reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GotoReason {
    /// A transfer left the enclosing structural bound (a try body, a
    /// declared handler extent, or a natural-loop body) for code the
    /// construct may not hold: code another region names, or code outside a
    /// loop that more than the loop reaches and that no enclosing labeled
    /// block or loop places.
    BoundaryEscape,
    /// A transfer re-entered a block the structured walk already emitted: an
    /// entry into an irreducible loop at a block the walk did not enter it
    /// at, or a jump back from code that only the completeness sweep reaches,
    /// such as the later successors of a block that leaves by several edges
    /// without a branch (a frontend's implicit early exit).
    RevisitedTarget,
}

/// One emitted goto and the structural reason it was required.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GotoDiagnostic {
    /// The block the goto targets.
    pub target: BlockId,
    /// Why structured flow could not represent the transfer.
    pub reason: GotoReason,
}

/// Exactly which parts of a structuring degraded to unstructured flow.
///
/// Every [`ControlTree`](super::ControlTree) carries the report of the run
/// that computed it, read with [`ControlTree::report`](super::ControlTree::report).
/// Consumers use it to decide between structured emission and a
/// lower-level fallback per construct — and to attach precise diagnostics —
/// instead of inferring fidelity from the shape of the returned tree. A
/// labeled block and the breaks that leave it are structured flow, which the
/// report does not list.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StructuringReport {
    /// Every emitted goto in emission order.
    pub gotos: Vec<GotoDiagnostic>,
    /// Blocks emitted by the completeness sweep rather than the structured
    /// walk: goto targets, handler pads reached only through exception edges,
    /// and code only a handler owns, such as a filter funclet.
    pub swept_blocks: Vec<BlockId>,
    /// Regions left as ordinary control flow, so the tree holds no `try` for
    /// them: a handler extent was unknown, an enclosing structured region at
    /// the same anchor shadowed the region, or no single `try` could hold its
    /// protected code (ordinary flow enters it at more than one block, part of
    /// it is a loop's test block or lies outside the enclosing loop).
    pub unstructured_regions: Vec<RegionId>,
    /// Goto targets whose label could not be attached to any emitted node;
    /// the tree contains a dangling goto and the consumer should fall back.
    ///
    /// A label attaches to the node that emits its block: a leaf, a branch or
    /// dispatch, a loop header, or the entry of a `try`. A block with no
    /// instructions has no such node, so a goto to it names the block that
    /// its flow leads to. A post-tested loop whose latch a goto targets is
    /// demoted to an endless loop with an explicit branch, so its latch is
    /// labeled. A target stays here when a pre-tested loop keeps it only in
    /// its condition chain past the header, or when a block without
    /// instructions leads to such a test or to several blocks. One that leads
    /// to no block ends the function, so its label stands at the end of the
    /// tree. A goto to any other block is always labeled.
    pub unresolved_labels: Vec<BlockId>,
}

impl StructuringReport {
    /// Returns whether every transfer was represented structurally.
    #[must_use]
    pub fn is_fully_structured(&self) -> bool {
        self.gotos.is_empty()
            && self.unstructured_regions.is_empty()
            && self.unresolved_labels.is_empty()
    }
}
