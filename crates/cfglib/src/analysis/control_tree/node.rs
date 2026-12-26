//! The vocabulary of a control tree: node handles, run handles, instruction
//! spans, and node kinds.
//!
//! Nothing here holds an instruction. A leaf names the instructions it stands
//! for with a [`BlockSpan`], a reference into the [`Cfg`](crate::Cfg) the tree
//! was computed from.

use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::ops::Range;

use crate::ProgramPoint;
use crate::block::BlockId;
use crate::dataflow::cfg_view::CfgView;
use crate::edge::EdgeId;
use crate::identity::define_dense_id;
use crate::region::{HandlerKind, HandlerRef};

define_dense_id! {
    /// The handle of one node of a [`ControlTree`](super::ControlTree).
    ///
    /// A handle is a dense index into the tree that produced it, so it sizes
    /// side tables the way [`BlockId`] does. Using it with another tree reads
    /// another tree's node or panics.
    pub struct ControlNodeId(u32);
    display = "node";
    /// Create a handle from a dense zero-based index.
    ///
    /// # Panics
    ///
    /// Panics when `index` exceeds `u32::MAX`.
    from_index = "control tree node index exceeds u32::MAX";
    dense_id;
}

/// A contiguous run of `T` stored in one table of a
/// [`ControlTree`](super::ControlTree) or of an
/// [`SplDecomposition`](super::SplDecomposition).
///
/// A run is a handle, not a slice: the tree's accessors ([`body`], [`cases`],
/// [`handlers`], [`edges`], [`spans`]) and the decomposition's [`children`]
/// turn it into the slice it names. The type parameter keeps a run of nodes
/// from being read as a run of edges, and a run of tree nodes from being read
/// as a run of decomposition nodes. A run is meaningful only for the tree or
/// decomposition that produced it.
///
/// [`body`]: super::ControlTree::body
/// [`cases`]: super::ControlTree::cases
/// [`handlers`]: super::ControlTree::handlers
/// [`edges`]: super::ControlTree::edges
/// [`spans`]: super::ControlTree::spans
/// [`children`]: super::SplDecomposition::children
pub struct ControlRun<T> {
    start: u32,
    len: u32,
    marker: PhantomData<fn() -> T>,
}

/// The ordered children of a node: the statements of one structured body.
pub type ControlBody = ControlRun<ControlNodeId>;

impl<T> ControlRun<T> {
    pub(super) const fn new(start: u32, len: u32) -> Self {
        Self {
            start,
            len,
            marker: PhantomData,
        }
    }

    /// The number of elements in the run.
    #[must_use]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Whether the run has no elements.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// The positions of the run's elements in its table.
    pub(super) const fn range(self) -> Range<usize> {
        let start = self.start as usize;
        start..start + self.len as usize
    }
}

impl<T> Clone for ControlRun<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ControlRun<T> {}

impl<T> PartialEq for ControlRun<T> {
    fn eq(&self, other: &Self) -> bool {
        self.start == other.start && self.len == other.len
    }
}

impl<T> Eq for ControlRun<T> {}

impl<T> Hash for ControlRun<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.start.hash(state);
        self.len.hash(state);
    }
}

impl<T> fmt::Debug for ControlRun<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}..{}", self.start, self.start + self.len)
    }
}

/// A half-open range of the instructions of one block.
///
/// This is the only way a tree names instructions. [`ControlTree::compute`]
/// and its variants produce whole-block spans. Indices are positions in the
/// block's instruction slice, the same positions as
/// [`ProgramPoint::inst_idx`].
///
/// [`ControlTree::compute`]: super::ControlTree::compute
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockSpan {
    block: BlockId,
    start: u32,
    end: u32,
}

impl BlockSpan {
    /// The span of the instructions `start..end` of `block`.
    ///
    /// # Panics
    ///
    /// Panics when `end` exceeds `u32::MAX`.
    pub(super) fn new(block: BlockId, start: usize, end: usize) -> Self {
        debug_assert!(start <= end, "a span ends no earlier than it starts");
        Self {
            block,
            start: u32::try_from(start).expect("instruction index exceeds u32::MAX"),
            end: u32::try_from(end).expect("instruction index exceeds u32::MAX"),
        }
    }

    /// The span of every instruction of `block`, which holds `len` of them.
    pub(super) fn whole(block: BlockId, len: usize) -> Self {
        Self::new(block, 0, len)
    }

    /// The block the instructions belong to.
    #[must_use]
    pub const fn block(self) -> BlockId {
        self.block
    }

    /// The position of the first instruction.
    #[must_use]
    pub const fn start(self) -> usize {
        self.start as usize
    }

    /// The position after the last instruction.
    #[must_use]
    pub const fn end(self) -> usize {
        self.end as usize
    }

    /// The positions of the instructions, as a range of the block's slice.
    #[must_use]
    pub const fn range(self) -> Range<usize> {
        self.start as usize..self.end as usize
    }

    /// The number of instructions in the span.
    #[must_use]
    pub const fn len(self) -> usize {
        (self.end - self.start) as usize
    }

    /// Whether the span holds no instruction.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }

    /// The program point of each instruction of the span, in order.
    pub fn points(self) -> impl ExactSizeIterator<Item = ProgramPoint> {
        self.range().map(move |inst_idx| ProgramPoint {
            block: self.block,
            inst_idx,
        })
    }

    /// The instructions of the span, read from the graph the tree was
    /// computed from.
    ///
    /// # Panics
    ///
    /// Panics when `graph` is not the graph the tree was computed from, or
    /// has changed since: the block must exist and hold at least
    /// [`end`](Self::end) instructions.
    #[must_use]
    pub fn instructions<G: CfgView>(self, graph: &G) -> &[G::Inst] {
        &graph.instructions(self.block)[self.range()]
    }
}

/// The recognized control shape of one [`ControlNode::Loop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopKind {
    /// No recognized pre- or post-test; iteration ends only through an
    /// inner `Break`, `Return`, or `Goto`.
    Endless,

    /// Pre-tested loop (`while`): every iteration enters at the header,
    /// runs the straight-line condition chain, and exits along one
    /// conditional arm.
    While {
        /// The condition chain in execution order: the header first, then
        /// each block of the straight line, ending with the block that holds
        /// the conditional branch. The spans cover whole blocks. Read them
        /// with [`ControlTree::spans`](super::ControlTree::spans).
        condition: ControlRun<BlockSpan>,
        /// Whether the `ConditionalTrue` edge leaves the loop (a source
        /// `while (!c)` shape); `false` means the true edge iterates.
        exit_on_true: bool,
    },

    /// Post-tested loop (`do/while`): the latch evaluates its condition after
    /// every iteration and either returns to the header or exits.
    DoWhile {
        /// The latch block, as a whole-block span ending in the conditional
        /// branch. For a single-block loop this is the header itself and the
        /// body is empty.
        latch: BlockSpan,
        /// Whether the `ConditionalTrue` edge returns to the header.
        continue_on_true: bool,
    },
}

/// A single non-finally handler arm inside a [`ControlNode::TryCatch`].
///
/// [`Self::kind`] distinguishes catch, catch-all, fault, and filter arms.
/// Finally handlers have no arm: their bodies are joined into
/// [`ControlNode::TryCatch::finally_body`]. Consumer handler metadata (catch
/// types, ordering) stays in consumer-keyed side tables
/// such as [`HandlerMetadata`](crate::HandlerMetadata), addressed by
/// [`Self::handler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatchHandler {
    /// Stable identity of the source CFG handler.
    pub handler: HandlerRef,
    /// The entry block of the handler.
    pub entry: BlockId,
    /// Exact catch, catch-all, fault, or filter classification.
    pub kind: HandlerKind,
    /// The predicate of a [`HandlerKind::Filter`] arm, and empty for every other
    /// kind. It holds the blocks that ordinary flow reaches from the filter
    /// block; it stays empty when that code is part of another construct.
    pub filter: ControlBody,
    /// The body of the handler.
    pub body: ControlBody,
}

/// A single case arm inside a [`ControlNode::Switch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwitchCase {
    /// The case block of the CFG.
    pub block: BlockId,
    /// The dispatch edges selecting this arm, in dispatch order. Case-key
    /// metadata lives on the caller's edge payloads, so a consumer recovers
    /// exact keys through [`Cfg::edge`](crate::Cfg::edge). Read them with
    /// [`ControlTree::edges`](super::ControlTree::edges).
    pub edges: ControlRun<EdgeId>,
    /// The complete body of this case arm, beginning with the case block's
    /// own instructions.
    pub body: ControlBody,
}

/// One node of a [`ControlTree`](super::ControlTree).
///
/// A node is a small `Copy` record. Its children are [`ControlBody`] runs and
/// its instructions are [`BlockSpan`]s, so the tree stays a flat arena and
/// holds no instruction of the CFG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlNode {
    /// A basic block's instructions — a leaf. A block without instructions
    /// has no node.
    Block(BlockSpan),

    /// A linear sequence of statements executed one after another.
    Sequence(ControlBody),

    /// A conditional branch (`if / else`).
    IfThenElse {
        /// The condition block's instructions; the last one is the branch.
        condition: BlockSpan,
        /// The "true" arm.
        then_body: ControlBody,
        /// The "false" arm (empty if there's no `else`).
        else_body: ControlBody,
    },

    /// A loop, classified as pre-tested, post-tested, or endless.
    Loop {
        /// The loop header block in the CFG.
        header: BlockId,
        /// The recognized loop shape and its condition.
        kind: LoopKind,
        /// The body of the loop.
        body: ControlBody,
    },

    /// A multi-way branch (`switch / case`).
    Switch {
        /// The dispatch block's instructions; the last one is the dispatch.
        condition: BlockSpan,
        /// The individual case arms.
        cases: ControlRun<SwitchCase>,
        /// The arm taken when no case matches (empty when the default
        /// transfers straight to the switch continuation).
        default_body: ControlBody,
        /// The dispatch edge taken when no case matches, when one exists.
        /// Case-key metadata lives on the caller's edge payloads.
        default_edge: Option<EdgeId>,
    },

    /// Break out of an enclosing loop or [`ControlNode::Labeled`] block. A
    /// `switch` is not a break target: the structurer ends a case arm at the
    /// switch's merge, so a `break` leaves a loop or a labeled block, even
    /// from inside a case.
    Break {
        /// The construct being left. `None` breaks the innermost loop.
        /// `Some(block)` names the innermost enclosing loop whose header is
        /// `block`, a multi-level break, with the loop wrapped in a
        /// [`ControlNode::Label`] for the same block; or the innermost
        /// enclosing [`ControlNode::Labeled`] block whose `exit` is `block`,
        /// where control goes on at the code of `block` after it. A labeled
        /// block that ends at a block never holds the loop that block heads,
        /// nor the reverse, so the name is never ambiguous.
        label: Option<BlockId>,
    },

    /// Continue to a loop's continue point (its header, or a post-tested
    /// loop's condition).
    Continue {
        /// The header of the enclosing loop being continued, for a
        /// multi-level continue; `None` continues the innermost loop.
        label: Option<BlockId>,
    },

    /// Return / terminate: the instructions of a block without successors,
    /// including the return itself.
    Return(BlockSpan),

    /// The label of a block: the target of a [`ControlNode::Goto`], or of a
    /// multi-level `break` or `continue` of a loop.
    ///
    /// A goto label wraps the node that runs its block, and the goto
    /// transfers to the start of that node. When that node starts a `try`
    /// body, the label wraps the outermost such `try` instead: a jump may not
    /// enter a `try` body, and entering the `try` runs that node first. The
    /// label names the entry of the `try` when its body starts with no node
    /// that runs a block. A
    /// handler that resumes at the code its `try` starts with, as an SEH
    /// filter that continues execution at the faulting instruction does,
    /// jumps back to the `try`. A loop label wraps exactly the
    /// loop whose header it names. A merge node that forward transfers reach
    /// from several arms has a [`ControlNode::Labeled`] block instead. A label
    /// with an empty body at the end of the tree names a block without
    /// instructions that nothing follows: a transfer to it ends the function.
    Label {
        /// The block the label names.
        block: BlockId,
        /// Body following the label.
        body: ControlBody,
    },

    /// A labeled block (`exit: { ... }`): its body runs, and a
    /// [`ControlNode::Break`] whose label is `exit` leaves it from anywhere
    /// inside, as running off the end of the body does. Either way control
    /// goes on after the block, where the enclosing body holds the code of
    /// `exit`.
    ///
    /// `exit` is a merge node: forward edges from two or more blocks enter
    /// it. It follows a labeled block in the body of the construct of its
    /// immediate dominator, in reverse postorder (Ramsey, "Beyond Relooper",
    /// ICFP 2022). The structurer leaves out a labeled block that no `break`
    /// names. This mirrors HLIL's
    /// [`StmtShape::Labeled`](crate::ir::hlil::StmtShape::Labeled) group
    /// that a `break` leaves.
    ///
    /// The same block can also carry a [`ControlNode::Label`]: a loop it
    /// heads may be the target of a multi-level jump, and a second entry into
    /// an irreducible loop may be a goto to it. A consumer that names labels
    /// after blocks gives the two kinds distinct names.
    Labeled {
        /// The block whose code follows the labeled block, and the label the
        /// breaks that leave it name.
        exit: BlockId,
        /// The statements of the labeled block.
        body: ControlBody,
    },

    /// An unconditional transfer to the [`ControlNode::Label`] of `target`.
    ///
    /// A transfer has no structured form in three cases. One enters an
    /// irreducible loop at a block other than the one the walk entered it at,
    /// which reaches code already emitted
    /// ([`GotoReason::RevisitedTarget`](super::GotoReason::RevisitedTarget)).
    /// One leaves the bound of a `try` body, a handler, or a loop for code the
    /// construct may not hold
    /// ([`GotoReason::BoundaryEscape`](super::GotoReason::BoundaryEscape)).
    /// And code that only the completeness sweep reaches, such as the later
    /// successors of a block that leaves by several edges without a branch,
    /// jumps back into emitted code (`RevisitedTarget` again). Every other
    /// forward transfer is code in place or a `break` to a
    /// [`ControlNode::Labeled`] block, and every back edge is a `continue`, so
    /// the tree of a reducible graph without exception regions whose blocks
    /// branch by a true/false pair or by switch cases has no goto. The
    /// [`StructuringReport`](super::StructuringReport) lists each goto with
    /// its reason.
    ///
    /// # Examples
    ///
    /// ```
    /// use cfglib::{Cfg, ControlNode, ControlTree, EdgeKind, GotoReason};
    ///
    /// // A loop with two entries: the entry branches to `a` and to `b`, and
    /// // each of them leads to the other. No order of the two avoids a goto.
    /// let mut cfg = Cfg::<&str>::new();
    /// let a = cfg.new_block();
    /// let b = cfg.new_block();
    /// let exit = cfg.new_block();
    /// cfg.block_mut(cfg.entry()).push("test");
    /// cfg.block_mut(a).push("a");
    /// cfg.block_mut(b).push("b");
    /// cfg.block_mut(exit).push("done");
    /// cfg.add_edge(cfg.entry(), a, EdgeKind::ConditionalTrue);
    /// cfg.add_edge(cfg.entry(), b, EdgeKind::ConditionalFalse);
    /// cfg.add_edge(a, b, EdgeKind::Jump);
    /// cfg.add_edge(b, a, EdgeKind::ConditionalTrue);
    /// cfg.add_edge(b, exit, EdgeKind::ConditionalFalse);
    ///
    /// let tree = ControlTree::compute(&cfg);
    /// let gotos = &tree.report().gotos;
    /// assert_eq!(gotos.len(), 1);
    /// assert_eq!(gotos[0].reason, GotoReason::RevisitedTarget);
    /// assert!(tree.preorder().any(|id| matches!(
    ///     tree.node(id),
    ///     ControlNode::Goto { target } if *target == gotos[0].target
    /// )));
    /// ```
    Goto {
        /// The block whose [`ControlNode::Label`] the goto transfers to.
        target: BlockId,
    },

    /// A try region with catch, filter, fault, and/or finally handlers.
    TryCatch {
        /// The first protected block, at which flow enters the `try`. The
        /// body holds no node for it when it has no instructions.
        entry: BlockId,
        /// The protected body (try block).
        try_body: ControlBody,
        /// Handler arms.
        handlers: ControlRun<CatchHandler>,
        /// Finally body (empty if no finally).
        finally_body: ControlBody,
    },
}
