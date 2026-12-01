//! Control-tree structuring: the structured form of a control-flow graph.
//!
//! [`ControlTree::compute`] reads a [`Cfg`](crate::Cfg) and produces a tree of
//! `if / else`, loops, `switch`, `try / catch`, and linear sequences. This is
//! the core of what a decompiler does with a flat graph.
//!
//! # A fact about the graph
//!
//! The tree holds no instruction. A leaf names the instructions it stands for
//! with a [`BlockSpan`], and every other reference is a
//! [`BlockId`](crate::BlockId), an [`EdgeId`](crate::EdgeId), a
//! [`RegionId`](crate::RegionId), or a [`ProgramPoint`](crate::ProgramPoint).
//! It is a fact about the graph, in the way [`DominatorTree`](crate::DominatorTree)
//! and [`LoopForest`](crate::LoopForest) are, so the tree needs no
//! copy of the instruction type. A consumer that lifts to a higher IR walks the
//! tree and reads each leaf's instructions from its own graph.
//!
//! The nodes live in one flat arena: [`ControlTree::node`] turns a
//! [`ControlNodeId`] into a [`ControlNode`], and each body of statements is a
//! [`ControlBody`] run read with [`ControlTree::body`]. Traversal is
//! [`ControlTree::preorder`], a [`ControlVisitor`] driven by
//! [`ControlTree::walk`], and [`ControlTree::for_each_instruction`] for the
//! instructions in program-structure order.
//! [`ControlTree::write_pseudocode`] prints the tree, with the instruction text
//! supplied by the caller.
//!
//! # What is reported
//!
//! [`ControlTree::report`] reads the [`StructuringReport`] of the run, which
//! lists exactly which transfers fell back to a `Goto` ([`GotoDiagnostic`],
//! [`GotoReason`]), which blocks only the completeness sweep reached, which
//! exception regions stayed ordinary flow, and which goto labels found no
//! anchor. A reducible graph without exception regions whose blocks branch by
//! a true/false pair or by switch cases has no goto: what remains are second
//! entries into irreducible loops, transfers that leave the bound of a `try`,
//! a handler, or a loop, and jumps back into emitted code from code that only
//! the completeness sweep reaches, such as the later successors of a block
//! that leaves by several edges without a branch. No owned code is dropped: the
//! tree holds the blocks the entry reaches and the blocks a handler owns, a
//! dead catch pad among them. A protected block the entry cannot reach is
//! dead code and is dropped.
//!
//! # Variants
//!
//! [`ControlTree::compute_treating_empty`] structures the graph as
//! if some blocks held no instructions, for a lifter that has already decided
//! that a block's only instruction is a transfer the structure expresses.
//!
//! # Decomposition
//!
//! [`SplDecomposition::compute`] turns a tree without gotos, labels, labeled
//! blocks, `try` regions, multi-level jumps and early returns into a
//! [`SplDecomposition`]: the parse tree of the graph's blocks under the
//! grammar of structured goto-free programs, for dynamic programs that run
//! over it, with a [`PathDecomposition`] of bounded width.
//!
//! # Merge points
//!
//! A branch or switch rejoins at the immediate post-dominator of its block. A
//! region that no path leaves has no exit, so the post-dominator tree cuts it
//! and a branch with an arm that never exits has no merge point. Any other
//! block that two or more arms reach is a merge node: it follows the
//! construct of its immediate dominator after a [`ControlNode::Labeled`]
//! block, and the arms `break` out of that block to reach it (Ramsey, "Beyond
//! Relooper", ICFP 2022). See [`ControlTree::compute`] for what that means
//! for the shape of the tree.
//!
//! # Examples
//!
//! ```
//! use cfglib::{Cfg, ControlNode, ControlTree, EdgeKind};
//!
//! // entry: test; --true--> then; --false--> merge; then --> merge
//! let mut cfg = Cfg::<&str>::new();
//! let then_block = cfg.new_block();
//! let merge = cfg.new_block();
//! cfg.block_mut(cfg.entry()).push("test");
//! cfg.block_mut(then_block).push("then");
//! cfg.block_mut(merge).push("merge");
//! cfg.add_edge(cfg.entry(), then_block, EdgeKind::ConditionalTrue);
//! cfg.add_edge(cfg.entry(), merge, EdgeKind::ConditionalFalse);
//! cfg.add_edge(then_block, merge, EdgeKind::Fallthrough);
//!
//! let tree = ControlTree::compute(&cfg);
//! assert!(tree.report().is_fully_structured());
//!
//! let text = tree
//!     .to_pseudocode(|sink, point| {
//!         sink.write_str(cfg.block(point.block).instructions()[point.inst_idx])
//!     })
//!     .unwrap();
//! assert_eq!(text, "if (test) {\n    then\n}\nmerge\n");
//! assert!(tree
//!     .preorder()
//!     .any(|id| matches!(tree.node(id), ControlNode::IfThenElse { .. })));
//! ```

mod display;
mod node;
mod report;
mod spl;
mod structure;
mod tree;
mod walk;

#[cfg(test)]
mod tests;

pub use node::{
    BlockSpan, CatchHandler, ControlBody, ControlNode, ControlNodeId, ControlRun, LoopKind,
    SwitchCase,
};
pub use report::{GotoDiagnostic, GotoReason, StructuringReport};
pub use spl::{PathDecomposition, SplDecomposition, SplError, SplNode, SplNodeId};
pub use tree::{ChildBodies, ControlTree};
pub use walk::{ControlDescent, ControlVisitor, Preorder};
