//! Exact goto-label placement over a structured tree.
//!
//! Labels are applied after the whole walk so only blocks an emitted goto
//! actually targets are wrapped — proactive labeling would force consumers
//! into unstructured fallbacks for transfers that resolved structurally.

extern crate alloc;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use super::super::node::{ControlBody, ControlNode, ControlNodeId};
use super::{Structurer, sole_flow_successor};
use crate::block::BlockId;

/// The block whose emission this node anchors, when it has one.
const fn anchor(node: &ControlNode) -> Option<BlockId> {
    match node {
        ControlNode::Block(span) | ControlNode::Return(span) => Some(span.block()),
        ControlNode::IfThenElse { condition, .. } | ControlNode::Switch { condition, .. } => {
            Some(condition.block())
        }
        ControlNode::Loop { header, .. } => Some(*header),
        _ => None,
    }
}

/// One step of the walk over the tree that places labels.
enum Step {
    /// Visit the statement of `body` at `position`, and the ones after it.
    Statement { body: ControlBody, position: usize },
    /// Wrap the statement of `body` at `position` in the label of `block`.
    Wrap {
        body: ControlBody,
        position: usize,
        block: BlockId,
    },
}

impl<I, E> Structurer<'_, I, E> {
    /// Point each goto to a block without code at the block whose node runs
    /// next on the flow from it, so that a label can name the target.
    ///
    /// Such a block emits no node: a jump that ends a loop's body, a block
    /// that only jumps on, the entry of a `try` whose code starts later. It
    /// raises nothing and leaves by one edge, so a transfer into it is a
    /// transfer to where that edge leads. A goto to the entry of a `try`
    /// enters the `try`, whose label names the first node of its body or,
    /// without one, the entry ([`label_anchor`](Self::label_anchor)).
    ///
    /// The flow can also lead to a block without code that nothing follows,
    /// such as the one after a call that never returns. A transfer into it ends
    /// the function, and no node stands for it. The answer names each such
    /// block that a goto now targets, for [`label_ends`](Self::label_ends).
    pub(super) fn settle_goto_targets(&mut self) -> BTreeSet<BlockId> {
        let pending: Vec<BlockId> = self
            .goto_targets
            .difference(&self.labeled_blocks)
            .copied()
            .filter(|&block| self.instruction_count(block) == 0)
            .collect();
        let mut ends = BTreeSet::new();
        if pending.is_empty() {
            return ends;
        }
        let mut anchored: BTreeSet<BlockId> = self.labeled_blocks.clone();
        let mut entered: BTreeMap<BlockId, BlockId> = BTreeMap::new();
        for &node in self.tables.nodes() {
            let Some(block) = self.label_anchor(node) else {
                continue;
            };
            anchored.insert(block);
            if let ControlNode::TryCatch { entry, .. } = node {
                entered.insert(entry, block);
            }
        }
        let mut settled: BTreeMap<BlockId, BlockId> = BTreeMap::new();
        for target in pending {
            let mut current = target;
            for _ in 0..self.cfg.block_bound() {
                if anchored.contains(&current) || self.do_while_latches.contains(&current) {
                    settled.insert(target, current);
                    break;
                }
                current = match (
                    entered.get(&current),
                    sole_flow_successor(self.cfg, current),
                ) {
                    (Some(&first), _) => first,
                    _ if self.instruction_count(current) != 0 => break,
                    (None, (Some(next), _)) => next,
                    (None, (None, successors)) => {
                        if successors == 0 {
                            settled.insert(target, current);
                            ends.insert(current);
                        }
                        break;
                    }
                };
            }
        }
        settled.retain(|from, to| from != to);
        if settled.is_empty() {
            return ends;
        }
        self.tables.retarget_gotos(&settled);
        for goto in &mut self.report.gotos {
            goto.target = settled.get(&goto.target).copied().unwrap_or(goto.target);
        }
        self.goto_targets = self
            .goto_targets
            .iter()
            .map(|target| settled.get(target).copied().unwrap_or(*target))
            .collect();
        ends
    }

    /// Adds the label of each block of `ends` after the last statement of
    /// `body`, the body of the function: a transfer to it ends the function, as
    /// the end of that body does.
    pub(super) fn label_ends(&mut self, body: ControlBody, ends: BTreeSet<BlockId>) -> ControlBody {
        if ends.is_empty() {
            return body;
        }
        let mut statements = self.tables.body(body).to_vec();
        for block in ends {
            self.labeled_blocks.insert(block);
            let empty = self.tables.seal_ids(&[]);
            statements.push(
                self.tables
                    .push_node(ControlNode::Label { block, body: empty }),
            );
        }
        self.tables.seal_ids(&statements)
    }

    /// Wrap the emission of every block in `pending` with its label, removing
    /// each target as it is anchored. Targets that remain afterwards have no
    /// structured anchor — dangling gotos the caller reports.
    ///
    /// A wrapped node is replaced in its parent's body by a
    /// [`ControlNode::Label`] whose body holds just that node. The label is
    /// then renumbered next to the node it wraps, so children keep lower
    /// handles than their parents; no other handle changes.
    pub(super) fn apply_labels(&mut self, body: ControlBody, pending: &mut BTreeSet<BlockId>) {
        let first_label = self.tables.node_count();
        self.wrap_anchors(body, pending);
        self.tables.settle_labels(first_label);
    }

    /// Walk the statements of `root` and everything below them in order. A
    /// node claims its block before its children do, and is wrapped once
    /// they are done, so an inner anchor never takes a label from an outer
    /// one. Nesting is as deep as the input, so the walk keeps its own stack.
    fn wrap_anchors(&mut self, root: ControlBody, pending: &mut BTreeSet<BlockId>) {
        let mut steps = alloc::vec![Step::Statement {
            body: root,
            position: 0,
        }];
        while let Some(step) = steps.pop() {
            match step {
                Step::Wrap {
                    body,
                    position,
                    block,
                } => {
                    let id = self.tables.body(body)[position];
                    let wrapped = self.label_node(block, id);
                    self.tables.body_mut(body)[position] = wrapped;
                }
                Step::Statement { body, position } => {
                    if position == body.len() || pending.is_empty() {
                        continue;
                    }
                    let id = self.tables.body(body)[position];
                    let node = *self.tables.node(id);
                    let wrap = self
                        .label_anchor(node)
                        .filter(|block| pending.remove(block));
                    // Pushed last-to-first, so the node's children run first,
                    // then its label, then the statements after it.
                    steps.push(Step::Statement {
                        body,
                        position: position + 1,
                    });
                    if let Some(block) = wrap {
                        steps.push(Step::Wrap {
                            body,
                            position,
                            block,
                        });
                    }
                    let children: Vec<ControlBody> = self.tables.child_bodies(node).collect();
                    steps.extend(children.into_iter().rev().map(|child| Step::Statement {
                        body: child,
                        position: 0,
                    }));
                }
            }
        }
    }

    /// The block whose label wraps `node`: the block it anchors, or for a
    /// `try` the block of the statement that its body starts with, through
    /// the `try`s, sequences and labeled blocks that start with it. Entering
    /// a `try` runs that statement first, and a jump may not enter the
    /// body, so its label goes before the `try`. The outermost `try` claims
    /// it, as the walk visits a node before its children. A `try` whose body
    /// starts with no node that runs a block has the label of its entry.
    fn label_anchor(&self, node: ControlNode) -> Option<BlockId> {
        let ControlNode::TryCatch {
            entry, try_body, ..
        } = node
        else {
            return anchor(&node);
        };
        let mut body = try_body;
        loop {
            let Some(&first) = self.tables.body(body).first() else {
                return Some(entry);
            };
            match *self.tables.node(first) {
                ControlNode::TryCatch {
                    try_body: inner, ..
                }
                | ControlNode::Sequence(inner)
                | ControlNode::Labeled { body: inner, .. } => body = inner,
                other => return anchor(&other).or(Some(entry)),
            }
        }
    }

    /// A new label node for `block` whose body is the single node `id`.
    fn label_node(&mut self, block: BlockId, id: ControlNodeId) -> ControlNodeId {
        let body = self.tables.seal_ids(&[id]);
        self.tables.push_node(ControlNode::Label { block, body })
    }
}
