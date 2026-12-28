//! Demoting `DoWhile` loops whose latch is targeted by a `Goto` into
//! `Endless` loops with an explicit, labelable exit test.
//!
//! `ControlNode::Loop` anchors only its `header`, never its `DoWhile` `latch`,
//! so a `Goto` targeting `latch` from outside the loop (for example from an
//! irreducible or handler-bound path) would otherwise leave `latch` in
//! `StructuringReport::unresolved_labels`. Rewriting those loops to `Endless`
//! with an explicit `IfThenElse { condition: latch, .. }` at the bottom gives
//! `apply_labels` a normal statement anchor for `latch` while preserving
//! exact execution semantics.

extern crate alloc;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use super::super::node::{BlockSpan, ControlBody, ControlNode, ControlNodeId, LoopKind};
use super::super::tree::Tables;
use super::Structurer;
use crate::block::BlockId;

/// One step of the iterative DFS that rewrites targeted `DoWhile` loops.
enum Step {
    /// Visit statement `position` of `body`, and those after it.
    Body { body: ControlBody, position: usize },
    /// Finish leaving a `Loop` node once its body has been visited.
    LeaveLoop {
        loop_id: ControlNodeId,
        header: BlockId,
        prev_header_slot: Option<usize>,
        demote: Option<(BlockSpan, bool, ControlBody)>,
    },
}

/// Tracking state for one enclosing loop during the rewrite walk.
struct OpenLoop {
    /// The latch block when this loop is being demoted to `Endless`.
    demote_latch: Option<BlockId>,
    /// Whether any `Continue` inside the body was rewritten to break to the
    /// demoted loop's latch via a `Labeled` wrapper around the body.
    used_labeled: bool,
}

/// Working state of one demotion walk over `Tables`.
struct DemoteWalk<'a> {
    tables: &'a mut Tables,
    pending: &'a BTreeSet<BlockId>,
    inserted_before: BTreeMap<usize, Vec<ControlNodeId>>,
    open_loops: Vec<OpenLoop>,
    open_by_header: BTreeMap<BlockId, usize>,
    steps: Vec<Step>,
}

impl DemoteWalk<'_> {
    fn run(&mut self) {
        while let Some(step) = self.steps.pop() {
            match step {
                Step::Body { body, position } => self.step_body(body, position),
                Step::LeaveLoop {
                    loop_id,
                    header,
                    prev_header_slot,
                    demote,
                } => self.leave_loop(loop_id, header, prev_header_slot, demote),
            }
        }
    }

    fn step_body(&mut self, body: ControlBody, position: usize) {
        if position == body.len() {
            return;
        }
        self.steps.push(Step::Body {
            body,
            position: position + 1,
        });
        let id = self.tables.body(body)[position];
        let node = *self.tables.node(id);
        match node {
            ControlNode::Continue { label } => {
                let target_slot = match label {
                    None => self.open_loops.len().checked_sub(1),
                    Some(header) => self.open_by_header.get(&header).copied(),
                };
                if let Some(slot) = target_slot
                    && let Some(latch_block) = self.open_loops[slot].demote_latch
                {
                    self.open_loops[slot].used_labeled = true;
                    *self.tables.node_mut(id) = ControlNode::Break {
                        label: Some(latch_block),
                    };
                }
            }
            ControlNode::Loop {
                header,
                kind,
                body: loop_body,
            } => {
                let demote = match kind {
                    LoopKind::DoWhile {
                        latch,
                        continue_on_true,
                    } if latch.block() != header && self.pending.contains(&latch.block()) => {
                        Some((latch, continue_on_true, loop_body))
                    }
                    _ => None,
                };
                let slot = self.open_loops.len();
                self.open_loops.push(OpenLoop {
                    demote_latch: demote.map(|(latch, _, _)| latch.block()),
                    used_labeled: false,
                });
                let prev_header_slot = self.open_by_header.insert(header, slot);
                self.steps.push(Step::LeaveLoop {
                    loop_id: id,
                    header,
                    prev_header_slot,
                    demote,
                });
                self.steps.push(Step::Body {
                    body: loop_body,
                    position: 0,
                });
            }
            other => {
                let children: Vec<ControlBody> = self.tables.child_bodies(other).collect();
                self.steps
                    .extend(children.into_iter().rev().map(|child| Step::Body {
                        body: child,
                        position: 0,
                    }));
            }
        }
    }

    fn leave_loop(
        &mut self,
        loop_id: ControlNodeId,
        header: BlockId,
        prev_header_slot: Option<usize>,
        demote: Option<(BlockSpan, bool, ControlBody)>,
    ) {
        let open = self
            .open_loops
            .pop()
            .expect("every entered loop matches a LeaveLoop step");
        match prev_header_slot {
            Some(prev) => {
                self.open_by_header.insert(header, prev);
            }
            None => {
                self.open_by_header.remove(&header);
            }
        }
        let Some((latch, continue_on_true, orig_body)) = demote else {
            return;
        };
        let latch_block = latch.block();
        let mut added = Vec::with_capacity(4);
        let mut body_nodes = if open.used_labeled {
            let labeled = self.tables.push_node(ControlNode::Labeled {
                exit: latch_block,
                body: orig_body,
            });
            added.push(labeled);
            alloc::vec![labeled]
        } else {
            self.tables.body(orig_body).to_vec()
        };
        let cont = self.tables.push_node(ControlNode::Continue { label: None });
        let brk = self.tables.push_node(ControlNode::Break { label: None });
        added.push(cont);
        added.push(brk);
        let (then_node, else_node) = if continue_on_true {
            (cont, brk)
        } else {
            (brk, cont)
        };
        let then_body = self.tables.seal_ids(&[then_node]);
        let else_body = self.tables.seal_ids(&[else_node]);
        let test = self.tables.push_node(ControlNode::IfThenElse {
            condition: latch,
            then_body,
            else_body,
        });
        added.push(test);
        body_nodes.push(test);
        let new_body = self.tables.seal_ids(&body_nodes);
        *self.tables.node_mut(loop_id) = ControlNode::Loop {
            header,
            kind: LoopKind::Endless,
            body: new_body,
        };
        self.inserted_before.insert(loop_id.index(), added);
    }
}

impl<I, E> Structurer<'_, I, E> {
    /// Rewrite every `DoWhile` loop whose latch (distinct from its header) is
    /// in `pending` into an `Endless` loop ending in a labelable
    /// `IfThenElse { condition: latch, .. }`.
    ///
    /// Runs in `O(|pending| log |do_whiles|)` (and `O(1)` when either set is
    /// empty) in the common case where no `DoWhile` latch is targeted, and in
    /// one linear `O(|nodes| + |bodies|)` iterative pass with linear splice
    /// renumbering when demotion is needed.
    pub(super) fn demote_targeted_do_whiles(
        &mut self,
        root_body: ControlBody,
        pending: &BTreeSet<BlockId>,
    ) {
        if pending.is_empty()
            || self.do_while_latches.is_empty()
            || !pending.iter().any(|b| self.do_while_latches.contains(b))
        {
            return;
        }
        let first_new = self.tables.node_count();
        let mut walk = DemoteWalk {
            tables: &mut self.tables,
            pending,
            inserted_before: BTreeMap::new(),
            open_loops: Vec::new(),
            open_by_header: BTreeMap::new(),
            steps: alloc::vec![Step::Body {
                body: root_body,
                position: 0,
            }],
        };
        walk.run();
        let inserted_before = walk.inserted_before;
        if !inserted_before.is_empty() {
            self.tables.settle_inserted(first_new, &inserted_before);
        }
    }
}
