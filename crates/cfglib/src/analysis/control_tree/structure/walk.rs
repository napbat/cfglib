//! The walk along sequential flow: one region, block by block, and the
//! transfers that end it.

extern crate alloc;
use alloc::rc::Rc;
use alloc::vec::Vec;

use super::super::node::ControlNode;
use super::super::report::{GotoDiagnostic, GotoReason};
use super::bound::Bound;
use super::branches::Conditional;
use super::frames::{Frame, Next, Returned};
use super::placement::Merges;
use super::{BlockFlowKind, Structurer, sole_flow_successor};
use crate::block::BlockId;
use crate::edge::{EdgeId, EdgeKind};

/// The walk of one region: [`Structurer::lift_region`]'s frame.
///
/// The walk ends silently at `stop` (a legitimate structural convergence
/// point — an arm's merge, a post-tested loop's latch); every other transfer
/// that cannot proceed is resolved against the loop stack or made explicit as
/// a goto.
pub(super) struct RegionWalk {
    allowed: Bound,
    stop: Option<BlockId>,
    /// The block the walk enters next; `None` ends it.
    current: Option<BlockId>,
    /// Where the walk goes on when it ends at a block of several sequential
    /// successors and no branch, until it reaches that block itself.
    silent_end: Option<BlockId>,
    result: Vec<ControlNode>,
    awaiting: Awaiting,
}

/// What the walk waits for while a nested frame runs.
enum Awaiting {
    Nothing,
    /// Out-of-bound code lifted inline, which ends the walk. `pushed_set`
    /// records whether the inline entered a `Bound::Set` deferral bucket.
    Inline {
        pushed_set: bool,
    },
    /// The construct that the entered block opened.
    Construct,
}

/// How entering a block left the walk.
pub(super) enum Lifted<'cfg> {
    /// The block is emitted; flow goes on at this block, if any.
    Next(Option<BlockId>),
    /// The block opens a construct. Run its frame, emit the node it returns,
    /// and go on at the block it names.
    Construct(Frame<'cfg>),
}

impl RegionWalk {
    pub(super) const fn new(head: BlockId, allowed: Bound, stop: Option<BlockId>) -> Self {
        Self {
            allowed,
            stop,
            current: Some(head),
            silent_end: None,
            result: Vec::new(),
            awaiting: Awaiting::Nothing,
        }
    }

    /// The walk, going on at `follow` when it ends at a block of several
    /// sequential successors and no branch.
    pub(super) const fn going_on_at(mut self, follow: Option<BlockId>) -> Self {
        self.silent_end = follow;
        self
    }
}

impl<'cfg, I, E> Structurer<'cfg, I, E> {
    pub(super) fn step_region(&mut self, walk: &mut RegionWalk, returned: Returned) -> Next<'cfg> {
        match core::mem::replace(&mut walk.awaiting, Awaiting::Nothing) {
            Awaiting::Nothing => {}
            Awaiting::Inline { pushed_set } => {
                if pushed_set {
                    self.pop_set_bound();
                }
                walk.result.extend(returned.into_nodes());
                return Next::Return(Returned::Nodes(core::mem::take(&mut walk.result)));
            }
            Awaiting::Construct => walk.current = returned.append_to(&mut walk.result),
        }
        // Blocks passed through since the walk last entered one: more than
        // there are blocks means a cycle of blocks without code.
        let mut passed = 0;
        while let Some(block) = walk.current {
            if Some(block) == walk.stop {
                break;
            }
            if let Some(node) = self.resolve_loop_transfer(block, walk.stop) {
                walk.result.push(node);
                break;
            }
            if let Some(node) = self.resolve_merge_transfer(block) {
                // A merge node placed after the labeled block this walk is
                // in: the transfer leaves the labeled block.
                walk.result.push(node);
                break;
            }
            if self.is_visited(block) {
                // Convergence is only silent at `stop`; any other transfer
                // into already-emitted code is a real control transfer. A
                // block without code emitted nothing, so no label could name
                // it: flow goes on where it leads.
                if let Some(next) = self.pass_through(block, &mut passed) {
                    walk.current = Some(next);
                    continue;
                }
                self.push_goto(&mut walk.result, block, GotoReason::RevisitedTarget);
                break;
            }
            if !walk.allowed.contains(block) {
                // Exclusively owned out-of-bound code — one forward edge, so
                // this transfer is its only entry, and no exception region
                // claims it — inlines here instead of degrading to a goto
                // (javac hoists `break label` bodies out of line like this).
                // A back edge into it is the continue of a loop it heads,
                // which the inlined walk structures. When escaping a `Bound::Set`
                // (such as a handler arm), the inlined walk stays within
                // unclaimed code so it never pulls another region's blocks
                // into that construct. When escaping only a loop bound
                // (`root_set().is_none()`), no exception boundary encloses the
                // walk, so it runs under `Bound::Whole` — keeping downstream
                // loops that contain `try` regions intact instead of splitting
                // their protected blocks out to the top-level sweep. Inside a
                // `try` body it never inlines: no region protects that code,
                // so the `try` must not hold it. Anything else is recorded,
                // never dropped: the jump is explicit and the completeness
                // sweep emits the target under the matching label. A block
                // without code is left for the walk that owns it, and flow
                // goes on where it leads.
                if self.open_try_bodies == 0
                    && self.sole_forward_entry(block)
                    && !self.is_claimed(block)
                {
                    let (bound, pushed_set) = if walk.allowed.root_set().is_none() {
                        (Bound::Whole, false)
                    } else {
                        self.push_set_bound();
                        (Bound::Set(Rc::clone(&self.unclaimed)), true)
                    };
                    walk.awaiting = Awaiting::Inline { pushed_set };
                    return Next::Call(Frame::Region(RegionWalk::new(block, bound, walk.stop)));
                }
                if let Some(next) = self.pass_through(block, &mut passed) {
                    walk.current = Some(next);
                    continue;
                }
                self.push_goto(&mut walk.result, block, GotoReason::BoundaryEscape);
                break;
            }
            passed = 0;

            self.visit(block);
            if walk.silent_end == Some(block) {
                walk.silent_end = None;
            }
            let silent_ends = self.silent_ends;
            match self.lift_entered(block, &walk.allowed, walk.stop, &mut walk.result) {
                Lifted::Next(next) => {
                    let silent = self.silent_ends != silent_ends;
                    walk.current = next.or_else(|| walk.silent_end.take().filter(|_| silent));
                }
                Lifted::Construct(frame) => {
                    walk.awaiting = Awaiting::Construct;
                    return Next::Call(frame);
                }
            }
        }
        Next::Return(Returned::Nodes(core::mem::take(&mut walk.result)))
    }

    /// The block that flow reaches through `block` when `block` passes flow
    /// on (see [`passes_flow_on`](Self::passes_flow_on)); `passed` counts the
    /// blocks a walk passed through in a row.
    ///
    /// Such a block emits nothing, so a goto to it would name a label that no
    /// statement carries. A transfer into it is a transfer to its successor,
    /// whether the walk that owns it already passed it or has yet to.
    pub(super) fn pass_through(&self, block: BlockId, passed: &mut usize) -> Option<BlockId> {
        if *passed >= self.cfg.block_bound() || !self.passes_flow_on(block) {
            return None;
        }
        let (Some(next), _) = sole_flow_successor(self.cfg, block) else {
            return None;
        };
        *passed += 1;
        Some(next)
    }

    /// Whether `block` holds no code, has one sequential successor, and is
    /// neither a loop's header or latch nor a try's anchor: flow into it is
    /// flow into its successor.
    pub(super) fn passes_flow_on(&self, block: BlockId) -> bool {
        self.instruction_count(block) == 0
            && !self.anchors.contains_key(&block)
            && matches!(
                self.classify_block(block),
                BlockFlowKind::Linear | BlockFlowKind::Jump
            )
            && sole_flow_successor(self.cfg, block).1 == 1
    }

    /// Enter an already-visited block: the try region it anchors, or else its
    /// own classified form.
    ///
    /// [`step_region`](Self::step_region)'s walk and a switch arm, whose entry
    /// the switch visits ahead of the walk, both enter blocks here, so a
    /// region anchored at an arm entry is structured like any other. A `try`
    /// places after itself the merge nodes of its protected blocks that no
    /// region names; its body places the protected ones.
    pub(super) fn lift_entered(
        &mut self,
        block: BlockId,
        allowed: &Bound,
        stop: Option<BlockId>,
        result: &mut Vec<ControlNode>,
    ) -> Lifted<'cfg> {
        if let Some((region, frame)) = self.select_try(block, allowed) {
            let after = Merges::AfterTry(&region.protected_blocks);
            let frame = self.place_merges(block, allowed, stop, after, |_| frame);
            return Lifted::Construct(frame);
        }
        self.lift_block(block, allowed, stop, result)
    }

    /// Classify one already-visited block and emit its form.
    ///
    /// This is the single classification path: [`lift_entered`](Self::lift_entered)
    /// and the try-body anchor both run it, so a region anchored at a branch,
    /// dispatch, or loop header keeps its structure inside the enclosing
    /// construct. A branch, a dispatch, and a loop place after themselves the
    /// merge nodes their block dominates; a loop places those inside it in
    /// its body.
    pub(super) fn lift_block(
        &mut self,
        block: BlockId,
        allowed: &Bound,
        stop: Option<BlockId>,
        result: &mut Vec<ControlNode>,
    ) -> Lifted<'cfg> {
        let cfg = self.cfg;
        let outgoing: Vec<EdgeId> = cfg.outgoing(block).collect();

        match self.classify_block(block) {
            BlockFlowKind::LoopHeader => {
                let lp = self
                    .forest
                    .loop_of_header(block)
                    .expect("a block with an incoming back edge heads a loop of the forest");
                let frame = self.place_merges(block, allowed, stop, Merges::OutsideLoop(lp), |s| {
                    s.begin_loop(block, allowed)
                });
                return Lifted::Construct(frame);
            }
            BlockFlowKind::Conditional => {
                let frame = self.place_merges(block, allowed, stop, Merges::All, |_| {
                    Frame::Conditional(Conditional::new(block, allowed.clone(), stop))
                });
                return Lifted::Construct(frame);
            }
            BlockFlowKind::Switch => {
                let frame = self.place_merges(block, allowed, stop, Merges::All, |s| {
                    s.begin_switch(block, allowed, stop)
                });
                return Lifted::Construct(frame);
            }
            BlockFlowKind::BackEdge => {
                self.push_block(result, block);
                if let Some(target) = self.flow_back_edge_target(block) {
                    if let Some(node) = self.resolve_loop_transfer(target, stop) {
                        result.push(node);
                    } else {
                        self.push_goto(result, target, GotoReason::RevisitedTarget);
                    }
                }
                return Lifted::Next(None);
            }
            BlockFlowKind::Jump => {
                return Lifted::Next(self.lift_jump(block, &outgoing, stop, result));
            }
            BlockFlowKind::Linear => {}
        }

        if outgoing.is_empty() {
            let span = self.whole_span(block);
            if !span.is_empty() {
                result.push(ControlNode::Return(span));
            }
            return Lifted::Next(None);
        }

        self.push_block(result, block);

        // Advance along the single sequential successor; exception edges are
        // not sequential flow, so they never block the advance. The walk in
        // [`step_region`](Self::step_region) resolves the target against the
        // stop block, the loop stack, and the enclosing bound. A block with
        // several sequential successors and no branch ends the walk, which
        // goes on where the construct around it does (see `silent_ends`).
        match sole_flow_successor(cfg, block) {
            (Some(only), _) => Lifted::Next(Some(only)),
            (None, count) => {
                if count > 1 {
                    self.silent_ends += 1;
                }
                Lifted::Next(None)
            }
        }
    }

    /// Emit a block whose flow leaves through explicit jumps, and return the
    /// block sequential flow continues at (if any).
    ///
    /// A jump is flow like any other: a jump to the stop ends the walk, a
    /// jump to a loop's continue point or follow is a `continue` or a
    /// `break`, a jump to a placed merge node leaves its labeled block, and
    /// the walk resolves any other target as it resolves the successor of a
    /// block that falls through. Of several jumps, the first is the flow;
    /// code that only a later one reaches is still owned, so the sweep emits
    /// it under its label when no walk does.
    fn lift_jump(
        &mut self,
        block: BlockId,
        outgoing: &[EdgeId],
        stop: Option<BlockId>,
        result: &mut Vec<ControlNode>,
    ) -> Option<BlockId> {
        let cfg = self.cfg;
        self.push_block(result, block);
        let mut targets = outgoing
            .iter()
            .map(|&eid| cfg.edge(eid))
            .filter(|edge| edge.kind() == EdgeKind::Jump)
            .map(|edge| edge.target());
        let target = targets.next()?;
        for later in targets {
            self.record_unemitted(later);
        }
        if Some(target) == stop {
            // The jump lands exactly on the enclosing construct's
            // convergence point (an arm skipping its sibling to reach the
            // join): structurally the arm simply ends.
            return None;
        }
        match self
            .resolve_loop_transfer(target, stop)
            .or_else(|| self.resolve_merge_transfer(target))
        {
            Some(node) => {
                result.push(node);
                None
            }
            None => Some(target),
        }
    }

    /// The ultimate target of a chain of pure jump trampolines: an
    /// instruction-free block with a single unconditional successor forwards
    /// a resolution unchanged, the second time a transfer passes it as much
    /// as the first. The chain ends at the first block an enclosing loop
    /// continues or breaks at, and at `stop`, past which the walk does not go.
    /// A lift into HLIL empties dialect-declared pure transfers in its
    /// working view before structuring (javac's `break` routes through such
    /// blocks); frontends structuring a raw [`Cfg`] whose jump encodings
    /// occupy an instruction clear them the same way.
    ///
    /// [`Cfg`]: crate::Cfg
    pub(super) fn through_trampolines(
        &self,
        target: BlockId,
        stop: Option<BlockId>,
    ) -> (BlockId, Vec<BlockId>) {
        let cfg = self.cfg;
        let mut hops = Vec::new();
        let mut current = target;
        for _ in 0..8 {
            if self.instruction_count(current) != 0
                || self.loop_targets.contains_key(&current)
                || (Some(current) == stop && current != target)
            {
                break;
            }
            let mut normal = cfg
                .outgoing(current)
                .map(|edge| cfg.edge(edge))
                .filter(|edge| !edge.kind().is_exceptional());
            let (Some(edge), None) = (normal.next(), normal.next()) else {
                break;
            };
            if edge.kind() != EdgeKind::Jump {
                break;
            }
            hops.push(current);
            current = edge.target();
        }
        (current, hops)
    }

    /// Resolve a control transfer against the enclosing loops: `continue`
    /// when it reaches a loop's continue point, `break` when it reaches a
    /// loop's follow. Inner loops win; resolving against an outer loop labels
    /// it. A chain of trampolines that reaches `stop`, the stop of the walk
    /// that makes the transfer, ends there silently instead, unless a loop
    /// names the stop too.
    pub(super) fn resolve_loop_transfer(
        &mut self,
        target: BlockId,
        stop: Option<BlockId>,
    ) -> Option<ControlNode> {
        let (target, hops) = self.through_trampolines(target, stop);
        if Some(target) == stop && !hops.is_empty() && !self.loop_targets.contains_key(&target) {
            return None;
        }
        // The innermost loop that names the target: the last position pushed
        // for it, since the loops leave in the order they entered.
        let position = self
            .loop_targets
            .get(&target)
            .and_then(|positions| positions.last().copied())?;
        // The consumed trampolines carry no content; the sweep must not
        // resurrect them as labeled residue.
        for hop in hops {
            self.visit(hop);
        }
        let innermost = position + 1 == self.loop_stack.len();
        let label = if innermost {
            None
        } else {
            self.loop_stack[position].labeled = true;
            Some(self.loop_stack[position].header)
        };
        let context = &self.loop_stack[position];
        Some(if context.continue_target == target {
            ControlNode::Continue { label }
        } else {
            ControlNode::Break { label }
        })
    }

    pub(super) fn push_goto(
        &mut self,
        result: &mut Vec<ControlNode>,
        target: BlockId,
        reason: GotoReason,
    ) {
        self.goto_targets.insert(target);
        self.record_unemitted(target);
        self.report.gotos.push(GotoDiagnostic { target, reason });
        result.push(ControlNode::Goto { target });
    }
}
