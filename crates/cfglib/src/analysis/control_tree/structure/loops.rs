//! Natural-loop structuring: shape classification, bodies, and follows.
//!
//! A loop's body is lifted inside the natural-loop block set, so exits
//! resolve to `Break` / `Continue` against the loop stack instead of being
//! absorbed into the body — the follow block is returned to the caller as
//! the loop's sequential continuation.

extern crate alloc;
use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::rc::Rc;
use alloc::vec::Vec;

use super::bound::Bound;
use super::branches::{Conditional, conditional_targets};
use super::exits::LoopExits;
use super::frames::{Frame, Next, Returned};
use super::placement::Merges;
use super::walk::RegionWalk;
use super::{BlockFlowKind, LoopContext, Structurer, branching, flow_successors};
use crate::block::BlockId;
use crate::cfg::Cfg;
use crate::edge::EdgeId;
use crate::graph::loop_forest::{LoopForest, LoopId};

use super::super::node::{ControlNode, LoopKind};

/// The recognized shape of one natural loop before its body is lifted.
enum LoopShape {
    /// Pre-tested: a straight-line chain from the header reaches a
    /// conditional that exits the loop on one arm.
    While {
        /// The condition chain, header first, conditional block last.
        chain: Vec<BlockId>,
        body_start: BlockId,
        exit: BlockId,
        exit_on_true: bool,
    },
    /// Post-tested: the unique latch's conditional returns or exits.
    DoWhile {
        latch: BlockId,
        exit: BlockId,
        continue_on_true: bool,
    },
    /// Post-tested single-block loop: the header is its own latch.
    SelfLoop {
        exit: BlockId,
        continue_on_true: bool,
    },
    /// No recognized test.
    Endless,
}

/// One loop of the loop forest.
#[derive(Clone, Copy)]
pub(super) struct LoopRef<'a> {
    pub(super) forest: &'a LoopForest,
    pub(super) lp: LoopId,
}

impl<'a> LoopRef<'a> {
    fn contains(self, block: BlockId) -> bool {
        self.forest.contains(self.lp, block)
    }

    /// The latches, lowest block first.
    fn latches(self) -> &'a [BlockId] {
        self.forest.latches(self.lp)
    }

    /// The blocks, in no order.
    fn body(self) -> impl Iterator<Item = BlockId> + 'a {
        self.forest.body(self.lp)
    }
}

/// Walk the straight-line condition chain from the header: every iteration
/// runs each link exactly once (one flow successor, and past the header one
/// flow predecessor), so a loop-exiting conditional at the end makes the
/// whole chain the pre-test.
fn while_chain<I, E>(
    cfg: &Cfg<I, E>,
    natural: LoopRef<'_>,
    header: BlockId,
    visited: &[bool],
) -> Option<LoopShape> {
    let mut chain = alloc::vec![header];
    let mut current = header;
    loop {
        if let Some(targets) = conditional_targets(cfg, current) {
            let true_inside = natural.contains(targets.true_target);
            let false_inside = natural.contains(targets.false_target);
            if true_inside == false_inside {
                return None;
            }
            let (exit, body_start) = if true_inside {
                (targets.false_target, targets.true_target)
            } else {
                (targets.true_target, targets.false_target)
            };
            if body_start == header {
                if chain.len() == 1 {
                    // The in-loop arm is the back edge itself: the test
                    // runs after the block's instructions, a single-block
                    // do/while.
                    return Some(LoopShape::SelfLoop {
                        exit,
                        continue_on_true: true_inside,
                    });
                }
                // The whole chain repeats and then tests: that is the
                // post-tested shape, classified by the latch rule.
                return None;
            }
            return Some(LoopShape::While {
                chain,
                body_start,
                exit,
                exit_on_true: !true_inside,
            });
        }
        let successors = flow_successors(cfg, current);
        let [next] = successors.as_slice() else {
            return None;
        };
        let next = *next;
        if next == header || !natural.contains(next) || visited[next.index()] {
            // A link already emitted elsewhere would be emitted again as
            // part of the condition.
            return None;
        }
        // A link that is already in the chain has a second sequential
        // predecessor, the block that leads back to it, so this count also
        // keeps a link from entering the chain twice.
        let sequential_predecessors = cfg
            .incoming(next)
            .filter(|&edge| !cfg.edge(edge).kind().is_exceptional())
            .take(2)
            .count();
        if sequential_predecessors != 1 {
            return None;
        }
        chain.push(next);
        current = next;
    }
}

fn classify_loop<I, E>(
    cfg: &Cfg<I, E>,
    natural: LoopRef<'_>,
    header: BlockId,
    visited: &[bool],
) -> LoopShape {
    if let Some(shape) = while_chain(cfg, natural, header, visited) {
        return shape;
    }
    if let &[latch] = natural.latches()
        && latch != header
        && !visited[latch.index()]
        && let Some(targets) = conditional_targets(cfg, latch)
    {
        let true_back = targets.true_target == header;
        let false_back = targets.false_target == header;
        if true_back != false_back {
            let other = if true_back {
                targets.false_target
            } else {
                targets.true_target
            };
            if !natural.contains(other) {
                return LoopShape::DoWhile {
                    latch,
                    exit: other,
                    continue_on_true: true_back,
                };
            }
        }
    }
    LoopShape::Endless
}

/// The follow of a loop with no recognized test, by scanning its blocks: the
/// first exit target of sequential flow (any edge but an exception edge, the
/// rule [`flow_successors`] states) scanning body blocks in identity order,
/// preferring targets inside the enclosing bound.
///
/// This costs the size of the loop. It answers the loops that
/// [`Structurer::endless_follow`] cannot read off the exits table, and is the
/// definition the table has to agree with.
///
/// The body comes in no order, so this keeps the first exit of the lowest
/// block and the first allowed exit of the lowest block, which is what the
/// scan in identity order finds.
pub(super) fn scan_endless_follow<I, E>(
    cfg: &Cfg<I, E>,
    natural: LoopRef<'_>,
    reachable: &[bool],
    allowed: &Bound,
) -> Option<BlockId> {
    let mut first_exit: Option<(BlockId, BlockId)> = None;
    let mut first_allowed: Option<(BlockId, BlockId)> = None;
    // The body walk also collects dead code that feeds the loop. Such a block
    // is still the loop's to lift, but an exit only it takes is no exit of a
    // loop the entry runs.
    for block in natural.body().filter(|block| reachable[block.index()]) {
        let mut seen_exit = false;
        for eid in cfg.outgoing(block) {
            let edge = cfg.edge(eid);
            if edge.kind().is_exceptional() || natural.contains(edge.target()) {
                continue;
            }
            if !seen_exit {
                seen_exit = true;
                if first_exit.is_none_or(|(lowest, _)| block < lowest) {
                    first_exit = Some((block, edge.target()));
                }
            }
            if allowed.contains(edge.target()) {
                if first_allowed.is_none_or(|(lowest, _)| block < lowest) {
                    first_allowed = Some((block, edge.target()));
                }
                break;
            }
        }
    }
    first_allowed.or(first_exit).map(|(_, target)| target)
}

/// The first exit of a loop that the bound admits, read from the blocks of the
/// set that every admitted block is in instead of from the blocks of the loop:
/// the edges into those blocks from the loop that the entry reaches, the lowest
/// source first, then by the place of the edge among its source's edges. This
/// is what [`scan_endless_follow`] finds, in the cost of the set.
pub(super) fn first_exit_into<I, E>(
    cfg: &Cfg<I, E>,
    natural: LoopRef<'_>,
    reachable: &[bool],
    allowed: &Bound,
    set: &BTreeSet<BlockId>,
) -> Option<BlockId> {
    let mut first: Option<(BlockId, usize, BlockId)> = None;
    for &target in set {
        if natural.contains(target) || !allowed.contains(target) {
            continue;
        }
        for eid in cfg.incoming(target) {
            let edge = cfg.edge(eid);
            let source = edge.source();
            if edge.kind().is_exceptional()
                || !reachable[source.index()]
                || !natural.contains(source)
            {
                continue;
            }
            let place = cfg
                .outgoing(source)
                .position(|other| other == eid)
                .expect("an edge into a block is an edge out of its source");
            if first.is_none_or(|(lowest, earliest, _)| (source, place) < (lowest, earliest)) {
                first = Some((source, place, target));
            }
        }
    }
    first.map(|(_, _, target)| target)
}

impl<I, E> Structurer<'_, I, E> {
    /// The follow of a loop with no recognized test: see
    /// [`scan_endless_follow`].
    ///
    /// A nested loop under a bound that admits everything, or exactly the
    /// loop around it and what an outer bound admits, reads its follow off the
    /// exits of the forest, found once for all loops. A loop under a bound
    /// that ends in a set smaller than the loop reads it from the set. Any
    /// other loop scans its blocks: an irreducible one, or one under a loop
    /// bound that is not the loop around it.
    fn endless_follow(&mut self, natural: LoopRef<'_>, allowed: &Bound) -> Option<BlockId> {
        let lp = natural.lp;
        let nested = natural.forest.is_nested(lp);
        if nested {
            let (cfg, forest, reachable) = (self.cfg, &self.forest, &self.reachable);
            let exits = self
                .exits
                .get_or_insert_with(|| LoopExits::compute(cfg, forest, reachable));
            if matches!(allowed, Bound::Whole) {
                return exits.first(lp);
            }
            if let Some((around, rest)) = allowed.within()
                && natural.forest.enclosing(lp) == Some(around)
            {
                return exits
                    .local(lp)
                    .iter()
                    .copied()
                    .find(|&target| rest.contains(target))
                    .or_else(|| exits.first(lp));
            }
        }
        if let Some(set) = allowed.root_set()
            && set.len() < natural.forest.body_count(lp)
        {
            if let Some(target) = first_exit_into(self.cfg, natural, &self.reachable, allowed, set)
            {
                return Some(target);
            }
            // No exit is admitted, so the follow is the first exit of all.
            return match &self.exits {
                Some(exits) if nested => exits.first(lp),
                _ => scan_endless_follow(self.cfg, natural, &self.reachable, &Bound::Whole),
            };
        }
        scan_endless_follow(self.cfg, natural, &self.reachable, allowed)
    }
}

/// A natural loop being lifted: the frame of its body, from the loop's
/// setup until the node is built.
pub(super) struct LoopBuild {
    lp: LoopId,
    header: BlockId,
    /// The loop's sequential continuation.
    follow: Option<BlockId>,
    /// The loop's blocks within the enclosing bound.
    bound: Bound,
    /// The recognized shape; taken when the body is lifted.
    shape: Option<LoopShape>,
    /// The kind of the node, known once the shape is lifted.
    kind: Option<LoopKind>,
    /// The statements collected for the loop body (main walk plus any blocks
    /// of this loop swept inside it before closing the loop context).
    body: Vec<ControlNode>,
    /// The block currently being swept inside this loop, when `awaiting` is
    /// [`LoopWait::Sweep`].
    sweeping: Option<BlockId>,
    awaiting: LoopWait,
}

enum LoopWait {
    /// Nothing is lifted yet.
    Start,
    /// The main body of the loop.
    Body,
    /// An escaped block of this loop being swept inside the loop body.
    Sweep,
}

/// The body of a post-tested or endless loop, whose header's own
/// instructions belong inside it: the frame of
/// [`Structurer::begin_header_body`].
pub(super) struct HeaderBody {
    header: BlockId,
    bound: Bound,
    stop: Option<BlockId>,
    body: Vec<ControlNode>,
    awaiting: HeaderWait,
}

enum HeaderWait {
    /// Nothing is lifted yet.
    Nothing,
    /// The branch or dispatch at the header.
    Branch,
    /// The walk from the merge after the branch.
    Merge,
    /// The walk from one of the header's other targets; the rest follow.
    Target(alloc::vec::IntoIter<BlockId>),
}

impl<'cfg, I, E> Structurer<'cfg, I, E> {
    /// Enter a loop: it becomes the innermost, and its continue point and
    /// follow resolve transfers to it.
    fn push_loop_context(&mut self, context: LoopContext) {
        let position = self.loop_stack.len();
        for target in context.targets() {
            self.loop_targets.entry(target).or_default().push(position);
        }
        self.loop_stack.push(context);
    }

    /// Leave the innermost loop.
    fn pop_loop_context(&mut self) -> LoopContext {
        let context = self
            .loop_stack
            .pop()
            .expect("the loop context pushed at entry is still on the stack");
        for target in context.targets() {
            let positions = self
                .loop_targets
                .get_mut(&target)
                .expect("a loop on the stack is registered at its targets");
            positions.pop();
            if positions.is_empty() {
                self.loop_targets.remove(&target);
            }
        }
        context
    }

    /// The block that flow entering `follow` reaches through blocks without
    /// code (see [`pass_through`](Self::pass_through)), when that is another
    /// block.
    fn follow_lands_at(&self, follow: BlockId) -> Option<BlockId> {
        let mut passed = 0;
        let mut current = follow;
        while let Some(next) = self.pass_through(current, &mut passed) {
            current = next;
        }
        (current != follow).then_some(current)
    }

    /// Start lifting the loop anchored at `header` (already visited by the
    /// caller): classify its shape, fix its follow, and enter its context. The
    /// frame returns the lifted node with the loop's sequential continuation.
    pub(super) fn begin_loop(&mut self, header: BlockId, allowed: &Bound) -> Frame<'cfg> {
        let cfg = self.cfg;
        // The classification and the loops derive from the same back edges, so
        // a loop header always has its loop.
        let lp = self
            .forest
            .loop_of_header(header)
            .expect("a block with an incoming back edge heads a loop of the forest");
        let forest = Rc::clone(&self.forest);
        let natural = LoopRef {
            forest: &forest,
            lp,
        };
        let bound = allowed.within_loop(&forest, lp);

        // The test of a pre- or post-tested loop is consumed by the loop node,
        // so it has to lie inside the enclosing bound: a test block beyond it
        // (a protected loop whose latch the try does not protect, a block that
        // another region claims) would end up inside a construct that does not
        // own it. The loop is then an endless loop whose exits are transfers.
        // A test block that ends an open labeled block is a merge node that
        // an enclosing construct places after itself, not this loop's test.
        // Trailing blocks of a `While` condition chain also cannot hold a
        // region anchor, a handler claim, or an existing goto target, and a
        // `DoWhile` latch must belong to a properly nested loop with no prior
        // goto targeting it.
        let held = |s: &Self, block: BlockId| allowed.contains(block) && !s.is_reserved(block);
        let shape = match classify_loop(cfg, natural, header, &self.visited) {
            LoopShape::While { ref chain, .. }
                if !chain.iter().all(|&b| held(self, b))
                    || chain[1..].iter().any(|b| {
                        self.goto_targets.contains(b)
                            || self.handler_claims.contains_key(b)
                            || self.anchors.contains_key(b)
                    }) =>
            {
                LoopShape::Endless
            }
            LoopShape::DoWhile { latch, .. }
                if !held(self, latch)
                    || !natural.forest.is_nested(lp)
                    || self.goto_targets.contains(&latch) =>
            {
                LoopShape::Endless
            }
            shape => shape,
        };
        let (follow, continue_target) = match &shape {
            LoopShape::While { exit, .. } | LoopShape::SelfLoop { exit, .. } => {
                (Some(*exit), header)
            }
            LoopShape::DoWhile { latch, exit, .. } => (Some(*exit), *latch),
            LoopShape::Endless => (self.endless_follow(natural, allowed), header),
        };

        // A multi-block condition chain belongs to the loop's test, not its
        // body or the completeness sweep.
        if let LoopShape::While { chain, .. } = &shape {
            for &block in &chain[1..] {
                self.visit(block);
            }
        }

        self.push_loop_context(LoopContext {
            header,
            follow,
            follow_lands_at: follow.and_then(|follow| self.follow_lands_at(follow)),
            continue_target,
            labeled: false,
        });

        Frame::Loop(Box::new(LoopBuild {
            lp,
            header,
            follow,
            bound,
            shape: Some(shape),
            kind: None,
            body: Vec::new(),
            sweeping: None,
            awaiting: LoopWait::Start,
        }))
    }

    pub(super) fn step_loop(&mut self, build: &mut LoopBuild, returned: Returned) -> Next<'cfg> {
        match core::mem::replace(&mut build.awaiting, LoopWait::Start) {
            LoopWait::Start => self.start_loop(build),
            LoopWait::Body => {
                build.body = returned.into_nodes();
                self.sweep_or_finish_loop(build)
            }
            LoopWait::Sweep => {
                let pending = build
                    .sweeping
                    .take()
                    .expect("a loop sweep names the block it lifted");
                let pending_body = returned.into_nodes();
                if !pending_body.is_empty() {
                    // Prevent normal completion of the loop body (or of an
                    // earlier swept block) from falling through into this
                    // label instead of advancing to the loop's latch/header.
                    if !build.body.last().is_some_and(|node| {
                        matches!(node, ControlNode::Goto { .. }) || self.never_completes(*node)
                    }) {
                        build.body.push(ControlNode::Continue { label: None });
                    }
                    self.append_swept(pending, pending_body, &mut build.body);
                }
                self.sweep_or_finish_loop(build)
            }
        }
    }

    fn start_loop(&mut self, build: &mut LoopBuild) -> Next<'cfg> {
        let shape = build
            .shape
            .take()
            .expect("the loop starts with its recognized shape");
        // Lift the loop's condition and body per its recognized shape.
        let header = build.header;
        let bound = build.bound.clone();
        match shape {
            LoopShape::While {
                chain,
                body_start,
                exit_on_true,
                ..
            } => {
                let spans: Vec<_> = chain.iter().map(|&block| self.whole_span(block)).collect();
                let condition = self.tables.push_spans(spans.into_iter());
                build.kind = Some(LoopKind::While {
                    condition,
                    exit_on_true,
                });
                if body_start == header {
                    // The conditional's in-loop arm re-enters the chain: the
                    // loop is its own condition.
                    return self.sweep_or_finish_loop(build);
                }
                build.awaiting = LoopWait::Body;
                Next::Call(Frame::Region(RegionWalk::new(body_start, bound, None)))
            }
            LoopShape::SelfLoop {
                continue_on_true, ..
            } => {
                build.kind = Some(LoopKind::DoWhile {
                    latch: self.whole_span(header),
                    continue_on_true,
                });
                self.sweep_or_finish_loop(build)
            }
            LoopShape::DoWhile {
                latch,
                continue_on_true,
                ..
            } => {
                // The latch is the condition, not part of the body: pre-visit
                // it so the body walk ends there silently, and transfers to it
                // resolve as `continue`.
                self.visit(latch);
                build.kind = Some(LoopKind::DoWhile {
                    latch: self.whole_span(latch),
                    continue_on_true,
                });
                build.awaiting = LoopWait::Body;
                Next::Call(Self::header_body(header, &build.bound, Some(latch)))
            }
            LoopShape::Endless => {
                build.kind = Some(LoopKind::Endless);
                build.awaiting = LoopWait::Body;
                Next::Call(Self::header_body(header, &build.bound, None))
            }
        }
    }

    /// Sweep any unvisited block belonging to this loop inside the loop body
    /// before popping its `LoopContext`, so transfers to the loop's latch or
    /// exit stay structured `continue`/`break` instead of top-level gotos.
    fn sweep_or_finish_loop(&mut self, build: &mut LoopBuild) -> Next<'cfg> {
        if let Some(target) = self.next_loop_sweep(build.lp, &build.bound) {
            build.sweeping = Some(target);
            build.awaiting = LoopWait::Sweep;
            return Next::Call(Frame::Region(RegionWalk::new(
                target,
                build.bound.clone(),
                None,
            )));
        }
        self.finish_loop(build)
    }

    fn finish_loop(&mut self, build: &mut LoopBuild) -> Next<'cfg> {
        let mut body = core::mem::take(&mut build.body);
        // A trailing plain `continue` at the structural end of the body is
        // the loop's own back edge — implicit in the representation.
        if matches!(body.last(), Some(ControlNode::Continue { label: None })) {
            body.pop();
        }

        let context = self.pop_loop_context();
        let header = build.header;
        let kind = build
            .kind
            .take()
            .expect("the shape is lifted before the loop finishes");
        if let LoopKind::DoWhile { latch, .. } = kind
            && latch.block() != header
        {
            self.do_while_latches.insert(latch.block());
        }
        let node = ControlNode::Loop {
            header,
            kind,
            body: self.tables.seal(body),
        };
        let node = if context.labeled {
            self.labeled_blocks.insert(header);
            let wrapped = self.tables.seal(alloc::vec![node]);
            ControlNode::Label {
                block: header,
                body: wrapped,
            }
        } else {
            node
        };
        Next::Return(Returned::Construct {
            node,
            next: build.follow,
        })
    }

    /// The frame that lifts the body of a post-tested or endless loop whose
    /// header's own instructions belong inside it: emit the header's structure
    /// manually — it is already visited — then continue the ordinary walk.
    ///
    /// A plain header's edge to itself is the loop's own back edge, implicit
    /// in the representation. Any other edge is a transfer the walk resolves,
    /// even when it is the back edge of an enclosing loop: that one is a
    /// `continue` of the enclosing loop, not of this one.
    fn header_body(header: BlockId, bound: &Bound, stop: Option<BlockId>) -> Frame<'cfg> {
        Frame::HeaderBody(HeaderBody {
            header,
            bound: bound.clone(),
            stop,
            body: Vec::new(),
            awaiting: HeaderWait::Nothing,
        })
    }

    pub(super) fn step_header_body(
        &mut self,
        header_body: &mut HeaderBody,
        returned: Returned,
    ) -> Next<'cfg> {
        let header = header_body.header;
        let bound = header_body.bound.clone();
        match core::mem::replace(&mut header_body.awaiting, HeaderWait::Nothing) {
            HeaderWait::Nothing => {
                let cfg = self.cfg;
                let outgoing: Vec<EdgeId> = cfg.outgoing(header).collect();
                match branching(cfg, &outgoing) {
                    Some(BlockFlowKind::Conditional) => {
                        header_body.awaiting = HeaderWait::Branch;
                        let stop = header_body.stop;
                        return Next::Call(self.place_merges(
                            header,
                            &bound,
                            stop,
                            Merges::All,
                            |_| Frame::Conditional(Conditional::new(header, bound.clone(), stop)),
                        ));
                    }
                    Some(BlockFlowKind::Switch) => {
                        header_body.awaiting = HeaderWait::Branch;
                        let stop = header_body.stop;
                        return Next::Call(self.place_merges(
                            header,
                            &bound,
                            stop,
                            Merges::All,
                            |s| s.begin_switch(header, &bound, stop),
                        ));
                    }
                    _ => {}
                }
                self.push_block(&mut header_body.body, header);
                let targets: Vec<BlockId> = outgoing
                    .into_iter()
                    .map(|eid| cfg.edge(eid))
                    .filter(|edge| edge.target() != header && !edge.kind().is_exceptional())
                    .map(|edge| edge.target())
                    .collect();
                Self::next_target(header_body, targets.into_iter())
            }
            HeaderWait::Branch => {
                let next = returned.append_to(&mut header_body.body);
                let Some(merge) = next else {
                    return Next::Return(Returned::Nodes(core::mem::take(&mut header_body.body)));
                };
                header_body.awaiting = HeaderWait::Merge;
                Next::Call(Frame::Region(RegionWalk::new(
                    merge,
                    bound,
                    header_body.stop,
                )))
            }
            HeaderWait::Merge => {
                header_body.body.extend(returned.into_nodes());
                Next::Return(Returned::Nodes(core::mem::take(&mut header_body.body)))
            }
            HeaderWait::Target(targets) => {
                header_body.body.extend(returned.into_nodes());
                Self::next_target(header_body, targets)
            }
        }
    }

    /// Lift the walk from the next of the header's other targets, or end the
    /// body.
    fn next_target(
        header_body: &mut HeaderBody,
        mut targets: alloc::vec::IntoIter<BlockId>,
    ) -> Next<'cfg> {
        let Some(target) = targets.next() else {
            return Next::Return(Returned::Nodes(core::mem::take(&mut header_body.body)));
        };
        header_body.awaiting = HeaderWait::Target(targets);
        Next::Call(Frame::Region(RegionWalk::new(
            target,
            header_body.bound.clone(),
            header_body.stop,
        )))
    }

    /// Record an unvisited block targeted by a goto or secondary jump for the
    /// completeness sweep, indexing loop members for in-loop sweeping.
    pub(super) fn record_unemitted(&mut self, target: BlockId) {
        if self.is_visited(target) {
            return;
        }
        self.unemitted_targets.insert(target);
        if !core::mem::replace(&mut self.seen_unemitted[target.index()], true)
            && let Some(inner) = self.forest.innermost(target)
            && let Some((pos, _)) = self.forest.preorder_interval(inner)
        {
            self.unemitted_in_loops
                .insert((pos, self.rank[target.index()], target));
        }
    }

    /// Open a deferral bucket for a newly entered `Bound::Set` frame.
    pub(super) fn push_set_bound(&mut self) {
        self.set_bound_deferred.push(Vec::new());
    }

    /// Close the innermost `Bound::Set` deferral bucket, restoring any still-
    /// unvisited entries so an enclosing loop outside the set can sweep them.
    pub(super) fn pop_set_bound(&mut self) {
        if let Some(deferred) = self.set_bound_deferred.pop() {
            for entry in deferred {
                if !self.is_visited(entry.2) {
                    self.unemitted_in_loops.insert(entry);
                }
            }
        }
    }

    /// Pop the next unvisited target belonging to `lp` (lowest reverse-
    /// postorder rank first within each subtree position) that `bound` admits
    /// and no enclosing labeled block reserves.
    ///
    /// Targets excluded by an enclosing `Bound::Set` are deferred until that
    /// `Bound::Set` exits so nested loops inside the same set never re-scan
    /// them.
    pub(super) fn next_loop_sweep(&mut self, lp: LoopId, bound: &Bound) -> Option<BlockId> {
        if self.unemitted_in_loops.is_empty() {
            return None;
        }
        let (lo, hi) = self.forest.preorder_interval(lp)?;
        let low = (lo, 0, BlockId::from_index(0));
        let high = (hi, usize::MAX, BlockId::from_index(u32::MAX as usize));
        while let Some(&entry) = self.unemitted_in_loops.range(low..=high).next() {
            self.unemitted_in_loops.remove(&entry);
            let target = entry.2;
            if self.is_visited(target) || self.is_reserved(target) {
                continue;
            }
            if !bound.contains(target) {
                if let Some(bucket) = self.set_bound_deferred.last_mut() {
                    bucket.push(entry);
                }
                continue;
            }
            return Some(target);
        }
        None
    }
}
