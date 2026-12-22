//! Merge nodes placed after labeled blocks, the rule of Ramsey's "Beyond
//! Relooper" (PACMPL 6, ICFP 2022, article 90).
//!
//! A *merge node* is a block that forward edges from two or more blocks
//! enter; a back edge does not count. A merge node goes after the construct of
//! its immediate dominator, in the statements that hold that construct, behind
//! nested labeled blocks ordered by reverse postorder: the lowest goes right
//! after the construct, inside the label of every later one. A transfer to a
//! merge node from inside its labeled block is a `break` to that label, and a
//! block that one forward edge enters is lifted in place, in the arm that
//! edge leaves. On a reducible graph that leaves no transfer that needs a
//! `goto`: every forward edge is one or the other, and every back edge is a
//! `continue`.
//!
//! A loop is left at its follow, which the loop places after itself, so a
//! merge node outside a loop whose immediate dominator lies inside it goes
//! after the loop instead: after the outermost loop that holds the dominator
//! but not the merge node. Ramsey's loop form ends where its body ends; a
//! loop here runs its body again, and code outside the loop belongs after it.
//!
//! The construct of the dominator still rejoins at its immediate
//! post-dominator, and its arms still end there silently. When that is the
//! only merge node to place, the label is needed only by a transfer from
//! deeper inside an arm, and a label that no `break` names is left out, so a
//! graph that the post-dominator rule structures without a `goto` keeps its
//! tree.

extern crate alloc;
use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use super::super::node::ControlNode;
use super::Structurer;
use super::bound::Bound;
use super::frames::{Frame, Next, Returned};
use super::walk::RegionWalk;
use crate::block::BlockId;
use crate::graph::fanout::DenseFanout;
use crate::graph::loop_forest::LoopId;

/// Whether a block is the exit of an open labeled block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MergeLabel {
    /// No labeled block ends at the block.
    Free,
    /// A labeled block that ends at the block is open, and no `break` names
    /// it yet.
    Open,
    /// A labeled block that ends at the block is open, and a `break` names
    /// it.
    Used,
}

/// Which merge nodes a construct places after itself.
#[derive(Clone, Copy)]
pub(super) enum Merges<'r> {
    /// Every merge node of the block that the walk may emit.
    All,
    /// Those outside a loop: the loop at a header places its own inside its
    /// body.
    OutsideLoop(LoopId),
    /// Those of the protected blocks of a `try` (its anchor and the blocks
    /// of its body) that no exception region names: the body may not hold
    /// code that no region protects, so the code that its constructs join
    /// at follows the `try`, as the code after a loop follows the loop. The
    /// `try` places the protected ones inside its body.
    AfterTry(&'r BTreeSet<BlockId>),
}

/// A construct and the merge nodes its block places: the frame that lifts
/// the construct, then each merge node after the labeled block that holds
/// what comes before it.
pub(super) struct Placement<'cfg> {
    /// The frame of the construct, until it starts.
    construct: Option<Frame<'cfg>>,
    /// The merge nodes still to place, the highest in reverse postorder
    /// first, so the next one is last.
    pending: Vec<BlockId>,
    /// The bound of the walk that entered the construct's block.
    allowed: Bound,
    /// The stop of that walk.
    stop: Option<BlockId>,
    /// The stop, as the exit of a labeled block around everything placed,
    /// when no enclosing label or loop names it: code inside a labeled block
    /// that reaches the stop cannot end silently there, because the code of
    /// a merge node follows.
    exit: Option<BlockId>,
    /// The statements placed so far.
    nodes: Vec<ControlNode>,
    /// Where the construct goes on, when it names a block. The code of a
    /// merge node that ends at a block of several successors without a
    /// branch goes on there, as an arm of the construct that ends so does.
    follow: Option<BlockId>,
    /// How many walks had ended at such a block when the construct started.
    silent_before: u32,
    awaiting: PlaceWait,
}

enum PlaceWait {
    /// Nothing has run yet.
    Start,
    /// The construct.
    Construct,
    /// The walk from where the construct goes on, toward the first merge
    /// node.
    Continuation,
    /// The walk from a merge node toward the next one.
    Merge,
    /// The walk from the last merge node toward the stop.
    Last,
}

/// How forward flow that walks take enters a block.
enum Entry {
    /// One way at most, or an edge from later in the reverse postorder.
    Single,
    /// Two or more ways, and every forward edge in is one a walk takes.
    Merge,
    /// Two or more ways, beside forward edges in that no walk takes or that
    /// leave code no walk reaches.
    MergeBesideUntaken,
}

impl<'cfg, I, E> Structurer<'cfg, I, E> {
    /// For each block, the merge nodes its construct places after itself
    /// (see [`placer`](Self::placer)).
    ///
    /// A merge node is a block that forward edges from two or more live
    /// blocks enter. Exception edges are not ordinary flow and back edges are
    /// continues, so neither counts, and nor does an edge the walk out of its
    /// source never takes (see [`walk_takes`](Self::walk_takes)), such as
    /// one of a block that leaves by several without a branch. A block that
    /// passes flow on is no merge node: it emits nothing, so flow into it is
    /// flow into the block it leads to, and the ways into it count for that
    /// block. A block that an edge enters from later in the reverse
    /// postorder without a back edge is the entry of an irreducible loop,
    /// and no merge node either: the walk lifts it where flow first reaches
    /// it, and the other entries are gotos to it.
    ///
    /// A merge node goes after the construct of its immediate dominator. An
    /// edge no walk takes does not bring flow, so when one enters a merge
    /// node, the node goes after the construct of the nearest block that
    /// dominates the ways a walk takes instead: where it went before an
    /// edge out of a block that ends its walk could make it a merge node.
    pub(super) fn merges_by_placer(&self) -> DenseFanout<BlockId, BlockId> {
        let cfg = self.cfg;
        let walked = self.walked();
        let live = walked.as_deref().unwrap_or(&self.reachable);
        let mut pending = Vec::new();
        let pairs: Vec<(BlockId, BlockId)> = cfg
            .block_ids()
            .filter(|&block| !self.passes_flow_on(block))
            .filter_map(|merge| {
                let dominator = match self.entry(merge, live, &mut pending, &mut |_| {}) {
                    Entry::Single => return None,
                    Entry::Merge => self.dom.idom(merge)?,
                    Entry::MergeBesideUntaken => {
                        let mut nearest: Option<BlockId> = None;
                        self.entry(merge, live, &mut pending, &mut |source| {
                            nearest = Some(nearest.map_or(source, |nearest| {
                                self.dom
                                    .nearest_common_dominator(nearest, source)
                                    .unwrap_or(nearest)
                            }));
                        });
                        nearest?
                    }
                };
                Some((self.placer(dominator, merge)?, merge))
            })
            .collect();
        DenseFanout::from_pairs(cfg.block_bound(), pairs)
    }

    /// Which blocks the entry reaches by exception edges and by edges a walk
    /// takes (see [`walk_takes`](Self::walk_takes)); `None` when a walk takes
    /// every edge out of the reachable blocks, so that it reaches them all.
    fn walked(&self) -> Option<Vec<bool>> {
        let cfg = self.cfg;
        let takes = |edge: crate::edge::EdgeId| {
            let source = cfg.edge(edge).source();
            cfg.edge(edge).kind().is_exceptional()
                || self.walk_takes(edge, self.classify_block(source))
        };
        let every = cfg
            .block_ids()
            .filter(|block| self.reachable[block.index()])
            .all(|block| cfg.outgoing(block).all(takes));
        if every {
            return None;
        }
        let mut live = alloc::vec![false; cfg.block_bound()];
        let mut pending = alloc::vec![cfg.entry()];
        while let Some(block) = pending.pop() {
            if core::mem::replace(&mut live[block.index()], true) {
                continue;
            }
            pending.extend(
                cfg.outgoing(block)
                    .filter(|&edge| takes(edge))
                    .map(|edge| cfg.edge(edge).target()),
            );
        }
        Some(live)
    }

    /// How forward edges enter `block`, and whether two or more ways do,
    /// none from later in the reverse postorder. A way in is an edge from a
    /// block that walks reach (`live`, see [`walked`](Self::walked)) to
    /// `block`, or to a block without code that passes flow on to `block`:
    /// the source and the block it enters tell ways apart, so the two arms
    /// of a branch that reach `block`, one past a block without code, are two
    /// ways in, and two dispatch edges straight to `block` are one. Code that
    /// only an edge no walk takes leads to is left to the sweep, and the
    /// edges out of it bring no flow. `on_way` sees the source of each way;
    /// `pending` is scratch: the blocks whose edges in are still to read.
    fn entry(
        &self,
        block: BlockId,
        live: &[bool],
        pending: &mut Vec<BlockId>,
        on_way: &mut dyn FnMut(BlockId),
    ) -> Entry {
        let cfg = self.cfg;
        pending.clear();
        pending.push(block);
        let mut first = None;
        let mut several = false;
        let mut untaken = false;
        let mut passed = 0;
        while let Some(target) = pending.pop() {
            for id in cfg.incoming(target) {
                let edge = cfg.edge(id);
                let source = edge.source();
                if edge.kind().is_exceptional()
                    || !self.reachable[source.index()]
                    || self.is_back_edge(id)
                {
                    continue;
                }
                if !live[source.index()] || !self.walk_takes(id, self.classify_block(source)) {
                    untaken = true;
                    continue;
                }
                if self.rank[source.index()] >= self.rank[target.index()] {
                    return Entry::Single;
                }
                if passed < cfg.block_bound() && self.passes_flow_on(source) {
                    passed += 1;
                    pending.push(source);
                    continue;
                }
                on_way(source);
                let way = (source, target);
                several |= first.is_some_and(|first| first != way);
                first = Some(way);
            }
        }
        match (several, untaken) {
            (false, _) => Entry::Single,
            (true, false) => Entry::Merge,
            (true, true) => Entry::MergeBesideUntaken,
        }
    }

    /// The block whose construct places `merge` after itself, starting from
    /// `dominator`, the block that dominates the ways in: that block, past
    /// the dominators that pass flow on, or the header of the outermost loop
    /// that holds it but not `merge`.
    fn placer(&self, dominator: BlockId, merge: BlockId) -> Option<BlockId> {
        let mut placer = dominator;
        while self.passes_flow_on(placer) {
            placer = self.dom.idom(placer)?;
        }
        let forest = &self.forest;
        let mut lp = forest.innermost(placer);
        while let Some(held) = lp
            && !forest.contains(held, merge)
        {
            placer = forest.header(held);
            lp = forest.enclosing(held);
        }
        Some(placer)
    }

    /// The frame that lifts the construct at `block`, in a walk within
    /// `allowed` that ends at `stop`, and places the merge nodes of `block`
    /// after it. `construct` builds the construct's frame once the merge
    /// nodes are reserved, so transfers to them are breaks from the start.
    pub(super) fn place_merges(
        &mut self,
        block: BlockId,
        allowed: &Bound,
        stop: Option<BlockId>,
        which: Merges<'_>,
        construct: impl FnOnce(&mut Self) -> Frame<'cfg>,
    ) -> Frame<'cfg> {
        let pending = self.reserve_merges(block, allowed, stop, which);
        if pending.is_empty() {
            return construct(self);
        }
        let exit = stop.filter(|&stop| {
            self.merge_labels[stop.index()] == MergeLabel::Free
                && !self.loop_targets.contains_key(&stop)
        });
        if let Some(exit) = exit {
            self.merge_labels[exit.index()] = MergeLabel::Open;
        }
        let construct = construct(self);
        Frame::Placement(alloc::boxed::Box::new(Placement {
            construct: Some(construct),
            pending,
            allowed: allowed.clone(),
            stop,
            exit,
            nodes: Vec::new(),
            follow: None,
            silent_before: self.silent_ends,
            awaiting: PlaceWait::Start,
        }))
    }

    /// The merge nodes of `block` that a walk within `allowed` ending at
    /// `stop` places, the highest in reverse postorder first, each reserved
    /// as the exit of a labeled block.
    ///
    /// A merge node that is already emitted, that the walk stops at, that an
    /// enclosing loop continues or breaks at (through blocks without code),
    /// that the bound does not admit, or that lies inside a loop `block` is
    /// outside of, past the loop's header, is left to whatever places it now.
    /// The last is a second entry into an irreducible loop: the loop places
    /// the block, and the entry stays a goto.
    fn reserve_merges(
        &mut self,
        block: BlockId,
        allowed: &Bound,
        stop: Option<BlockId>,
        which: Merges<'_>,
    ) -> Vec<BlockId> {
        let protected = match which {
            Merges::AfterTry(protected) => Some(protected),
            Merges::All | Merges::OutsideLoop(_) => None,
        };
        let placers = protected
            .into_iter()
            .flatten()
            .copied()
            .chain(protected.is_none().then_some(block));
        let mut pending: Vec<BlockId> = placers
            .flat_map(|placer| self.placed.get(placer).iter().copied())
            .filter(|&merge| {
                self.merge_labels[merge.index()] == MergeLabel::Free
                    && !self.is_visited(merge)
                    && Some(merge) != stop
                    && !self
                        .loop_targets
                        .contains_key(&self.through_trampolines(merge, stop).0)
                    && allowed.contains(merge)
                    && !self.enters_loop_body(block, merge)
                    && match which {
                        Merges::All => true,
                        Merges::OutsideLoop(lp) => !self.forest.contains(lp, merge),
                        Merges::AfterTry(_) => !self.is_claimed(merge),
                    }
            })
            .collect();
        pending.sort_unstable_by_key(|merge| core::cmp::Reverse(self.rank[merge.index()]));
        for merge in &pending {
            self.merge_labels[merge.index()] = MergeLabel::Open;
        }
        pending
    }

    /// Whether `merge` lies inside a loop that `block` lies outside of, past
    /// the loop's header: an edge from outside the loop into it, which the
    /// loop's header does not dominate.
    fn enters_loop_body(&self, block: BlockId, merge: BlockId) -> bool {
        let forest = &self.forest;
        let nested = forest.innermost(merge).and_then(|lp| {
            if forest.header(lp) == merge {
                forest.enclosing(lp)
            } else {
                Some(lp)
            }
        });
        nested.is_some_and(|lp| !forest.contains(lp, block))
            || self.unnested_loops.iter().any(|&lp| {
                forest.header(lp) != merge
                    && forest.contains(lp, merge)
                    && !forest.contains(lp, block)
            })
    }

    /// Whether `block` is the exit of an open labeled block.
    pub(super) fn is_reserved(&self, block: BlockId) -> bool {
        self.merge_labels[block.index()] != MergeLabel::Free
    }

    /// A `break` to the labeled block that ends at `target`, when one is open.
    pub(super) fn resolve_merge_transfer(&mut self, target: BlockId) -> Option<ControlNode> {
        let label = &mut self.merge_labels[target.index()];
        if *label == MergeLabel::Free {
            return None;
        }
        *label = MergeLabel::Used;
        Some(ControlNode::Break {
            label: Some(target),
        })
    }

    /// Close the labeled block that ends at `exit` over `nodes`: wrap them in
    /// it when a `break` names it, and leave them as they are otherwise.
    fn close_label(&mut self, exit: BlockId, nodes: &mut Vec<ControlNode>) {
        let label = core::mem::replace(&mut self.merge_labels[exit.index()], MergeLabel::Free);
        if label == MergeLabel::Used {
            let body = self.tables.seal(core::mem::take(nodes));
            nodes.push(ControlNode::Labeled { exit, body });
        }
    }

    pub(super) fn step_placement(
        &mut self,
        placement: &mut Placement<'cfg>,
        returned: Returned,
    ) -> Next<'cfg> {
        match core::mem::replace(&mut placement.awaiting, PlaceWait::Start) {
            PlaceWait::Start => {
                placement.awaiting = PlaceWait::Construct;
                Next::Call(
                    placement
                        .construct
                        .take()
                        .expect("a placement starts with its construct"),
                )
            }
            PlaceWait::Construct => {
                let (node, next) = returned.into_construct();
                placement.nodes.push(node);
                placement.follow = next;
                let falls = next.or_else(|| self.branch_falls_to_stop(node, placement.stop));
                self.after_construct(placement, falls)
            }
            PlaceWait::Continuation | PlaceWait::Merge => {
                placement.nodes.extend(returned.into_nodes());
                self.place_next(placement)
            }
            PlaceWait::Last => {
                placement.nodes.extend(returned.into_nodes());
                if let Some(exit) = placement.exit {
                    self.close_label(exit, &mut placement.nodes);
                }
                Next::Return(Returned::Placed {
                    nodes: core::mem::take(&mut placement.nodes),
                    next: None,
                })
            }
        }
    }

    /// Where a construct without a merge point goes on: a branch or dispatch
    /// whose arms end silently at the stop of its walk ends there when any of
    /// them can reach its end.
    fn branch_falls_to_stop(
        &mut self,
        node: ControlNode,
        stop: Option<BlockId>,
    ) -> Option<BlockId> {
        let branch = matches!(
            node,
            ControlNode::IfThenElse { .. } | ControlNode::Switch { .. }
        );
        stop.filter(|_| branch && !self.never_completes(node))
    }

    /// Go on after the construct, whose statements end at `falls` when
    /// control can reach their end.
    ///
    /// The code of the first merge node follows the construct, so control
    /// that leaves the end of the construct for any other block needs a
    /// transfer there first. A block that no emitted code enters by
    /// ordinary flow is not where the construct ends, even when it is the
    /// construct's merge point: the arms that would reach it end in an exit
    /// or a raise, and its code goes where its own predecessor is.
    fn after_construct(
        &mut self,
        placement: &mut Placement<'cfg>,
        falls: Option<BlockId>,
    ) -> Next<'cfg> {
        let first = *placement
            .pending
            .last()
            .expect("a placement has a merge node to place");
        // An arm that ends at a block of several successors without a branch
        // goes on where the construct does.
        let silent = self.silent_ends != placement.silent_before;
        let falls = falls.filter(|&target| {
            Some(target) == placement.stop
                || silent
                || self.is_visited(target)
                || self.is_reserved(target)
                || self.loop_targets.contains_key(&target)
                || self.entered_from_emitted_code(target)
        });
        match falls {
            Some(target) if target != first => {
                if Some(target) == placement.exit {
                    let label = self.resolve_merge_transfer(target);
                    placement.nodes.extend(label);
                } else {
                    placement.awaiting = PlaceWait::Continuation;
                    return Next::Call(Frame::Region(RegionWalk::new(
                        target,
                        placement.allowed.clone(),
                        Some(first),
                    )));
                }
            }
            _ => {}
        }
        self.place_next(placement)
    }

    /// Whether ordinary flow that a walk takes enters `block` from a block
    /// a walk emitted, directly or past blocks without code that pass it on.
    fn entered_from_emitted_code(&self, block: BlockId) -> bool {
        let cfg = self.cfg;
        let mut pending = alloc::vec![block];
        let mut passed = 0;
        while let Some(target) = pending.pop() {
            for id in cfg.incoming(target) {
                let edge = cfg.edge(id);
                let source = edge.source();
                if edge.kind().is_exceptional() || !self.walk_takes(id, self.classify_block(source))
                {
                    continue;
                }
                if self.is_visited(source) {
                    return true;
                }
                if passed < cfg.block_bound() && self.passes_flow_on(source) {
                    passed += 1;
                    pending.push(source);
                }
            }
        }
        false
    }

    /// Close the label of the next merge node and lift its code: toward the
    /// merge node after it, or toward the stop when it is the last. The walk
    /// that entered the construct goes on at the last merge node itself when
    /// the stop needs no label.
    fn place_next(&mut self, placement: &mut Placement<'cfg>) -> Next<'cfg> {
        let merge = placement
            .pending
            .pop()
            .expect("a placement places each merge node once");
        self.close_label(merge, &mut placement.nodes);
        // Where the code of the merge node goes on when it ends at a block of
        // several successors without a branch: where the construct does,
        // unless that is the stop.
        let follow = placement
            .follow
            .filter(|&follow| follow != merge && Some(follow) != placement.stop);
        if let Some(&following) = placement.pending.last() {
            placement.awaiting = PlaceWait::Merge;
            return Next::Call(Frame::Region(
                RegionWalk::new(merge, placement.allowed.clone(), Some(following))
                    .going_on_at(follow),
            ));
        }
        let exit_used = placement
            .exit
            .is_some_and(|exit| self.merge_labels[exit.index()] == MergeLabel::Used);
        if !exit_used {
            if let Some(exit) = placement.exit.take() {
                self.merge_labels[exit.index()] = MergeLabel::Free;
            }
            if follow.is_none() {
                return Next::Return(Returned::Placed {
                    nodes: core::mem::take(&mut placement.nodes),
                    next: Some(merge),
                });
            }
        }
        placement.awaiting = PlaceWait::Last;
        Next::Call(Frame::Region(
            RegionWalk::new(merge, placement.allowed.clone(), placement.stop).going_on_at(follow),
        ))
    }
}
