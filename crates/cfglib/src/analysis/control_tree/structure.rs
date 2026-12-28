//! CFG → control-tree structuring algorithm.
//!
//! Uses the dominator and post-dominator trees, dominance-proven natural
//! loops, and edge classifications to reconstruct structured control flow
//! from a [`Cfg`].

extern crate alloc;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::rc::Rc;
use alloc::vec::Vec;

use super::node::{BlockSpan, ControlNode};
use super::report::StructuringReport;
use super::tree::{ControlTree, Tables};
use crate::block::BlockId;
use crate::cfg::Cfg;
use crate::edge::{EdgeId, EdgeKind};
use crate::graph::dominator::{DominatorTree, PostDominatorTree};
use crate::graph::fanout::DenseFanout;
use crate::graph::loop_forest::{LoopForest, LoopId};
use crate::graph::traverse::reverse_postorder;
use crate::graph::view::{Direction, VirtualRoot};
use crate::region::{Handler, Region, RegionId};
use bound::Bound;
use completion::Completion;
use extent::ExtentWalk;

mod bound;
mod branches;
mod completion;
mod demote;
mod exits;
mod extent;
mod frames;
mod labels;
mod loops;
mod placement;
mod rejoin;
mod try_catch;
mod walk;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockFlowKind {
    LoopHeader,
    Conditional,
    Switch,
    BackEdge,
    Jump,
    Linear,
}

/// One entered loop, innermost last, resolving break/continue transfers.
struct LoopContext {
    /// The loop header block.
    header: BlockId,
    /// Block a `break` transfers to, when the loop has a recognized follow.
    follow: Option<BlockId>,
    /// The block that `follow` leads to through blocks without code, when
    /// that is another block: the follow does nothing on the way, so a
    /// transfer there leaves the loop as a `break` does.
    follow_lands_at: Option<BlockId>,
    /// Block a `continue` transfers to: the header, or a post-tested loop's
    /// condition latch.
    continue_target: BlockId,
    /// Set when a labeled break or continue named this loop.
    labeled: bool,
}

impl LoopContext {
    /// The blocks a transfer to resolves against this loop: the continue
    /// target, then the follow and the block it lands at when they are not
    /// the continue target.
    fn targets(&self) -> impl Iterator<Item = BlockId> {
        let continue_target = self.continue_target;
        core::iter::once(continue_target).chain(
            self.follow
                .into_iter()
                .chain(self.follow_lands_at)
                .filter(move |&target| target != continue_target),
        )
    }
}

/// The working state of one structuring run.
struct Structurer<'cfg, I, E> {
    cfg: &'cfg Cfg<I, E>,
    /// Post-dominators over dense block indices, rooted at a virtual block
    /// that also precedes the region metadata blocks the entry cannot reach.
    pdom: PostDominatorTree<usize>,
    /// Whether the entry reaches each block, by dense index.
    reachable: Vec<bool>,
    /// The blocks the handlers own: entries, filter funclets, and the blocks
    /// of known extents. Sweep roots.
    handler_roots: Vec<BlockId>,
    /// The state the walks that order the handler extents share.
    extents: ExtentWalk,
    /// Dominance-proven and explicitly tagged back-edge endpoint pairs.
    ///
    /// Machine frontends normally describe every native jump as
    /// [`EdgeKind::Jump`]. Keeping the structural result separately lets the
    /// structurer recover those loops without requiring frontends to mutate
    /// the lossless native edge classification.
    back_edges: BTreeSet<(BlockId, BlockId)>,
    /// For each edge, whether it is one of [`back_edges`](Self::back_edges).
    back_edge_ids: Vec<bool>,
    /// The class of each block (see [`classify`]).
    kinds: Vec<BlockFlowKind>,
    /// The loops, honoring tagged back edges, nested by the forest.
    forest: Rc<LoopForest>,
    /// The loops of the forest that are not properly nested, whose header
    /// does not dominate their latches: a membership test of a block scans
    /// them, as the forest's innermost loop does not name them.
    unnested_loops: Vec<LoopId>,
    /// The dominator tree: a merge node goes after the construct of its
    /// immediate dominator.
    dom: DominatorTree,
    /// For each block, the merge nodes its construct places after itself
    /// (see [`placement`]).
    placed: DenseFanout<BlockId, BlockId>,
    /// The reverse postorder from the entry, until the run takes it.
    order: Vec<BlockId>,
    /// Each block's place in the reverse postorder from the entry, by dense
    /// index; a block the entry cannot reach comes after all of them.
    rank: Vec<usize>,
    /// Which blocks end an open labeled block, by dense index.
    merge_labels: Vec<placement::MergeLabel>,
    /// Region anchor (first protected block in reverse postorder) → the
    /// regions anchored there, outermost (largest protected set) first.
    anchors: BTreeMap<BlockId, Vec<(RegionId, &'cfg Region)>>,
    visited: Vec<bool>,
    /// Blocks structured as if they held no instructions, by dense index.
    emptied: Vec<bool>,
    /// Blocks targeted by an emitted [`ControlNode::Goto`]; the label
    /// post-pass wraps their eventual emission in the matching label.
    goto_targets: BTreeSet<BlockId>,
    /// Latch blocks of emitted non-self-loop `DoWhile` loops (`latch != header`),
    /// which have no statement anchor unless demoted to `Endless` when a `Goto`
    /// targets them.
    do_while_latches: BTreeSet<BlockId>,
    /// Blocks whose label was already emitted (swept sequences, labeled
    /// loops), so the post-pass does not label them twice.
    labeled_blocks: BTreeSet<BlockId>,
    /// Enclosing loops, innermost last.
    loop_stack: Vec<LoopContext>,
    /// For each block an enclosing loop continues or breaks at, the positions
    /// of those loops in `loop_stack`, innermost last.
    loop_targets: BTreeMap<BlockId, Vec<usize>>,
    /// Where each loop is left, found on the first loop that needs it.
    exits: Option<exits::LoopExits>,
    /// Regions structured as [`ControlNode::TryCatch`].
    structured_regions: BTreeSet<u32>,
    /// The blocks no exception region names, as protected code, a handler
    /// entry, or declared handler extent. Region-claimed code never moves
    /// across structural boundaries, so code lifted out of its bound is
    /// bounded to these.
    unclaimed: Rc<BTreeSet<BlockId>>,
    /// For each block a handler names, the regions whose handlers do.
    handler_claims: BTreeMap<BlockId, Vec<u32>>,
    /// The goto targets the walk had not emitted when the goto was recorded,
    /// which the sweep emits, lowest block first. A target the walk emits
    /// later is skipped there: an emitted block stays emitted.
    unemitted_targets: BTreeSet<BlockId>,
    /// Unvisited targets that belong to a properly nested loop, keyed by
    /// `(innermost loop preorder position, reverse-postorder rank, block)`, so
    /// a closing loop can sweep its own escaped body blocks in `O(log V)`
    /// before popping its loop context.
    unemitted_in_loops: BTreeSet<(u32, usize, BlockId)>,
    /// Whether each block has already been indexed in `unemitted_in_loops`,
    /// avoiding repeated insertions when many gotos name one block.
    seen_unemitted: Vec<bool>,
    /// Entries popped from `unemitted_in_loops` because an enclosing
    /// `Bound::Set` excluded them, one bucket per active `Bound::Set` frame.
    /// Re-inserted when that frame exits so inner loops never re-scan them.
    set_bound_deferred: Vec<Vec<(u32, usize, BlockId)>>,
    /// How many walks ended at a block of several sequential successors and
    /// no branch: a walk that ends there goes on where the construct around
    /// it does, since which successor a run takes is the dialect's to know.
    silent_ends: u32,
    /// How many `try` bodies the frames being lifted lie in. Code that no
    /// region names is protected by none, so while a body is open the walk
    /// never inlines it there: the `try` would claim that its exceptions are
    /// caught.
    open_try_bodies: u32,
    /// Where the arms of a branch beside a diverging arm rejoin, for the
    /// last stop that needed it.
    rejoins: rejoin::Rejoins,
    report: StructuringReport,
    tables: Tables,
    /// Which nodes of `tables` control can never run to the end of.
    completion: Completion,
}

impl ControlTree {
    /// Structure a [`Cfg`] into a control tree, keeping the
    /// [`report`](Self::report) of exactly which parts degraded to
    /// unstructured flow.
    ///
    /// The structurer handles:
    /// - Structured flow: `IfThenElse`, `Loop` (classified pre-tested,
    ///   post-tested, or endless through [`LoopKind`](super::LoopKind)),
    ///   `Switch` with an explicit default arm and case edge identities
    /// - Loop transfers: `Break` / `Continue` derived from natural-loop
    ///   membership, labeled when they cross an enclosing loop
    /// - Merge nodes: a block that forward edges from two or more blocks
    ///   enter follows the construct of its immediate dominator after a
    ///   [`Labeled`](super::ControlNode::Labeled) block, and transfers to it
    ///   from inside are `Break`s that name it (see below)
    /// - Exception regions: `TryCatch` when every handler has a complete
    ///   [`HandlerBody`](crate::HandlerBody) and one `try` can hold the
    ///   protected code (ordinary flow enters it at its first block only, and
    ///   none of it is already emitted or outside the enclosing bound);
    ///   multiple `Finally` handlers concatenate in declaration order. When
    ///   ordinary flow from the protected code or a catch arm runs into the
    ///   region's first finally, as a lowering that keeps one copy of the
    ///   finally emits it, the `try` body and the catch arms end at its entry:
    ///   that flow is the `try` completing, which runs the finally
    /// - Unstructured flow: `Label` / `Goto`, only for a second entry into an
    ///   irreducible loop and for a transfer that leaves the bound of a `try`
    ///   body, a handler, or a loop for code the construct may not hold
    ///
    /// Other regions remain ordinary control flow: the structurer does not
    /// guess which blocks belong inside a handler, and does not show protected
    /// code outside the `try` that raises into its handler.
    ///
    /// A `try` body holds the protected code of its region and nothing else:
    /// code that no region protects may raise what the handlers do not catch,
    /// so a `try` around it would claim that they do. Code the protected body
    /// leads to that no region names follows the `try` when it is where the
    /// region resumes or a merge node of a protected block, as code a loop
    /// leads to follows the loop, and is otherwise reached by a goto. A
    /// frontend whose exception table leaves out code that cannot raise, such
    /// as the `return` of a source `try { ...; return x; }`, states that code
    /// as protected to keep it in the `try`. Code that another region
    /// protects or handles stays outside too, behind a goto.
    /// **No owned code is ever dropped** (see below): a transfer refused at a
    /// structural boundary becomes an explicit [`ControlNode::Goto`], and
    /// every owned block the structured walk did not emit (refused targets,
    /// handler pads entered only through exception edges, dead pads and their
    /// tails, filter funclets) is appended at the end under its label. The
    /// tree's [`report`](Self::report) lists every emitted goto, swept block,
    /// and unstructured region so consumers can degrade per construct instead
    /// of guessing from the tree shape.
    ///
    /// # Merge nodes
    ///
    /// A *merge node* is a block that forward edges from two or more blocks
    /// enter; a back edge, an exception edge, and an edge from a block
    /// without code that passes flow on do not count as their own. It follows
    /// the construct of its immediate dominator, in the statements that hold
    /// that construct, after a [`Labeled`](super::ControlNode::Labeled) block
    /// that holds the construct: Ramsey's rule ("Beyond Relooper", PACMPL 6,
    /// ICFP 2022). The merge nodes of one construct nest in reverse
    /// postorder, the lowest innermost, so code reaches each from inside a
    /// labeled block that ends before it. A merge node outside a loop whose
    /// dominator lies inside the loop follows the outermost such loop
    /// instead, since a loop here runs its body again where Ramsey's loop
    /// form ends. A block that one forward edge enters is code in place, in
    /// the arm that edge leaves, even outside the loop that arm is in.
    ///
    /// The construct still rejoins at its merge point, below, and its arms
    /// still end there silently, so a labeled block that no `break` names is
    /// left out: when the merge point is the only merge node, a tree has a
    /// labeled block only for a transfer from deeper inside an arm. On a
    /// reducible graph without exception regions, no transfer needs a goto.
    ///
    /// # Merge points and exit-free regions
    ///
    /// A branch or switch rejoins at the immediate post-dominator of its
    /// block, read from a [`PostDominatorTree`]. That tree joins every exit
    /// to a virtual exit, and [`PostNode::Exit`](crate::PostNode::Exit) means the block has no merge
    /// point: its arms never rejoin, so each runs to its own end. A merge
    /// beyond the enclosing construct, such as the code after a `try` for a
    /// branch in a handler, is no merge point either. Such a branch is the
    /// last statement of what holds it, so an arm that reaches the block where
    /// that construct goes on ends there: a handler arm that completes the
    /// handler while the other arm rethrows falls out of the handler, and
    /// needs no goto.
    ///
    /// A diverging arm alone does not stop the other arms from rejoining.
    /// When a branch without a merge point lies in a walk that ends at a
    /// stop, such as the continuation of a `try` for a branch in a handler,
    /// and two or more of its arms reach that stop, those arms rejoin at the
    /// immediate post-dominator of the branch in the code that runs up to the
    /// stop, with the arms that never reach it left out:
    ///
    /// ```text
    /// catch { if (a) { x } else if (b) { y } else { throw }; z }
    /// ```
    ///
    /// rejoins at `z`, and the walk goes on there after the branch. A branch
    /// with only one arm that reaches the stop has no such merge: that arm
    /// runs on to the stop inside the branch.
    ///
    /// A walk without a stop, such as the body of a function outside any
    /// `try` or of a loop, ends at the exits of its code: the blocks that
    /// leave the function, and those whose every step is a transfer, such as
    /// the latch of the loop whose body the walk is. The graph does not tell
    /// the `throw` beside the join from the `return` after it, but the arms
    /// do: the exits that two or more arms of the branch reach end the walk,
    /// and an exit that one arm alone reaches is that arm diverging, so
    ///
    /// ```text
    /// switch (k) { case 1: p; break; case 2: q; break; default: throw; } z; return
    /// ```
    ///
    /// rejoins at `z` as well. A branch whose arms share no exit, such as
    /// `if (a) { return } z`, keeps its form.
    ///
    /// A region that no path leaves, such as a server loop or a spin on a
    /// failed check, has no exit to post-dominate, so the tree cuts it: it
    /// joins the blocks that close the region's loops to the virtual exit.
    /// Facts about blocks outside such a region are unchanged, but a branch
    /// with an arm that never exits has no merge point even when its other
    /// arm leads to an exit:
    ///
    /// ```text
    /// entry --true--> spin (loops on itself)      if { loop { spin } } else { out }
    /// entry --false--> out (returns)
    /// ```
    ///
    /// A tree that left such regions out would make `out` the merge and give
    /// `if { loop { spin } }; out`, and a graph with no exit at all would need
    /// an arbitrary block as the exit. With the cut, the exiting arm is the
    /// `else` arm, and a transfer into an exit-free region stays explicit:
    /// when two arms enter the same exit-free loop, the loop is a merge node,
    /// and the arms break out of the labeled block it follows instead of
    /// ending silently.
    ///
    /// # Blocks without code
    ///
    /// A block without instructions (or one the caller treats as empty) that
    /// only passes flow on to one successor emits nothing, so no label could
    /// name it. A transfer into it is a transfer to that successor: the walk
    /// goes on there whether the block was already passed or lies beyond the
    /// bound, and a `break` or goto names the block that carries code. Such
    /// a block is no merge node either; the edges into it count as edges
    /// into its successor. A loop whose follow is such a block leaves at the
    /// block the follow leads to as well: a transfer there from inside the
    /// loop is a `break`, so the latch of an outer `for` that a `continue
    /// outer` and the end of the inner loop both reach, past a block without
    /// code, runs once after the inner loop.
    ///
    /// # Arms that revisit earlier code
    ///
    /// A switch owns an arm's entry block only when nothing emitted, claimed,
    /// or placed it before. An arm that targets other code, such as the
    /// enclosing loop's header, a shared tail, a merge node, or the block a
    /// sibling arm already owns (a default that shares a case's target), is a
    /// transfer: a `Continue`, a `Break`, or a [`ControlNode::Goto`]. The
    /// block is never emitted a second time, and a case that jumps back to its
    /// own loop header cannot recurse without end.
    ///
    /// # Code the entry does not reach
    ///
    /// A block is *owned* when the entry reaches it, or when a handler owns
    /// it: a handler entry, a filter funclet, or a block of a known handler
    /// extent. The tree holds the instructions of each owned block exactly
    /// once, whether or not an exception edge leads into the handler: a catch
    /// pad is dead when no call unwinds into it, yet its body is the source of
    /// a catch clause and still code. Code that only dead code reaches is
    /// dropped, and so is a protected block the entry cannot reach: such a
    /// block is unreachable source, not part of any handler. The exception
    /// is a goto — a transfer out of owned code to a block nothing owns finds
    /// its label, because the sweep emits that block and whatever it then
    /// names.
    ///
    /// - A handler body is lifted inside its handler: the walk from the pad,
    ///   then the rest of the extent that the entry cannot reach, in flow
    ///   order. The enclosing loop's bound holds the dead blocks that feed the
    ///   loop, and the handler's bound adds its own dead extent, so a tail that
    ///   cannot reach the loop stays in the handler. A pad of a region that
    ///   has not been structured yet stays with that region.
    /// - A reachable block of an extent that the walk did not reach waits for
    ///   the sweep, as it always has.
    /// - Branches in dead owned code merge as if the function began there too,
    ///   so a dead pad's `if` rejoins like any other; the post-dominator tree
    ///   is rooted at a virtual block that precedes the entry and every block
    ///   the entry misses. That changes no fact about a block the entry
    ///   reaches, and only blocks the entry reaches can pick a loop's follow.
    ///
    /// A region is well formed when its handlers' entries and extents are not
    /// among its protected blocks and ordinary flow enters them only from
    /// their own extent, or enters the region's first finally from the
    /// protected code or another handler of the region. The tree of a graph
    /// that breaks this may hold a block in two places, since the block is
    /// both a handler's and a loop's.
    ///
    /// # Stack depth
    ///
    /// Nothing here recurses on the nesting depth of the input, so the depth
    /// is bounded by memory, not by the call stack. Structuring keeps a stack
    /// of frames in the heap, one for every nested construct — an `if` arm,
    /// each link of an `else if` chain, a loop body, a switch arm, a `try`
    /// body or handler — and places the goto labels with a stack of its own.
    /// The same holds for the pseudocode printer
    /// ([`write_pseudocode`](Self::write_pseudocode)),
    /// [`preorder`](Self::preorder), [`walk`](Self::walk), and
    /// [`for_each_instruction`](Self::for_each_instruction).
    ///
    /// Time and memory grow linearly with the nesting of loops, `if`s,
    /// `switch`es, and labels, and with the number of handlers and the blocks
    /// they share. A loop's blocks are read from a
    /// [`LoopForest`](crate::LoopForest), not copied per loop. Where a loop
    /// with no recognized test is left is found for every loop at once, or
    /// read from the set of blocks that bounds the loop when that set is
    /// smaller than the loop. The order of a handler's extent is read from a
    /// walk that skips the blocks that cannot reach the extent. The exceptions
    /// are the input's own size and the loops that are not nested properly:
    ///
    /// - Each nested `try` region, and each handler with a known extent, names
    ///   its own set of blocks, so `n` nested regions are an input of size
    ///   quadratic in `n`, and structuring them costs about that size.
    /// - A loop with no recognized test that is irreducible (its header does
    ///   not dominate its latches), or that lies in the bound of a loop that
    ///   is not the loop around it, scans its blocks for its follow, which
    ///   costs the size of the loop.
    /// - A branch without a merge point beside a diverging arm finds where
    ///   its other arms rejoin from the post-dominators of the code still to
    ///   emit up to its walk's stop. Those are kept for the last stop that
    ///   needed them, so a chain of branches toward one stop reads that code
    ///   once, and each switch to another stop reads the code up to it again.
    ///   In a walk without a stop, the exits that end the code depend on the
    ///   branch, so each such branch reads the code it reaches: a chain of `n`
    ///   guards such as `if (a) { return }` costs `n` times the code after
    ///   them.
    ///
    /// The text of the pseudocode is quadratic in any nesting, since each
    /// level indents every line it holds.
    ///
    /// # Panics
    ///
    /// Panics (debug) when a [`HandlerBody::Known`](crate::HandlerBody::Known)
    /// omits its own handler entry — a frontend bug; release builds treat such
    /// a region as unstructured flow.
    ///
    /// # Examples
    ///
    /// ```
    /// use cfglib::{Cfg, ControlNode, ControlTree, EdgeKind};
    ///
    /// // entry --true--> body --jump--> entry, entry --false--> exit
    /// let mut cfg = Cfg::<&str>::new();
    /// let body = cfg.new_block();
    /// let exit = cfg.new_block();
    /// cfg.block_mut(cfg.entry()).push("test");
    /// cfg.block_mut(body).push("work");
    /// cfg.block_mut(exit).push("done");
    /// cfg.add_edge(cfg.entry(), body, EdgeKind::ConditionalTrue);
    /// cfg.add_edge(cfg.entry(), exit, EdgeKind::ConditionalFalse);
    /// cfg.add_edge(body, cfg.entry(), EdgeKind::Jump);
    ///
    /// let tree = ControlTree::compute(&cfg);
    /// assert!(tree.report().is_fully_structured());
    /// let loops = tree
    ///     .preorder()
    ///     .filter(|&id| matches!(tree.node(id), ControlNode::Loop { .. }))
    ///     .count();
    /// assert_eq!(loops, 1);
    /// ```
    #[must_use]
    pub fn compute<I, E>(cfg: &Cfg<I, E>) -> Self {
        Structurer::new(cfg, &[]).run()
    }

    /// Structure a [`Cfg`] as if the blocks of `empty` held no instructions.
    ///
    /// The structurer reads only how many instructions a block has, so the
    /// result, report included, is the tree [`compute`](Self::compute)
    /// gives for a copy of `cfg` whose `empty` blocks were cleared: an emptied
    /// block has no [`ControlNode::Block`] or [`ControlNode::Return`] leaf, its
    /// condition spans are empty, and an emptied block with a single
    /// [`EdgeKind::Jump`](crate::EdgeKind) successor is a trampoline that a
    /// `break` or `continue` routes through. `cfg` is not copied or changed.
    ///
    /// A lifter uses this for blocks whose only instruction is a pure transfer
    /// that the structure already expresses, such as the jump a source `break`
    /// compiles to.
    ///
    /// # Panics
    ///
    /// Panics when a block of `empty` lies beyond `cfg`'s
    /// [`block_bound`](Cfg::block_bound), and under the conditions of
    /// [`compute`](Self::compute).
    ///
    /// # Examples
    ///
    /// ```
    /// use cfglib::{Cfg, ControlTree, EdgeKind};
    ///
    /// // entry --true--> hop --jump--> exit; entry --false--> exit
    /// let mut cfg = Cfg::<&str>::new();
    /// let hop = cfg.new_block();
    /// let exit = cfg.new_block();
    /// cfg.block_mut(cfg.entry()).push("test");
    /// cfg.block_mut(hop).push("jmp");
    /// cfg.block_mut(exit).push("done");
    /// cfg.add_edge(cfg.entry(), hop, EdgeKind::ConditionalTrue);
    /// cfg.add_edge(cfg.entry(), exit, EdgeKind::ConditionalFalse);
    /// cfg.add_edge(hop, exit, EdgeKind::Jump);
    ///
    /// let tree = ControlTree::compute_treating_empty(&cfg, &[hop]);
    /// let text = tree
    ///     .to_pseudocode(|sink, point| {
    ///         sink.write_str(cfg.block(point.block).instructions()[point.inst_idx])
    ///     })
    ///     .unwrap();
    /// assert!(!text.contains("jmp"));
    /// ```
    #[must_use]
    pub fn compute_treating_empty<I, E>(cfg: &Cfg<I, E>, empty: &[BlockId]) -> Self {
        Structurer::new(cfg, empty).run()
    }
}

impl<'cfg, I, E> Structurer<'cfg, I, E> {
    fn new(cfg: &'cfg Cfg<I, E>, empty: &[BlockId]) -> Self {
        let mut emptied = alloc::vec![false; cfg.block_bound()];
        for block in empty {
            emptied[block.index()] = true;
        }
        let dom = DominatorTree::compute(cfg);
        // The structurer also lays out code the entry cannot reach, so its
        // loops are those of the live program and of that code alike.
        let forest = Rc::new(LoopForest::compute_all(cfg, &dom));
        let back_edges: BTreeSet<(BlockId, BlockId)> = forest
            .loops()
            .flat_map(|lp| {
                let header = forest.header(lp);
                forest.latches(lp).iter().map(move |&latch| (latch, header))
            })
            .collect();
        let mut reachable = alloc::vec![false; cfg.block_bound()];
        for block in cfg.block_ids() {
            reachable[block.index()] = dom.is_reachable(block);
        }
        // The post-dominator tree holds only the blocks its root reaches. The
        // structurer emits code the entry cannot reach — a handler pad with no
        // exception edge, a filter funclet — and every such block needs merge
        // points too, so the root also precedes each block the entry misses.
        let mut roots: Vec<BlockId> = core::iter::once(cfg.entry())
            .chain(cfg.block_ids().filter(|block| !reachable[block.index()]))
            .collect();
        roots.sort_unstable();
        roots.dedup();
        let claims = region_claims(cfg);
        let mut extents = ExtentWalk::default();
        let order = reverse_postorder(cfg, cfg.entry(), Direction::Forward);
        let mut rank = alloc::vec![usize::MAX; cfg.block_bound()];
        for (place, block) in order.iter().enumerate() {
            rank[block.index()] = place;
        }
        let unnested_loops = forest.loops().filter(|&lp| !forest.is_nested(lp)).collect();
        let mut back_edge_ids = alloc::vec![false; cfg.edge_bound()];
        for edge in cfg.edge_ids() {
            let ends = cfg.edge(edge);
            back_edge_ids[edge.index()] = back_edges.contains(&(ends.source(), ends.target()));
        }
        let mut kinds = alloc::vec![BlockFlowKind::Linear; cfg.block_bound()];
        for block in cfg.block_ids() {
            kinds[block.index()] = classify(cfg, &back_edge_ids, block);
        }
        Self {
            cfg,
            pdom: PostDominatorTree::compute(&VirtualRoot::new(cfg, &roots)),
            handler_roots: try_catch::handler_roots(cfg, &mut extents, |block| {
                !emptied[block.index()] && !cfg.block(block).instructions().is_empty()
            }),
            reachable,
            back_edges,
            back_edge_ids,
            kinds,
            forest,
            unnested_loops,
            dom,
            placed: DenseFanout::default(),
            order,
            rank,
            merge_labels: alloc::vec![placement::MergeLabel::Free; cfg.block_bound()],
            anchors: BTreeMap::new(),
            visited: alloc::vec![false; cfg.block_bound()],
            emptied,
            goto_targets: BTreeSet::new(),
            do_while_latches: BTreeSet::new(),
            labeled_blocks: BTreeSet::new(),
            loop_stack: Vec::new(),
            loop_targets: BTreeMap::new(),
            exits: None,
            extents,
            structured_regions: BTreeSet::new(),
            unclaimed: Rc::new(claims.unclaimed),
            handler_claims: claims.handlers,
            unemitted_targets: BTreeSet::new(),
            unemitted_in_loops: BTreeSet::new(),
            seen_unemitted: alloc::vec![false; cfg.block_bound()],
            set_bound_deferred: Vec::new(),
            silent_ends: 0,
            open_try_bodies: 0,
            rejoins: rejoin::Rejoins::default(),
            report: StructuringReport::default(),
            tables: Tables::new(),
            completion: Completion::default(),
        }
    }

    fn run(mut self) -> ControlTree {
        let cfg = self.cfg;
        let order = core::mem::take(&mut self.order);
        self.anchors = try_catch::region_anchors(cfg, &order);
        self.placed = self.merges_by_placer();
        let mut body = self.lift_region(cfg.entry(), Bound::Whole, None);
        debug_assert!(
            self.set_bound_deferred.is_empty(),
            "every Bound::Set frame popped its deferred bucket"
        );

        // Completeness sweep: emit every block the structured walk refused or
        // never reached, each under its label so the boundary `Goto`s and
        // exception edges that lead there stay resolvable. The entry's blocks
        // come first, then the handlers' own blocks — a pad with no exception
        // edge or a funclet carries code, though no edge from the entry leads
        // to it. A block that only passes flow on holds nothing to emit: the
        // walks that passed it went on where it leads.
        let sweep_order = self.sweep_order(&order);
        // A block that is emitted stays emitted, so the sweep only moves
        // forward through the order.
        let mut next = 0;
        while let Some(offset) = sweep_order[next..]
            .iter()
            .position(|&block| !self.is_visited(block) && !self.passes_flow_on(block))
        {
            next += offset;
            self.sweep(sweep_order[next], &mut body);
        }
        // A goto always finds its label: the target of one that left a handler
        // for code only that handler reaches is swept too, and so is whatever
        // the sweep then names. The targets come lowest block first, and a
        // sweep may name a lower one.
        while let Some(target) = self.unemitted_targets.pop_first() {
            if !self.is_visited(target) {
                self.sweep(target, &mut body);
            }
        }

        // A goto to a block that emitted nothing goes to the code that the
        // flow from it leads to.
        let root_body = self.tables.seal(body);
        let ends = self.settle_goto_targets();
        let root_body = self.label_ends(root_body, ends);

        // Exact labeling: demote any `DoWhile` loop whose latch is targeted by
        // a goto so its test becomes a labelable `IfThenElse`, then wrap the
        // emission of every goto target that has no label yet; whatever cannot
        // be anchored is a dangling goto worth reporting.
        let mut pending_labels: BTreeSet<BlockId> = self
            .goto_targets
            .difference(&self.labeled_blocks)
            .copied()
            .collect();
        self.demote_targeted_do_whiles(root_body, &pending_labels);
        self.apply_labels(root_body, &mut pending_labels);
        self.report.unresolved_labels.extend(pending_labels);
        for (id, region) in cfg.regions() {
            // Inert tombstones (removed regions) carry nothing to structure.
            if region.protected_blocks.is_empty() && region.handlers.is_empty() {
                continue;
            }
            if !self.structured_regions.contains(&id.0) {
                self.report.unstructured_regions.push(id);
            }
        }

        // A body of one statement is that statement.
        let root = match self.tables.body(root_body) {
            &[only] => only,
            _ => self.tables.push_node(ControlNode::Sequence(root_body)),
        };
        self.tables.finish(root, self.report)
    }

    /// Emit the code at `pending`, which nothing structured reached, under
    /// its label at the end of `body`.
    fn sweep(&mut self, pending: BlockId, body: &mut Vec<ControlNode>) {
        let pending_body = self.lift_region(pending, Bound::Whole, None);
        self.append_swept(pending, pending_body, body);
    }

    /// Record and append a non-empty swept block's lifted statements to `body`,
    /// wrapping them in a `Label` unless `pending` is already labeled.
    pub(super) fn append_swept(
        &mut self,
        pending: BlockId,
        pending_body: Vec<ControlNode>,
        body: &mut Vec<ControlNode>,
    ) {
        if pending_body.is_empty() {
            return;
        }
        self.report.swept_blocks.push(pending);
        if self.labeled_blocks.insert(pending) {
            let swept = self.tables.seal(pending_body);
            body.push(ControlNode::Label {
                block: pending,
                body: swept,
            });
        } else {
            // A labeled loop headed by `pending` already carries the label: a
            // second one would name the block twice.
            body.extend(pending_body);
        }
    }

    /// The blocks the completeness sweep walks, in order: reverse postorder
    /// from the entry, then the handlers' own blocks the entry misses.
    fn sweep_order(&self, order: &[BlockId]) -> Vec<BlockId> {
        let mut listed = alloc::vec![false; self.cfg.block_bound()];
        let mut sweep = order.to_vec();
        for block in order {
            listed[block.index()] = true;
        }
        for &root in &self.handler_roots {
            if !core::mem::replace(&mut listed[root.index()], true) {
                sweep.push(root);
            }
        }
        sweep
    }

    /// Whether an exception region names `block`.
    fn is_claimed(&self, block: BlockId) -> bool {
        !self.unclaimed.contains(&block)
    }

    /// Whether control can never reach the end of `node`, a construct whose
    /// child bodies are stored: see [`Completion`].
    fn never_completes(&mut self, node: ControlNode) -> bool {
        self.completion.never_completes(&self.tables, node)
    }

    fn is_visited(&self, block: BlockId) -> bool {
        self.visited[block.index()]
    }

    fn visit(&mut self, block: BlockId) {
        self.visited[block.index()] = true;
    }

    fn is_back_edge(&self, edge: EdgeId) -> bool {
        self.back_edge_ids[edge.index()]
    }

    /// The target of the back edge that leaves `block` by sequential flow.
    ///
    /// An exception edge is not sequential flow, so a handler entry that
    /// dominates its protected block does not make that block a latch: the
    /// block keeps its ordinary successors and the handler arm carries the
    /// transfer to the header.
    fn flow_back_edge_target(&self, block: BlockId) -> Option<BlockId> {
        let cfg = self.cfg;
        cfg.outgoing(block)
            .find(|&edge| !cfg.edge(edge).kind().is_exceptional() && self.is_back_edge(edge))
            .map(|edge| cfg.edge(edge).target())
    }

    fn classify_block(&self, block: BlockId) -> BlockFlowKind {
        self.kinds[block.index()]
    }

    /// Whether the walk out of the source of `edge`, a block of `kind`,
    /// takes the edge: a branch takes its true and false edges, a dispatch
    /// and a loop header all of theirs, a latch its back edge, a block that
    /// jumps its first jump, and any other block its sequential successor
    /// when it has only one. A block with several sequential successors and
    /// no branch ends the walk, so it takes none of them.
    fn walk_takes(&self, edge: EdgeId, kind: BlockFlowKind) -> bool {
        let cfg = self.cfg;
        let source = cfg.edge(edge).source();
        match kind {
            BlockFlowKind::LoopHeader | BlockFlowKind::Switch => true,
            BlockFlowKind::Conditional => matches!(
                cfg.edge(edge).kind(),
                EdgeKind::ConditionalTrue | EdgeKind::ConditionalFalse
            ),
            BlockFlowKind::BackEdge => self.is_back_edge(edge),
            BlockFlowKind::Jump => {
                cfg.outgoing(source)
                    .find(|&out| cfg.edge(out).kind() == EdgeKind::Jump)
                    == Some(edge)
            }
            BlockFlowKind::Linear => {
                let mut flow = cfg
                    .outgoing(source)
                    .filter(|&out| !cfg.edge(out).kind().is_exceptional());
                flow.next().is_some() && flow.next().is_none()
            }
        }
    }

    /// How many instructions the structure sees in `block`: none for a block
    /// the caller emptied.
    fn instruction_count(&self, block: BlockId) -> usize {
        if self.emptied[block.index()] {
            0
        } else {
            self.cfg.block(block).instructions().len()
        }
    }

    /// The span of every instruction of `block`.
    fn whole_span(&self, block: BlockId) -> BlockSpan {
        BlockSpan::whole(block, self.instruction_count(block))
    }

    /// Emit `block`'s instructions as a leaf; a block without instructions
    /// has nothing to emit.
    fn push_block(&self, result: &mut Vec<ControlNode>, block: BlockId) {
        let span = self.whole_span(block);
        if !span.is_empty() {
            result.push(ControlNode::Block(span));
        }
    }

    /// Whether exactly one edge that is not a back edge enters `block`: the
    /// edge being lifted is its only way in, so its code can follow there.
    fn sole_forward_entry(&self, block: BlockId) -> bool {
        let mut forward = self
            .cfg
            .incoming(block)
            .filter(|&edge| !self.is_back_edge(edge));
        forward.next().is_some() && forward.next().is_none()
    }
}

/// How `block` leaves, with `is_back` telling the back edges by edge index:
/// a loop header when a back edge enters it, a branch for a true and a false
/// edge or a case edge, a latch for a back edge by sequential flow, and
/// otherwise a block that jumps or one that falls through.
fn classify<I, E>(cfg: &Cfg<I, E>, is_back: &[bool], block: BlockId) -> BlockFlowKind {
    if cfg.incoming(block).any(|edge| is_back[edge.index()]) {
        return BlockFlowKind::LoopHeader;
    }
    let (mut on_true, mut on_false, mut case, mut jump, mut back) =
        (false, false, false, false, false);
    for edge in cfg.outgoing(block) {
        let kind = cfg.edge(edge).kind();
        match kind {
            EdgeKind::ConditionalTrue => on_true = true,
            EdgeKind::ConditionalFalse => on_false = true,
            EdgeKind::SwitchCase => case = true,
            EdgeKind::Jump => jump = true,
            _ => {}
        }
        back |= !kind.is_exceptional() && is_back[edge.index()];
    }
    if on_true && on_false {
        BlockFlowKind::Conditional
    } else if case {
        BlockFlowKind::Switch
    } else if back {
        BlockFlowKind::BackEdge
    } else if jump {
        BlockFlowKind::Jump
    } else {
        BlockFlowKind::Linear
    }
}

/// The only sequential successor of `block`, and how many sequential edges
/// leave it, counted up to two.
fn sole_flow_successor<I, E>(cfg: &Cfg<I, E>, block: BlockId) -> (Option<BlockId>, usize) {
    let mut flow = cfg
        .outgoing(block)
        .filter(|&edge| !cfg.edge(edge).kind().is_exceptional());
    match (flow.next(), flow.next()) {
        (None, _) => (None, 0),
        (Some(only), None) => (Some(cfg.edge(only).target()), 1),
        (Some(_), Some(_)) => (None, 2),
    }
}

fn has_edge_kind<I, E>(cfg: &Cfg<I, E>, edges: &[EdgeId], kind: EdgeKind) -> bool {
    edges.iter().any(|&edge| cfg.edge(edge).kind() == kind)
}

/// How a block with outgoing `edges` branches: [`BlockFlowKind::Conditional`]
/// for a true and a false edge, [`BlockFlowKind::Switch`] for a case edge, and
/// `None` for a block that does not branch.
fn branching<I, E>(cfg: &Cfg<I, E>, edges: &[EdgeId]) -> Option<BlockFlowKind> {
    if has_edge_kind(cfg, edges, EdgeKind::ConditionalTrue)
        && has_edge_kind(cfg, edges, EdgeKind::ConditionalFalse)
    {
        Some(BlockFlowKind::Conditional)
    } else if has_edge_kind(cfg, edges, EdgeKind::SwitchCase) {
        Some(BlockFlowKind::Switch)
    } else {
        None
    }
}

/// Successors reached by sequential control flow, excluding exception edges.
fn flow_successors<I, E>(cfg: &Cfg<I, E>, block: BlockId) -> Vec<BlockId> {
    cfg.outgoing(block)
        .filter(|&edge| !cfg.edge(edge).kind().is_exceptional())
        .map(|edge| cfg.edge(edge).target())
        .collect()
}

/// What the exception regions name, read in one pass over them.
struct Claims {
    /// The blocks no region names: neither protected, nor a handler entry, nor
    /// part of a declared handler extent.
    unclaimed: BTreeSet<BlockId>,
    /// For each block some handler names (its entry or a block of its known
    /// extent), the regions whose handlers do, in region order.
    handlers: BTreeMap<BlockId, Vec<u32>>,
}

fn region_claims<I, E>(cfg: &Cfg<I, E>) -> Claims {
    let mut claimed: BTreeSet<BlockId> = BTreeSet::new();
    let mut handlers: BTreeMap<BlockId, Vec<u32>> = BTreeMap::new();
    for (id, region) in cfg.regions() {
        claimed.extend(region.protected_blocks.iter().copied());
        for block in region.handlers.iter().flat_map(Handler::blocks) {
            claimed.insert(block);
            let regions = handlers.entry(block).or_default();
            if regions.last() != Some(&id.0) {
                regions.push(id.0);
            }
        }
    }
    Claims {
        unclaimed: cfg
            .block_ids()
            .filter(|block| !claimed.contains(block))
            .collect(),
        handlers,
    }
}
