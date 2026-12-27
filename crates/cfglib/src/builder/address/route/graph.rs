//! Phase 2: the unwind edges, with one activation of a funclet for each
//! context.

extern crate alloc;

use alloc::collections::btree_map::Entry;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use super::trie::{NodeId, Tries};
use super::{HopEnd, UnwindEnd, UnwindHop, UnwindRoute, check_paths, range_positions};
use crate::block::{BasicBlock, BlockId};
use crate::builder::address::{
    AddressBuildError, AddressEdgeInfo, AddressGraph, AddressInstruction, AddressSpace,
};
use crate::cfg::Cfg;
use crate::edge::{Edge, EdgeId, EdgeKind};
use crate::flow::{EdgeRole, Flow};
use crate::identity::slot;

impl<I: AddressInstruction + Clone, E: Clone> AddressGraph<I, E> {
    /// Adds the unwind edges of `routes`, exactly.
    ///
    /// Run this after the caller finished the other edits of the graph: it
    /// finds each address through [`instruction_blocks`](Self::instruction_blocks),
    /// and it reads the returns of the funclets from the edges that exist.
    /// Blocks can be split before the call, but each protected instruction,
    /// each funclet entry and each handler must lead its block.
    ///
    /// The code of a funclet is everything that runs in its frame: the blocks
    /// that control reaches from the entry along edges that are not unwind
    /// edges or call edges, and the handlers of the instructions in it that a
    /// route protects, with their code. A handler that a way enters after the
    /// funclet returned is no code of the funclet: the runtime leaves the
    /// funclet to enter it, also when an instruction of the funclet raises. A
    /// block of the funclet that returns, or that
    /// ends in a tail jump with no edge, is a return of the funclet. A funclet
    /// that never returns has no return: no unwind edge leaves it, and that
    /// is no error.
    ///
    /// Each distinct list of paths that follows a funclet gets its own
    /// instance of the funclet, and a funclet that runs inside an instance of
    /// another one is a part of that instance. The first instance uses the
    /// original blocks that the function itself does not reach. Every other
    /// block of an instance is a new block with a copy of the instructions
    /// and of every edge, where each target in the code of the funclet is the
    /// block of the same instance. The copies belong to no region and are not
    /// in [`instruction_blocks`](Self::instruction_blocks), which keeps the
    /// original block of each address.
    ///
    /// For each protected instruction that
    /// [retains an exception edge](AddressInstruction::retains_exception_edge)
    /// the call adds an [`EdgeRole::Route`] edge to the first instance of each
    /// way, and an edge from each return of an instance to the next instance
    /// or to the handler block. There is one edge for each pair of source
    /// and target block. The `route` of the edge names the first route that
    /// states it. An [`UnwindEnd::Resume`] edge is an [`EdgeRole::Continue`]
    /// edge, of kind [`EdgeKind::ExceptionContinue`], from the protected
    /// block to itself, and [`UnwindEnd::Propagate`] adds no edge. A way that
    /// ends with [`UnwindEnd::Jump`] adds no edge to the jump: the edge of the
    /// jump keeps its kind and leads to the instance of its first funclet. An
    /// instruction with the end [`UnwindEnd::Abandon`] has, in each instance of
    /// its funclet, the ways that the instance has behind
    /// [`UnwindStep::Abandoned`](super::UnwindStep::Abandoned).
    ///
    /// The result lists the hops of each source block that has a way, so the
    /// consumer can also see the ways that have no edge, and the opaque calls
    /// of each way. It is sorted by source block and end.
    ///
    /// # Errors
    ///
    /// Returns an [`AddressBuildError`] when a protected range is empty or
    /// does not start and end on instruction starts, when a funclet entry or a
    /// handler is no instruction start
    /// ([`AddressBuildError::MissingHandlerEntry`]), when a protected
    /// instruction, a funclet entry or a handler does not lead its block
    /// ([`AddressBuildError::RouteAddressNotBlockStart`]), when a path
    /// has a funclet step and ends with [`UnwindEnd::Resume`]
    /// ([`AddressBuildError::ResumeAfterFunclet`]), when a path starts with an
    /// opaque call and ends with [`UnwindEnd::Jump`]
    /// ([`AddressBuildError::CallBeforeJump`]), when a way of an
    /// instruction in a funclet runs that funclet again
    /// ([`AddressBuildError::FuncletInsideItself`]), and when the block of a
    /// way that ends with a jump has no jump edge to the target
    /// ([`AddressBuildError::MissingJumpEdge`]). The graph is not changed
    /// when the call fails.
    pub fn add_unwind_routes(
        &mut self,
        routes: &[UnwindRoute<I::Address>],
        edge_payload: impl FnMut(AddressEdgeInfo<'_, I::Address, I::CaseKey>) -> E,
    ) -> Result<Vec<UnwindHop>, AddressBuildError<I::Address>> {
        let code_end = self.code_end();
        let protected = self.protected_blocks(routes, code_end)?;
        let tries = Tries::build(routes);
        let entries = self.entry_blocks(&tries)?;
        let mut sources = Sources::default();
        for (route, blocks) in protected.iter().enumerate() {
            for &block in blocks {
                sources.ways.entry(block).or_default().push(route);
            }
        }
        for &(route, target, first) in &tries.jumps {
            let positions = self.positions(&routes[route], code_end)?;
            for &site in &self.instruction_blocks.addresses()[positions] {
                let (block, edge) = self.jump_edge(site, target)?;
                sources.jumps.insert(edge, first);
                sources.sites.push((block, edge));
            }
        }
        let code = Code::of(&self.cfg, &tries, &entries, &sources)?;

        let mut emitter = Emitter {
            edges: self.cfg.edge_bound(),
            cfg: &mut self.cfg,
            edge_payload,
            tries: &tries,
            first_routes: tries.first_routes(),
            entries: &entries,
            sources: &sources,
            code: &code,
            owned: code.function.clone(),
            activations: Vec::new(),
            index: BTreeMap::new(),
            pending: VecDeque::new(),
            redirected: BTreeMap::new(),
            added: BTreeSet::new(),
            hops: BTreeMap::new(),
        };
        for (route, blocks) in protected.iter().enumerate() {
            for &source in blocks.iter().filter(|&&block| code.in_function(block)) {
                emitter.ways(source, None, tries.roots[route], route);
            }
        }
        for &(_, edge) in sites_of_function(&sources, &code) {
            let entry = emitter.enter(None, sources.jumps[&edge]);
            emitter.redirect(edge, entry);
        }
        while let Some(activation) = emitter.pending.pop_front() {
            emitter.activation(activation);
        }
        Ok(emitter.hops())
    }

    /// The block of each protected instruction that keeps an exception edge,
    /// by route.
    fn protected_blocks(
        &self,
        routes: &[UnwindRoute<I::Address>],
        code_end: Option<I::Address>,
    ) -> Result<Vec<Vec<BlockId>>, AddressBuildError<I::Address>> {
        let addresses = self.instruction_blocks.addresses();
        let mut protected = Vec::with_capacity(routes.len());
        for (index, route) in routes.iter().enumerate() {
            let positions = self.positions(route, code_end)?;
            check_paths(index, route)?;
            let mut blocks = Vec::new();
            for &address in &addresses[positions] {
                let block = self.leading_block(address)?;
                let retains = self
                    .cfg
                    .block(block)
                    .instructions()
                    .first()
                    .is_some_and(AddressInstruction::retains_exception_edge);
                if retains {
                    blocks.push(block);
                }
            }
            protected.push(blocks);
        }
        Ok(protected)
    }

    /// The block of each funclet and of each handler that `tries` names.
    fn entry_blocks(
        &self,
        tries: &Tries<I::Address>,
    ) -> Result<BTreeMap<I::Address, BlockId>, AddressBuildError<I::Address>> {
        let mut entries = BTreeMap::new();
        for node in &tries.nodes {
            let handlers = node.ends.iter().filter_map(|(_, end)| end.block());
            for address in node.funclet.into_iter().chain(handlers) {
                if let Entry::Vacant(entry) = entries.entry(address) {
                    entry.insert(self.leading_block(address)?);
                }
            }
        }
        Ok(entries)
    }

    /// The greatest exclusive end address of the instructions.
    ///
    /// The scan reads every instruction, so a caller computes the end one time
    /// for all its routes: a large function can have thousands of them.
    fn code_end(&self) -> Option<I::Address> {
        self.cfg
            .blocks()
            .flat_map(BasicBlock::instructions)
            .filter_map(I::end_address)
            .max()
    }

    /// The positions of the protected instructions of `route` in the code
    /// that ends at `code_end`.
    fn positions(
        &self,
        route: &UnwindRoute<I::Address>,
        code_end: Option<I::Address>,
    ) -> Result<Range<usize>, AddressBuildError<I::Address>> {
        range_positions(
            &route.protected,
            code_end,
            self.instruction_blocks.addresses(),
        )
    }

    /// The block of the jump at `site` and its edge to the block at `target`.
    fn jump_edge(
        &self,
        site: I::Address,
        target: I::Address,
    ) -> Result<(BlockId, EdgeId), AddressBuildError<I::Address>> {
        let missing = AddressBuildError::MissingJumpEdge { site, target };
        let target = self.leading_block(target)?;
        let block = self.leading_block(site)?;
        let edge = self
            .cfg
            .outgoing(block)
            .find(|&edge| {
                let edge = self.cfg.edge(edge);
                edge.target() == target && edge.data().kind() == EdgeKind::Jump
            })
            .ok_or(missing)?;
        Ok((block, edge))
    }

    /// The block that starts at `address`.
    fn leading_block(&self, address: I::Address) -> Result<BlockId, AddressBuildError<I::Address>> {
        let block = self
            .instruction_blocks
            .get(address)
            .ok_or(AddressBuildError::MissingHandlerEntry { address })?;
        let leads = self
            .cfg
            .block(block)
            .instructions()
            .first()
            .is_some_and(|instruction| instruction.address() == address);
        if leads {
            Ok(block)
        } else {
            Err(AddressBuildError::RouteAddressNotBlockStart { address })
        }
    }
}

/// Tests whether an edge of `kind` keeps control in the code of its frame.
const fn stays(kind: EdgeKind) -> bool {
    !kind.is_exceptional() && !matches!(kind, EdgeKind::Call | EdgeKind::IndirectCall)
}

/// Tests whether the last instruction of `block` hands control to the caller
/// of its frame: a tail call, or a return or a jump that no edge follows but
/// exception and call edges. That jump leaves the function, so it is a tail
/// call. A return with an edge continues in the function, as the return of a
/// catch body does.
fn returns<I: AddressInstruction, E>(cfg: &Cfg<I, E>, block: BlockId) -> bool {
    cfg.block(block)
        .instructions()
        .last()
        .is_some_and(|instruction| match instruction.flow() {
            Flow::TailCall { .. } => true,
            Flow::Return | Flow::Jump { .. } | Flow::Indirect => cfg
                .outgoing(block)
                .all(|edge| !stays(cfg.edge(edge).data().kind())),
            _ => false,
        })
}

/// What leaves the blocks of the graph through the runtime.
#[derive(Default)]
struct Sources {
    /// The routes that protect each block, ascending.
    ways: BTreeMap<BlockId, Vec<usize>>,
    /// The node of the first funclet of each jump, by its edge.
    jumps: BTreeMap<EdgeId, NodeId>,
    /// The block and the edge of each jump that runs a funclet.
    sites: Vec<(BlockId, EdgeId)>,
}

/// The blocks that run in each frame.
struct Code<A> {
    /// The blocks that run in the frame of the function.
    function: BTreeSet<BlockId>,
    /// The blocks that only funclets run.
    inner: BTreeSet<BlockId>,
    /// The blocks that run in the frame of each funclet, by its entry.
    funclets: BTreeMap<A, BTreeSet<BlockId>>,
    /// The handlers that the runtime enters after each funclet returned, by
    /// the entry of the funclet: they are outside of it.
    after: BTreeMap<A, BTreeSet<A>>,
}

impl<A: AddressSpace> Code<A> {
    fn of<I: AddressInstruction<Address = A>, E>(
        cfg: &Cfg<I, E>,
        tries: &Tries<A>,
        entries: &BTreeMap<A, BlockId>,
        sources: &Sources,
    ) -> Result<Self, AddressBuildError<A>> {
        let mut code = Self {
            function: BTreeSet::new(),
            inner: BTreeSet::new(),
            funclets: BTreeMap::new(),
            after: BTreeMap::new(),
        };
        for (id, node) in tries.nodes.iter().enumerate() {
            let Some(funclet) = node.funclet else {
                continue;
            };
            let after = code.after.entry(funclet).or_default();
            after.extend(tries.reached(id).flat_map(|node| tries.handlers(node)));
        }
        if code.after.is_empty() {
            return Ok(code);
        }
        // The funclets that the instructions of each funclet run.
        let mut runs: BTreeMap<A, BTreeSet<A>> = BTreeMap::new();
        for (&funclet, after) in &code.after {
            let blocks = frame(cfg, tries, entries, sources, after, [entries[&funclet]]);
            let nested = blocks
                .iter()
                .filter_map(|block| sources.ways.get(block))
                .flatten()
                .flat_map(|&route| tries.reached(tries.roots[route]))
                .filter_map(|node| tries.nodes[node].funclet)
                .collect();
            runs.insert(funclet, nested);
            code.funclets.insert(funclet, blocks);
        }
        if let Some(address) = cyclic(&runs) {
            return Err(AddressBuildError::FuncletInsideItself { address });
        }
        let outer =
            tries
                .nodes
                .iter()
                .flat_map(|node| &node.ends)
                .filter_map(|(_, end)| match end {
                    UnwindEnd::Outer(address) => Some(entries[address]),
                    _ => None,
                });
        code.function = frame(
            cfg,
            tries,
            entries,
            sources,
            &BTreeSet::new(),
            core::iter::once(cfg.entry()).chain(outer),
        );
        code.inner = code
            .funclets
            .values()
            .flatten()
            .copied()
            .filter(|block| !code.function.contains(block))
            .collect();
        Ok(code)
    }

    /// Whether the function itself runs `block`. A block that nothing
    /// reaches counts as one.
    fn in_function(&self, block: BlockId) -> bool {
        !self.inner.contains(&block)
    }
}

/// The jumps that the function itself runs.
fn sites_of_function<'s, A: AddressSpace>(
    sources: &'s Sources,
    code: &'s Code<A>,
) -> impl Iterator<Item = &'s (BlockId, EdgeId)> {
    sources
        .sites
        .iter()
        .filter(|&&(block, _)| code.in_function(block))
}

/// The blocks that control reaches from `seeds` in one frame: along the edges
/// that stay in the frame, and to the handlers of the protected blocks that are
/// not `outside` of the frame.
fn frame<I: AddressInstruction, E>(
    cfg: &Cfg<I, E>,
    tries: &Tries<I::Address>,
    entries: &BTreeMap<I::Address, BlockId>,
    sources: &Sources,
    outside: &BTreeSet<I::Address>,
    seeds: impl IntoIterator<Item = BlockId>,
) -> BTreeSet<BlockId> {
    let mut pending: Vec<BlockId> = seeds.into_iter().collect();
    let mut seen: BTreeSet<BlockId> = pending.iter().copied().collect();
    while let Some(block) = pending.pop() {
        let normal = cfg
            .outgoing(block)
            .map(|edge| cfg.edge(edge))
            .filter(|edge| stays(edge.data().kind()))
            .map(|edge| edge.target());
        let handlers = sources
            .ways
            .get(&block)
            .into_iter()
            .flatten()
            .flat_map(|&route| tries.reached(tries.roots[route]))
            .flat_map(|node| tries.handlers(node))
            .filter(|address| !outside.contains(address))
            .map(|address| entries[&address]);
        for target in normal.chain(handlers) {
            if seen.insert(target) {
                pending.push(target);
            }
        }
    }
    seen
}

/// The first node that a cycle of `edges` holds, or `None` without a cycle.
fn cyclic<A: AddressSpace>(edges: &BTreeMap<A, BTreeSet<A>>) -> Option<A> {
    // A node without an edge to a node that is left is no part of a cycle.
    let mut left: BTreeSet<A> = edges.keys().copied().collect();
    loop {
        let before = left.len();
        let kept = left
            .iter()
            .copied()
            .filter(|node| !edges[node].is_disjoint(&left))
            .collect();
        left = kept;
        if left.len() == before {
            return left.first().copied();
        }
    }
}

/// One activation of a funclet: the blocks that run in its frame.
struct Activation {
    /// The activation that the runtime left to enter the funclet, or `None`
    /// for the function itself. The ways after the return go on there.
    outer: Option<usize>,
    /// The state of the runtime while the funclet runs.
    node: NodeId,
    /// The block of each original block of the code of the funclet.
    blocks: BTreeMap<BlockId, BlockId>,
}

/// Adds the instances, the route edges and the hops.
struct Emitter<'a, I: AddressInstruction, E, F> {
    cfg: &'a mut Cfg<I, E>,
    /// The bound of the edges that the graph held before.
    edges: usize,
    edge_payload: F,
    tries: &'a Tries<I::Address>,
    first_routes: Vec<u32>,
    entries: &'a BTreeMap<I::Address, BlockId>,
    sources: &'a Sources,
    code: &'a Code<I::Address>,
    /// The original blocks that a frame uses.
    owned: BTreeSet<BlockId>,
    activations: Vec<Activation>,
    /// The activation of each state of the runtime in each frame.
    index: BTreeMap<(Option<usize>, NodeId), usize>,
    /// The activations whose edges and ways are missing.
    pending: VecDeque<usize>,
    /// The target that an edge of the graph had before.
    redirected: BTreeMap<EdgeId, BlockId>,
    /// The edges added, by source, target, and whether the edge resumes.
    added: BTreeSet<(BlockId, BlockId, bool)>,
    hops: BTreeMap<(BlockId, HopEnd), BTreeSet<Vec<u32>>>,
}

impl<I, E, F> Emitter<'_, I, E, F>
where
    I: AddressInstruction + Clone,
    E: Clone,
    F: for<'k> FnMut(AddressEdgeInfo<'k, I::Address, I::CaseKey>) -> E,
{
    /// The entry of the activation that the runtime enters from the frame
    /// `outer` in the state `node`.
    fn enter(&mut self, outer: Option<usize>, node: NodeId) -> BlockId {
        let funclet = self.tries.nodes[node]
            .funclet
            .expect("the runtime enters the node of a funclet");
        let entry = self.entries[&funclet];
        if let Some(&known) = self.index.get(&(outer, node)) {
            return self.activations[known].blocks[&entry];
        }
        let code = self.code;
        let blocks: BTreeMap<BlockId, BlockId> = code.funclets[&funclet]
            .iter()
            .map(|&block| {
                let own = if self.owned.insert(block) {
                    block
                } else {
                    self.copy(block)
                };
                (block, own)
            })
            .collect();
        let entry = blocks[&entry];
        let activation = self.activations.len();
        self.activations.push(Activation {
            outer,
            node,
            blocks,
        });
        self.index.insert((outer, node), activation);
        self.pending.push_back(activation);
        entry
    }

    /// Adds a block with the instructions of `block`.
    fn copy(&mut self, block: BlockId) -> BlockId {
        let copy = self.cfg.new_block();
        let label = self.cfg.block(block).label().map(String::from);
        self.cfg.clone_instructions(block, copy);
        if let Some(label) = label {
            self.cfg.block_mut(copy).set_label(label);
        }
        copy
    }

    /// The block of the original `block` in the frame `activation`.
    fn block_in(&self, activation: Option<usize>, block: BlockId) -> BlockId {
        activation
            .and_then(|activation| self.activations[activation].blocks.get(&block))
            .copied()
            .unwrap_or(block)
    }

    /// The frame in which the handler at `address` runs when the runtime enters
    /// it from the frame `activation`: the first one outward that is not of a
    /// funclet that the runtime leaves for the handler.
    fn frame_of(&self, mut activation: Option<usize>, address: &I::Address) -> Option<usize> {
        while let Some(at) = activation {
            let Activation { outer, node, .. } = self.activations[at];
            let funclet = self.tries.nodes[node].funclet;
            if !funclet.is_some_and(|funclet| self.code.after[&funclet].contains(address)) {
                break;
            }
            activation = outer;
        }
        activation
    }

    /// Moves the edge `edge` of the graph to `target`.
    fn redirect(&mut self, edge: EdgeId, target: BlockId) {
        let before = self.cfg.redirect_edge_target(edge, target);
        self.redirected.entry(edge).or_insert(before);
    }

    /// Adds the edges and the ways of the blocks of `activation`.
    fn activation(&mut self, activation: usize) {
        let blocks: Vec<(BlockId, BlockId)> = self.activations[activation]
            .blocks
            .iter()
            .map(|(&original, &own)| (original, own))
            .collect();
        let Activation { outer, node, .. } = self.activations[activation];
        for (original, own) in blocks {
            let ends = returns(self.cfg, original);
            self.normal_edges(activation, original, own);
            let sources = self.sources;
            for &route in sources.ways.get(&original).into_iter().flatten() {
                self.ways(own, Some(activation), self.tries.roots[route], route);
            }
            if ends {
                self.ways(own, outer, node, slot(self.first_routes[node]));
            }
        }
    }

    /// Gives `own`, the block of `original` in `activation`, the edges that
    /// the graph held for `original`.
    fn normal_edges(&mut self, activation: usize, original: BlockId, own: BlockId) {
        let edges: Vec<EdgeId> = self
            .cfg
            .outgoing(original)
            .filter(|edge| edge.index() < self.edges)
            .collect();
        for id in edges {
            let edge = self.cfg.edge(id);
            let target = self.redirected.get(&id).copied().unwrap_or(edge.target());
            let target = if let Some(&first) = self.sources.jumps.get(&id) {
                self.enter(Some(activation), first)
            } else if stays(edge.data().kind()) {
                self.block_in(Some(activation), target)
            } else {
                target
            };
            if own != original {
                let data = self.cfg.edge(id).data().clone();
                self.cfg.add_edge(own, target, data);
            } else if self.cfg.edge(id).target() != target {
                self.redirect(id, target);
            }
        }
    }

    /// Adds the edges and the hops from `source` in the frame `activation`
    /// for the ways of `node`.
    fn ways(&mut self, source: BlockId, activation: Option<usize>, node: NodeId, route: usize) {
        let node = &self.tries.nodes[node];
        for (calls, child) in &node.edges {
            let entry = self.enter(activation, *child);
            let role = EdgeRole::Route { route };
            self.way(source, role, calls, HopEnd::Block(entry));
        }
        for (calls, end) in &node.ends {
            let (end, role) = match end {
                UnwindEnd::Handler(address) | UnwindEnd::Jump(address) => {
                    let frame = self.frame_of(activation, address);
                    (
                        HopEnd::Block(self.block_in(frame, self.entries[address])),
                        EdgeRole::Route { route },
                    )
                }
                UnwindEnd::Outer(address) => (
                    HopEnd::Block(self.entries[address]),
                    EdgeRole::Route { route },
                ),
                UnwindEnd::Abandon => {
                    let Some(Activation { outer, node, .. }) =
                        activation.map(|at| &self.activations[at])
                    else {
                        continue;
                    };
                    let outer = *outer;
                    if let Some(abandoned) = self.tries.nodes[*node].abandoned {
                        self.ways(source, outer, abandoned, route);
                    }
                    continue;
                }
                UnwindEnd::Propagate => (HopEnd::Leave, EdgeRole::Route { route }),
                UnwindEnd::Resume => (HopEnd::Block(source), EdgeRole::Continue { route }),
            };
            self.way(source, role, calls, end);
        }
    }

    fn way(
        &mut self,
        source: BlockId,
        role: EdgeRole<'_, I::Address, I::CaseKey>,
        calls: &[u32],
        end: HopEnd,
    ) {
        self.hops
            .entry((source, end))
            .or_default()
            .insert(calls.to_vec());
        let HopEnd::Block(target) = end else {
            return;
        };
        // A way back to the protected block itself is its own edge beside a
        // route to a handler that the block also leads.
        let resumes = matches!(role, EdgeRole::Continue { .. });
        if !self.added.insert((source, target, resumes)) {
            return;
        }
        let source_address = self
            .cfg
            .block(source)
            .instructions()
            .last()
            .expect("a block holds an instruction")
            .address();
        let target_address = self
            .cfg
            .block(target)
            .instructions()
            .first()
            .expect("a block holds an instruction")
            .address();
        let kind = role.kind();
        let payload = (self.edge_payload)(AddressEdgeInfo {
            source: source_address,
            target: target_address,
            role,
        });
        self.cfg
            .add_edge(source, target, Edge::new(kind).with_payload(payload));
    }

    fn hops(self) -> Vec<UnwindHop> {
        self.hops
            .into_iter()
            .map(|((source, end), calls)| UnwindHop {
                source,
                end,
                calls: calls.into_iter().collect(),
            })
            .collect()
    }
}
