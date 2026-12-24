//! Leader-based CFG construction from a flat, addressed instruction stream.
//!
//! [`CfgBuilder`](super::CfgBuilder) consumes structured flow markers;
//! machine code and bytecode instead arrive as sized instructions at
//! addresses, with branch targets and exception tables spelled in the same
//! address space. [`build_address_cfg`] owns the classic recovery: leaders
//! at the entry, at every direct target, after every terminator, at every
//! exceptional instruction, and at exception-range boundaries; blocks
//! populated between leaders; typed normal edges from each terminator's
//! [`Flow`]; `ExceptionUnwind` edges from protected instructions that
//! retain them; explicit unresolved transfers without discarding known
//! successors; call sites flattened or kept as edges by policy; and ordered
//! region metadata with explicitly unknown handler-body extents, enclosing
//! ranges registered before nested ones so innermost-region resolution
//! works.
//!
//! The instruction vocabulary stays consumer-owned through
//! [`AddressInstruction`]; edge payloads are consumer-built from an
//! [`AddressEdgeInfo`] description, so exact source coordinates, case keys,
//! and handler identities survive into the caller's own edge type.
//!
//! A runtime does not take every handler of the table when an instruction
//! throws. [`AddressCfgOptions::routes`] gives the exact ways instead, as
//! [`UnwindRoute`] values, and [`AddressGraph::add_unwind_routes`] adds them
//! as edges, with one instance of each funclet for each context that enters
//! it.
//!
//! A caller that already decided the control flow of the stream, such as a
//! recovery that knows which transfers it followed and why it followed no
//! other, gives the normal edges of the instructions that end its paths in
//! [`AddressCfgOptions::given_edges`]. The build then takes the normal edges
//! of those instructions from the given edges and not from their [`Flow`],
//! and every other instruction continues at its end address.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::fmt;
use core::ops::Range;

use crate::block::BlockId;
use crate::cfg::Cfg;
use crate::edge::EdgeKind;
use crate::flow::{CallSite, EdgeRole, Flow, UnresolvedTransfer};
use crate::region::{Handler, HandlerBody, HandlerKind, HandlerRef, Region, RegionId};

mod edges;
mod instruction_blocks;
mod leaders;
mod route;

use edges::{Normal, add_exception_edges, add_normal_edges, normal_edge_bound};
pub use instruction_blocks::{InstructionBlocks, InstructionBlocksIter};
use leaders::{collect_flow_leaders, collect_given_leaders};

pub use route::{HopEnd, UnwindEnd, UnwindHop, UnwindPath, UnwindRoute, UnwindStep};
use route::{range_positions, validate_routes};

/// A code address: totally ordered, with a numeric distance for range spans.
pub trait AddressSpace: Copy + Ord {
    /// The non-negative distance from `earlier` to `self`.
    ///
    /// Called only with `earlier <= self`; used to order exception ranges by
    /// span and to pick the innermost enclosing region.
    fn distance_from(self, earlier: Self) -> u64;
}

macro_rules! unsigned_address_space {
    ($($ty:ty),*) => {
        $(impl AddressSpace for $ty {
            fn distance_from(self, earlier: Self) -> u64 {
                u64::try_from(self).unwrap_or(u64::MAX)
                    - u64::try_from(earlier).unwrap_or(u64::MAX)
            }
        })*
    };
}
unsigned_address_space!(u8, u16, u32, u64, usize);

/// The instruction contract for leader-based construction.
pub trait AddressInstruction {
    /// The consumer's address vocabulary.
    type Address: AddressSpace;
    /// The consumer's switch case key.
    type CaseKey;

    /// The instruction's own address.
    fn address(&self) -> Self::Address;

    /// The exclusive end address, or `None` when it overflows the space.
    fn end_address(&self) -> Option<Self::Address>;

    /// The instruction's control transfer.
    fn flow(&self) -> Flow<Self::Address, Self::CaseKey>;

    /// Whether an exception edge from this protected instruction is kept.
    ///
    /// Return `false` for instructions whose native semantics provably
    /// cannot throw, pruning their unwind edges.
    fn retains_exception_edge(&self) -> bool {
        true
    }
}

/// A shared instruction reads as the instruction it holds, so a consumer can
/// hand out one decoded instruction to many readers without a copy.
impl<T: AddressInstruction + ?Sized> AddressInstruction for Arc<T> {
    type Address = T::Address;
    type CaseKey = T::CaseKey;

    fn address(&self) -> Self::Address {
        (**self).address()
    }

    fn end_address(&self) -> Option<Self::Address> {
        (**self).end_address()
    }

    fn flow(&self) -> Flow<Self::Address, Self::CaseKey> {
        (**self).flow()
    }

    fn retains_exception_edge(&self) -> bool {
        (**self).retains_exception_edge()
    }
}

/// One exception-table entry in the instruction address space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddressHandler<A> {
    /// Protected half-open address range.
    pub protected: Range<A>,
    /// Handler entry address.
    pub entry: A,
    /// Catch classification, resolved to the [`HandlerKind`] stored on the
    /// produced region handler.
    pub kind: AddressHandlerKind<A>,
}

/// How a handler of the table catches, with any block it names spelled as
/// an address.
///
/// The builder resolves it to a [`HandlerKind`] once the blocks exist: the
/// filter address becomes the block that starts there, as the handler entry
/// does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressHandlerKind<A> {
    /// [`HandlerKind::Catch`].
    Catch,
    /// [`HandlerKind::CatchAll`].
    CatchAll,
    /// [`HandlerKind::Finally`].
    Finally,
    /// [`HandlerKind::Fault`].
    Fault,
    /// [`HandlerKind::Filter`], whose predicate starts at `filter`.
    Filter {
        /// The address of the first instruction of the filter predicate.
        filter: A,
    },
}

/// One edge as described to the consumer's payload builder.
///
/// The graph registers the edge under [`role.kind()`](EdgeRole::kind).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddressEdgeInfo<'k, A, K> {
    /// Address of the transferring (or protected) instruction.
    pub source: A,
    /// Address of the first instruction of the target block.
    pub target: A,
    /// Why the edge exists.
    pub role: EdgeRole<'k, A, K>,
}

/// One normal edge that a caller gives for an instruction that ends a path
/// ([`AddressCfgOptions::given_edges`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GivenEdge<A, E> {
    /// The address of the instruction that the edge enters.
    pub target: A,
    /// The structural kind that the graph registers the edge under.
    ///
    /// The caller chooses the kind. The builder does not check it against
    /// the flow of the instruction.
    pub kind: EdgeKind,
    /// The consumer's payload of the edge.
    pub payload: E,
}

/// The normal edges that a caller gives in
/// [`AddressCfgOptions::given_edges`], by the address of the instruction
/// that they leave.
pub type GivenEdges<A, E> = BTreeMap<A, Vec<GivenEdge<A, E>>>;

/// How the built graph treats a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CallPolicy {
    /// A call is a transfer: the graph carries a `Call` edge to a recovered
    /// callee and a `CallReturn` edge to the continuation, and the call ends
    /// its block. A [tail call](Flow::TailCall) has no continuation.
    #[default]
    Edges,
    /// A call is an operation of the caller: the graph carries only the
    /// sequential continuation, the call does not end its block, and every
    /// call site is reported in [`AddressGraph::calls`]. A
    /// [tail call](Flow::TailCall) does not continue, so it ends its block,
    /// which no edge leaves.
    ///
    /// This is the intraprocedural view a function-local recovery wants: an
    /// edge into the callee would fuse two functions' graphs.
    ///
    /// With [`AddressCfgOptions::given_edges`], the policy applies only to a
    /// call without given edges. A call with given edges ends its block, and
    /// only its given edges leave it. [`AddressGraph::calls`] still reports
    /// it.
    Flatten,
}

/// What [`build_address_cfg`] is asked to do beyond the stream itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddressCfgOptions<'r, A, E> {
    /// The address the function is entered at.
    ///
    /// `None` enters at the first instruction in address order. An explicit
    /// entry separates function identity from storage order: instructions
    /// below it remain available for backward targets.
    pub entry: Option<A>,
    /// How calls appear in the graph.
    pub calls: CallPolicy,
    /// The exact ways the runtime takes when an instruction throws.
    ///
    /// `None` takes the unwind edges from the handler table: an edge from
    /// each protected instruction that retains it to each of its handlers.
    /// `Some` takes no edge from the table and none from a route either: the
    /// table only gives the validation, the leaders and the regions. Call
    /// [`AddressGraph::add_unwind_routes`] with the same routes after the last
    /// edit of the graph to add their edges; `Some(&[])` therefore builds a
    /// graph without unwind edges.
    ///
    /// Each instruction of a protected range of a route leads a block of its
    /// own, and so does each funclet entry and each handler that a route
    /// names. When any route exists, each instruction that can end a funclet
    /// leads a block of its own: a return, and a jump to code that the stream
    /// lacks (a tail jump). An unwind edge then leaves a block that holds only
    /// that instruction.
    pub routes: Option<&'r [UnwindRoute<A>]>,
    /// The normal edges of the instructions that end the caller's paths.
    ///
    /// `None` takes the normal edges of every instruction from its [`Flow`].
    /// `Some(edges)` holds, by the address of each instruction that ends a
    /// path, the normal edges that leave that instruction. The graph takes
    /// the normal edges of such an instruction from `edges` only, not from
    /// its flow: a caller can give a continuation that the flow does not
    /// have, such as the return of a trap, and can leave out a transfer of
    /// the flow, such as the continuation of a call that never returns. With
    /// an empty list, no normal edge leaves the instruction. The caller
    /// builds the payload of each given edge, and the payload builder of
    /// [`build_address_cfg`] builds the payload of each other edge.
    ///
    /// Each other instruction continues at its end address. Its flow can
    /// only continue (`Next`) or call: a call keeps the edges and the leaders
    /// that [`calls`](Self::calls) gives it. A call without given edges thus
    /// takes the edges of its flow: the call edge and the continuation edge
    /// under [`CallPolicy::Edges`], and the sequential continuation under
    /// [`CallPolicy::Flatten`]. The builder cannot detect a caller that did
    /// not give the edges of a call that never returns: the graph then holds
    /// the continuation of that call.
    ///
    /// The flow of each instruction still decides what the build reads of
    /// its kind: an exceptional instruction leads its own block, and a return
    /// or a tail jump can end a funclet of a route.
    pub given_edges: Option<GivenEdges<A, E>>,
}

/// Enter at the first instruction, keep calls as edges, take the unwind
/// edges from the handler table and every normal edge from its flow. This
/// needs no `Default` address or payload type, which a derive would require.
impl<A, E> Default for AddressCfgOptions<'_, A, E> {
    fn default() -> Self {
        Self {
            entry: None,
            calls: CallPolicy::default(),
            routes: None,
            given_edges: None,
        }
    }
}

/// Why leader-based construction rejected the input stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddressBuildError<A> {
    /// An instruction occupies no addresses.
    ZeroSizeInstruction {
        /// The empty instruction's address.
        address: A,
    },
    /// Instruction start addresses are not in strictly increasing order.
    UnorderedInstruction {
        /// The preceding instruction's address.
        previous: A,
        /// The next instruction's address.
        address: A,
    },
    /// An instruction's end does not fit the address space.
    AddressOverflow {
        /// The overflowing instruction's address.
        address: A,
    },
    /// The requested function entry is not an instruction start.
    MissingEntry {
        /// The unavailable entry address.
        address: A,
    },
    /// A protected range contains no addresses.
    EmptyProtectedRange {
        /// Range start.
        start: A,
        /// Range end.
        end: A,
    },
    /// A protected range starts off an instruction boundary.
    MissingRangeStart {
        /// The invalid start address.
        address: A,
    },
    /// A protected range ends off an instruction boundary before code end.
    MissingRangeEnd {
        /// The invalid end address.
        address: A,
    },
    /// An address that a handler or a route names as an entry is not an
    /// instruction start: a handler entry, a filter of the handler table, or
    /// a funclet entry or a handler of a route.
    MissingHandlerEntry {
        /// The invalid entry address.
        address: A,
    },
    /// An address that a route names does not start its block: a protected
    /// instruction, a funclet entry or a handler. Only a graph built with
    /// these [`AddressCfgOptions::routes`] has a leader at each of them.
    RouteAddressNotBlockStart {
        /// The address that is inside a block.
        address: A,
    },
    /// A path of a route has a funclet step and ends with
    /// [`UnwindEnd::Resume`].
    ResumeAfterFunclet {
        /// The position of the route.
        route: usize,
    },
    /// A path of a route starts with an opaque call and ends with
    /// [`UnwindEnd::Jump`].
    CallBeforeJump {
        /// The position of the route.
        route: usize,
    },
    /// A way of an instruction in the funclet at `address`, or in a funclet
    /// that runs inside it, runs that funclet again.
    FuncletInsideItself {
        /// The entry of the funclet.
        address: A,
    },
    /// An instruction with a way that ends with [`UnwindEnd::Jump`] has no
    /// jump edge to the target.
    MissingJumpEdge {
        /// The address of the jump.
        site: A,
        /// The address at which control arrives.
        target: A,
    },
    /// A source of given edges is not an instruction start.
    MissingGivenSource {
        /// The address that starts no instruction.
        address: A,
    },
    /// A given edge enters an address that is not an instruction start.
    MissingGivenTarget {
        /// The address of the instruction that the edge leaves.
        source: A,
        /// The target that starts no instruction.
        target: A,
    },
    /// An instruction has no given edges, but its flow transfers other than
    /// by its continuation and its call.
    TransferWithoutGivenEdges {
        /// The address of the instruction.
        address: A,
    },
    /// An instruction without given edges continues at an address that is
    /// not an instruction start.
    MissingContinuation {
        /// The address of the instruction.
        source: A,
        /// The continuation that starts no instruction.
        target: A,
    },
}

impl<A: fmt::Display> fmt::Display for AddressBuildError<A> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroSizeInstruction { address } => {
                write!(formatter, "instruction at {address} occupies no addresses")
            }
            Self::UnorderedInstruction { previous, address } => write!(
                formatter,
                "instruction addresses are not increasing: {previous} then {address}"
            ),
            Self::AddressOverflow { address } => write!(
                formatter,
                "instruction at {address} ends outside the address space"
            ),
            Self::MissingEntry { address } => write!(
                formatter,
                "function entry {address} is not an instruction start"
            ),
            Self::EmptyProtectedRange { start, end } => {
                write!(formatter, "protected range {start}..{end} is empty")
            }
            Self::MissingRangeStart { address } => write!(
                formatter,
                "protected range starts at {address}, which is not an instruction start"
            ),
            Self::MissingRangeEnd { address } => write!(
                formatter,
                "protected range ends at {address}, which is not an instruction start"
            ),
            Self::MissingHandlerEntry { address } => write!(
                formatter,
                "handler entry {address} is not an instruction start"
            ),
            Self::RouteAddressNotBlockStart { address } => write!(
                formatter,
                "address {address} that a route names does not start its block"
            ),
            Self::ResumeAfterFunclet { route } => write!(
                formatter,
                "route {route} has a path with a funclet step and a resume end"
            ),
            Self::CallBeforeJump { route } => write!(
                formatter,
                "route {route} has a path with a call before a jump"
            ),
            Self::FuncletInsideItself { address } => write!(
                formatter,
                "a way of an instruction in the funclet at {address} runs that funclet again"
            ),
            Self::MissingJumpEdge { site, target } => write!(
                formatter,
                "the jump at {site} runs funclets, but it has no jump edge to {target}"
            ),
            Self::MissingGivenSource { address } => write!(
                formatter,
                "given edges leave {address}, which is not an instruction start"
            ),
            Self::MissingGivenTarget { source, target } => write!(
                formatter,
                "a given edge of {source} enters {target}, which is not an instruction start"
            ),
            Self::TransferWithoutGivenEdges { address } => write!(
                formatter,
                "the instruction at {address} transfers control, but no edge is given for it"
            ),
            Self::MissingContinuation { source, target } => write!(
                formatter,
                "the instruction at {source} continues at {target}, which is not an instruction start"
            ),
        }
    }
}

impl<A: fmt::Debug + fmt::Display> core::error::Error for AddressBuildError<A> {}

/// A leader-based construction result.
#[derive(Debug)]
pub struct AddressGraph<I: AddressInstruction, E> {
    /// The constructed graph, instructions distributed into blocks.
    pub cfg: Cfg<I, E>,
    /// The block containing each instruction address.
    pub instruction_blocks: InstructionBlocks<I::Address>,
    /// One region handler per input handler-table entry, in table order.
    pub handler_refs: Vec<HandlerRef>,
    /// Transfers whose destination is outside the recovered instruction set.
    ///
    /// These are explicit precision results, not build failures. A conditional
    /// or call with an unresolved direct target still keeps its local
    /// continuation, and a switch keeps every destination that did resolve.
    ///
    /// Only the edges that the build takes from a [`Flow`] report here. With
    /// [`AddressCfgOptions::given_edges`], a given edge always enters an
    /// instruction, so an instruction with given edges reports nothing, and
    /// only a call without given edges can report its callee.
    pub unresolved_transfers: Vec<UnresolvedTransfer<I::Address>>,
    /// Every call site, in address order, when calls are flattened.
    ///
    /// Empty under [`CallPolicy::Edges`], where calls are edges instead.
    pub calls: Vec<CallSite<I::Address>>,
}

/// Builds a CFG from a sorted, sized, addressed instruction stream.
///
/// Leaders are introduced at the entry, at every direct branch target,
/// after every block-ending instruction, at each overlapping path boundary,
/// at every instruction with an exceptional transfer, and at exception
/// boundaries — every instruction inside a protected range leads its own
/// block, so unwind edges stay instruction-exact, and an exceptional
/// instruction leads its own block, so its alternate-path edge does too.
/// Handlers sharing one protected range share one region; enclosing regions
/// are registered before nested ones (spans descending, table order
/// preserved between equal spans) and each nested region names its
/// innermost enclosing parent. All handler bodies start
/// [`HandlerBody::Unknown`]; pair with
/// [`promote_handler_extents`](crate::promote_handler_extents) or
/// [`recover_exclusive_extents`](crate::recover_exclusive_extents) to
/// recover extents, and run [`verify`](crate::verify) (or
/// [`verify_semantics`](crate::verify_semantics)) afterwards — construction
/// validates the stream, not the finished graph.
///
/// `options` selects the function entry, the call policy, where the unwind
/// edges come from ([`AddressCfgOptions::routes`]) and where the normal edges
/// come from ([`AddressCfgOptions::given_edges`]). `edge_payload` builds the
/// consumer edge type from each [`AddressEdgeInfo`]; the structural
/// [`EdgeKind`] is chosen here, by [`EdgeRole::kind`]. A given edge carries
/// its own payload and its own [`GivenEdge::kind`], which the builder does
/// not check against the flow of the instruction.
///
/// # Errors
///
/// Instructions can overlap when they have different start addresses. The
/// builder uses each instruction's exclusive end address for fall-through
/// edges, so one byte range can belong to more than one control-flow path.
///
/// Returns an [`AddressBuildError`] when instruction starts are not strictly
/// increasing, an instruction has zero size, the requested entry is not an
/// instruction start, or exception metadata names invalid addresses. Direct
/// instruction targets outside the recovered stream are returned as
/// [`AddressGraph::unresolved_transfers`] while every known successor is
/// retained.
///
/// With routes, it also returns the range errors
/// [`AddressBuildError::EmptyProtectedRange`],
/// [`AddressBuildError::MissingRangeStart`] and
/// [`AddressBuildError::MissingRangeEnd`] for a protected range of a route,
/// an [`AddressBuildError::MissingHandlerEntry`] when a funclet entry or a
/// handler of a path is not an instruction start, and an
/// [`AddressBuildError::ResumeAfterFunclet`] when a path has a funclet step
/// and ends with [`UnwindEnd::Resume`].
///
/// With given edges, it also returns
/// [`AddressBuildError::MissingGivenSource`] when a key of the given edges is
/// not an instruction start, [`AddressBuildError::MissingGivenTarget`] when a
/// given target is not an instruction start,
/// [`AddressBuildError::TransferWithoutGivenEdges`] when an instruction
/// without given edges transfers other than by its continuation and its
/// call, and [`AddressBuildError::MissingContinuation`] when such an
/// instruction continues at an address that is not an instruction start.
pub fn build_address_cfg<I: AddressInstruction, E>(
    instructions: Vec<I>,
    handlers: &[AddressHandler<I::Address>],
    options: AddressCfgOptions<'_, I::Address, E>,
    mut edge_payload: impl FnMut(AddressEdgeInfo<'_, I::Address, I::CaseKey>) -> E,
) -> Result<AddressGraph<I, E>, AddressBuildError<I::Address>> {
    let routes = options.routes;
    let normal = options.given_edges.map_or(Normal::Flow, Normal::Given);
    let (addresses, transfers, code_end) = inspect_instructions(&instructions)?;
    let entry_position = options
        .entry
        .map(|address| {
            addresses
                .binary_search(&address)
                .map_err(|_| AddressBuildError::MissingEntry { address })
        })
        .transpose()?;
    let mut leaders = vec![false; instructions.len()];
    if !leaders.is_empty() {
        leaders[0] = true;
    }
    if let Some(position) = entry_position {
        leaders[position] = true;
    }
    match &normal {
        Normal::Flow => collect_flow_leaders(
            &instructions,
            &addresses,
            &transfers,
            options.calls,
            &mut leaders,
        ),
        Normal::Given(given) => collect_given_leaders(
            &instructions,
            &addresses,
            &transfers,
            given,
            options.calls,
            &mut leaders,
        )?,
    }
    let handler_index = validate_handlers(handlers, code_end, &addresses, &mut leaders)?;
    if let Some(routes) = routes {
        validate_routes::<I>(routes, code_end, &addresses, &transfers, &mut leaders)?;
    }
    let calls = match options.calls {
        CallPolicy::Edges => Vec::new(),
        CallPolicy::Flatten => collect_call_sites::<I>(&addresses, &transfers),
    };

    let edge_bound = normal_edge_bound(
        &instructions,
        &addresses,
        &transfers,
        &leaders,
        options.calls,
        &normal,
    );
    let Populated {
        mut cfg,
        blocks_by_instruction,
        terminators,
    } = populate_blocks(instructions, &leaders, edge_bound);
    if let Some(position) = entry_position {
        cfg.set_entry(blocks_by_instruction[position]);
    }
    let unresolved_transfers = add_normal_edges(
        &mut cfg,
        &addresses,
        &transfers,
        &blocks_by_instruction,
        &terminators,
        options.calls,
        normal,
        &mut edge_payload,
    )?;
    if routes.is_none() {
        add_exception_edges(
            &mut cfg,
            handlers,
            &handler_index,
            &addresses,
            &blocks_by_instruction,
            &mut edge_payload,
        );
    }
    let handler_refs = add_regions(&mut cfg, handlers, &handler_index, &blocks_by_instruction);

    Ok(AddressGraph {
        cfg,
        instruction_blocks: InstructionBlocks::new(addresses, blocks_by_instruction),
        handler_refs,
        unresolved_transfers,
        calls,
    })
}

type AddressTransfers<I> = Vec<(
    usize,
    Flow<<I as AddressInstruction>::Address, <I as AddressInstruction>::CaseKey>,
)>;

type Inspected<I> = (
    Vec<<I as AddressInstruction>::Address>,
    AddressTransfers<I>,
    Option<<I as AddressInstruction>::Address>,
);

fn inspect_instructions<I: AddressInstruction>(
    instructions: &[I],
) -> Result<Inspected<I>, AddressBuildError<I::Address>> {
    let mut previous_address = None;
    let mut code_end = None;
    let mut addresses = Vec::with_capacity(instructions.len());
    // At most every instruction ends its block. The list lives only for the
    // build, so one allocation of the bound is cheaper than its growth.
    let mut transfers = Vec::with_capacity(instructions.len());
    for instruction in instructions {
        let address = instruction.address();
        let end = instruction
            .end_address()
            .ok_or(AddressBuildError::AddressOverflow { address })?;
        if end <= address {
            return Err(AddressBuildError::ZeroSizeInstruction { address });
        }
        if let Some(previous) = previous_address
            && address <= previous
        {
            return Err(AddressBuildError::UnorderedInstruction { previous, address });
        }
        previous_address = Some(address);
        if code_end.is_none_or(|current| end > current) {
            code_end = Some(end);
        }
        let position = addresses.len();
        let flow = instruction.flow();
        if flow.ends_block() {
            transfers.push((position, flow));
        }
        addresses.push(address);
    }
    Ok((addresses, transfers, code_end))
}

/// Whether `flow` ends its block under `policy`.
///
/// A flattened call that continues is an operation of its block, so only
/// its continuation leaves it and it ends nothing. A flattened tail call
/// ends its block, which [`is_flattened`] leaves without an edge.
fn ends_block<A, K>(flow: &Flow<A, K>, policy: CallPolicy) -> bool {
    flow.ends_block() && !(policy == CallPolicy::Flatten && flow.is_call() && flow.continues())
}

/// Whether `policy` flattens a transfer of `role`: the call transfer into a
/// callee, which a flattened graph reports as a call site and not as an
/// edge or a leader.
fn is_flattened<A, K>(role: &EdgeRole<'_, A, K>, policy: CallPolicy) -> bool {
    policy == CallPolicy::Flatten && role.is_call()
}

/// Every call site in address order, for a graph that flattens calls.
fn collect_call_sites<I: AddressInstruction>(
    addresses: &[I::Address],
    transfers: &AddressTransfers<I>,
) -> Vec<CallSite<I::Address>> {
    let calls = transfers.iter().filter(|(_, flow)| flow.is_call());
    let mut sites = Vec::with_capacity(calls.clone().count());
    sites.extend(calls.map(|&(position, ref flow)| CallSite {
        source: addresses[position],
        target: flow.direct_target(),
    }));
    sites
}

struct HandlerIndex {
    ranges: Vec<Range<usize>>,
    entries: Vec<usize>,
    /// Each handler's kind, its filter spelled as an instruction position.
    kinds: Vec<AddressHandlerKind<usize>>,
}

fn validate_handlers<A: AddressSpace>(
    handlers: &[AddressHandler<A>],
    code_end: Option<A>,
    addresses: &[A],
    leaders: &mut [bool],
) -> Result<HandlerIndex, AddressBuildError<A>> {
    let mut ranges = Vec::with_capacity(handlers.len());
    let mut entries = Vec::with_capacity(handlers.len());
    let mut kinds = Vec::with_capacity(handlers.len());
    if handlers.is_empty() {
        return Ok(HandlerIndex {
            ranges,
            entries,
            kinds,
        });
    }
    let mut range_starts = vec![0usize; addresses.len() + 1];
    let mut range_ends = vec![0usize; addresses.len() + 1];
    for handler in handlers {
        let positions = range_positions(&handler.protected, code_end, addresses)?;
        let (start_position, end_position) = (positions.start, positions.end);
        let entry_position = addresses.binary_search(&handler.entry).map_err(|_| {
            AddressBuildError::MissingHandlerEntry {
                address: handler.entry,
            }
        })?;
        let kind = match handler.kind {
            AddressHandlerKind::Catch => AddressHandlerKind::Catch,
            AddressHandlerKind::CatchAll => AddressHandlerKind::CatchAll,
            AddressHandlerKind::Finally => AddressHandlerKind::Finally,
            AddressHandlerKind::Fault => AddressHandlerKind::Fault,
            AddressHandlerKind::Filter { filter } => {
                let position = addresses
                    .binary_search(&filter)
                    .map_err(|_| AddressBuildError::MissingHandlerEntry { address: filter })?;
                leaders[position] = true;
                AddressHandlerKind::Filter { filter: position }
            }
        };
        leaders[start_position] = true;
        if end_position < leaders.len() {
            leaders[end_position] = true;
        }
        leaders[entry_position] = true;
        range_starts[start_position] += 1;
        range_ends[end_position] += 1;
        ranges.push(start_position..end_position);
        entries.push(entry_position);
        kinds.push(kind);
    }

    let mut active = 0usize;
    for position in 0..addresses.len() {
        active -= range_ends[position];
        active += range_starts[position];
        if active != 0 {
            leaders[position] = true;
        }
    }
    Ok(HandlerIndex {
        ranges,
        entries,
        kinds,
    })
}

struct Populated<I: AddressInstruction, E> {
    cfg: Cfg<I, E>,
    blocks_by_instruction: Vec<BlockId>,
    terminators: Vec<(BlockId, usize)>,
}

/// Moves the instructions into the blocks that `leaders` starts, in a graph
/// with room for `edge_bound` edges.
///
/// The instructions become the graph's instruction list as they are, each
/// block the run of them from its leader, so nothing moves or allocates per
/// block, and the graph allocates one time at its exact size.
fn populate_blocks<I: AddressInstruction, E>(
    instructions: Vec<I>,
    leaders: &[bool],
    edge_bound: usize,
) -> Populated<I, E> {
    let count = instructions.len();
    let block_count = 1 + leaders.iter().skip(1).filter(|&&leads| leads).count();
    let mut cfg = Cfg::with_capacity(block_count, edge_bound, instructions);
    let mut blocks_by_instruction = Vec::with_capacity(count);
    let mut terminators = Vec::with_capacity(block_count);
    let mut start = 0;
    while start < count {
        let end = leaders[start + 1..]
            .iter()
            .position(|&leads| leads)
            .map_or(count, |offset| start + 1 + offset);
        let block = if start == 0 {
            cfg.entry()
        } else {
            cfg.new_block()
        };
        cfg.assign_instructions(block, start..end);
        blocks_by_instruction.resize(end, block);
        terminators.push((block, end - 1));
        start = end;
    }
    Populated {
        cfg,
        blocks_by_instruction,
        terminators,
    }
}

fn add_regions<I: AddressInstruction, E>(
    cfg: &mut Cfg<I, E>,
    handlers: &[AddressHandler<I::Address>],
    handler_index: &HandlerIndex,
    blocks_by_instruction: &[BlockId],
) -> Vec<HandlerRef> {
    struct Draft<A> {
        protected: Range<A>,
        positions: Range<usize>,
        handler_indices: Vec<usize>,
    }

    let mut drafts: Vec<Draft<I::Address>> = Vec::new();
    let mut draft_index: BTreeMap<(I::Address, I::Address), usize> = BTreeMap::new();
    for (index, handler) in handlers.iter().enumerate() {
        let key = (handler.protected.start, handler.protected.end);
        if let Some(&position) = draft_index.get(&key) {
            drafts[position].handler_indices.push(index);
        } else {
            draft_index.insert(key, drafts.len());
            drafts.push(Draft {
                protected: handler.protected.clone(),
                positions: handler_index.ranges[index].clone(),
                handler_indices: vec![index],
            });
        }
    }
    drop(draft_index);

    // Innermost-region resolution walks reverse insertion order, so
    // enclosing ranges must be registered before nested ranges. Stable
    // sorting preserves table order for peers of equal span.
    let span = |range: &Range<I::Address>| -> u64 { range.end.distance_from(range.start) };
    drafts.sort_by_key(|draft| Reverse(span(&draft.protected)));

    let mut handler_refs = vec![None; handlers.len()];
    let mut region_ids: Vec<RegionId> = Vec::with_capacity(drafts.len());
    for (index, draft) in drafts.iter().enumerate() {
        let protected_blocks = draft
            .positions
            .clone()
            .map(|position| blocks_by_instruction[position])
            .collect();
        let region_handlers = draft
            .handler_indices
            .iter()
            .map(|&handler_position| Handler {
                entry: blocks_by_instruction[handler_index.entries[handler_position]],
                body: HandlerBody::unknown(),
                kind: match handler_index.kinds[handler_position] {
                    AddressHandlerKind::Catch => HandlerKind::Catch,
                    AddressHandlerKind::CatchAll => HandlerKind::CatchAll,
                    AddressHandlerKind::Finally => HandlerKind::Finally,
                    AddressHandlerKind::Fault => HandlerKind::Fault,
                    AddressHandlerKind::Filter { filter } => HandlerKind::Filter {
                        filter_block: blocks_by_instruction[filter],
                    },
                },
            })
            .collect();
        let parent = drafts[..index]
            .iter()
            .enumerate()
            .filter(|(_, candidate)| strictly_contains(&candidate.protected, &draft.protected))
            .min_by_key(|(_, candidate)| span(&candidate.protected))
            .and_then(|(parent_index, _)| region_ids.get(parent_index).copied());

        let region = cfg
            .add_region(Region {
                protected_blocks,
                handlers: region_handlers,
                parent,
            })
            .expect("the builder creates every handler entry block and every parent region");
        region_ids.push(region);
        for (handler_position, &handler_index) in draft.handler_indices.iter().enumerate() {
            handler_refs[handler_index] = Some(HandlerRef::new(region, handler_position));
        }
    }
    handler_refs.into_iter().flatten().collect()
}

fn strictly_contains<A: AddressSpace>(outer: &Range<A>, inner: &Range<A>) -> bool {
    (outer.start != inner.start || outer.end != inner.end)
        && outer.start <= inner.start
        && inner.end <= outer.end
}

#[cfg(test)]
mod tests;
