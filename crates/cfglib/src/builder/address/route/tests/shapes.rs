extern crate alloc;

use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;

use super::{Built, body, build, call, funclets, main_code, route, stream, wire};
use crate::block::BlockId;
use crate::builder::address::tests::Inst;
use crate::builder::address::{
    AddressCfgOptions, HopEnd, UnwindEnd, UnwindHop, UnwindRoute, UnwindStep, build_address_cfg,
};
use crate::edge::EdgeKind;
use crate::flow::Flow;

const RET: Flow<u32, i32> = Flow::Return;
const NEXT: Flow<u32, i32> = Flow::Next;

/// Two protected instructions that enter the funclet at 10 with different
/// remaining paths, so the funclet has two instances.
fn two_contexts() -> [UnwindRoute<u32>; 2] {
    [
        route(0..1, vec![(funclets(&[10]), UnwindEnd::Handler(30))]),
        route(1..2, vec![(funclets(&[10, 20]), UnwindEnd::Propagate)]),
    ]
}

fn assert_instances_isolated(built: &Built, address: u32) {
    let instances = built.instances_of(address);
    assert_eq!(instances.len(), 2, "two contexts, two instances");
    let (first, second) = (built.reach(instances[0]), built.reach(instances[1]));
    assert!(first.is_disjoint(&second));
    assert_eq!(
        first.len(),
        second.len(),
        "the copy has the shape of the original"
    );
}

#[test]
fn handlers_at_several_positions_are_exact() {
    let instructions = stream(&[
        main_code(2),
        body(10, &[RET]),
        body(20, &[RET]),
        body(30, &[RET]),
        body(40, &[RET]),
        body(50, &[RET]),
        body(60, &[RET]),
    ]);
    let routes = [route(
        0..1,
        vec![
            (vec![], UnwindEnd::Handler(60)),
            (funclets(&[10]), UnwindEnd::Handler(40)),
            (funclets(&[10, 20]), UnwindEnd::Handler(50)),
            (funclets(&[10, 20, 30]), UnwindEnd::Propagate),
        ],
    )];
    let built = build(instructions, &routes);

    built.assert_exact(&routes, &[40, 50, 60]);
    assert_eq!(
        built.route_edges(),
        BTreeSet::from([(0, 10), (0, 60), (10, 20), (10, 40), (20, 30), (20, 50)]),
    );
}

#[test]
fn trailing_calls_of_a_path_belong_to_its_end() {
    let instructions = stream(&[main_code(2), body(10, &[RET])]);
    let routes = [route(
        0..1,
        vec![
            (vec![UnwindStep::Funclet(10), call(4)], UnwindEnd::Propagate),
            (vec![UnwindStep::Funclet(10), call(3)], UnwindEnd::Propagate),
        ],
    )];
    let built = build(instructions, &routes);

    assert_eq!(
        built.hops_of(built.block_of(10)),
        [&UnwindHop {
            source: built.block_of(10),
            end: HopEnd::Leave,
            calls: vec![vec![3], vec![4]],
        }]
    );
    assert_eq!(
        built.hops_of(built.block_of(0)),
        [&UnwindHop {
            source: built.block_of(0),
            end: HopEnd::Block(built.block_of(10)),
            calls: vec![vec![]],
        }],
        "the trailing calls run after the funclet, not before it"
    );
}

#[test]
fn a_funclet_with_two_returns_enters_the_next_step_from_both() {
    let instructions = stream(&[
        main_code(2),
        body(10, &[Flow::Conditional { target: 13 }, RET]),
        body(13, &[RET]),
        body(20, &[RET]),
        body(30, &[RET]),
    ]);
    let routes = two_contexts();
    let built = build(instructions, &routes);

    built.assert_exact(&routes, &[30]);
    let handler_edges: BTreeSet<_> = built
        .route_edges()
        .into_iter()
        .filter(|&(_, target)| target == 30)
        .collect();
    assert_eq!(handler_edges, BTreeSet::from([(11, 30), (13, 30)]));
    assert_eq!(built.instances_of(13).len(), 2);
    assert_eq!(
        built.route_edges().iter().filter(|(_, t)| *t == 20).count(),
        2,
        "each return of the other instance enters the next funclet"
    );
}

#[test]
fn a_funclet_that_ends_in_a_tail_jump_returns_through_the_jump() {
    let instructions = stream(&[
        main_code(2),
        body(10, &[NEXT, Flow::Jump { target: 900 }]),
        body(20, &[RET]),
        body(30, &[RET]),
    ]);
    let routes = [route(
        0..1,
        vec![
            (funclets(&[10]), UnwindEnd::Handler(30)),
            (funclets(&[10, 20]), UnwindEnd::Propagate),
        ],
    )];
    let built = build(instructions, &routes);

    built.assert_exact(&routes, &[30]);
    assert_eq!(
        built.route_edges(),
        BTreeSet::from([(0, 10), (11, 20), (11, 30)]),
        "the tail jump leaves the block, and the block has the unwind edges"
    );
}

#[test]
fn a_funclet_that_ends_in_a_tail_call_returns_through_the_call() {
    // Unlike a jump, a tail call returns to the runtime even when the stream
    // holds its target.
    let instructions = stream(&[
        main_code(2),
        body(10, &[NEXT, Flow::TailCall { target: 30 }]),
        body(20, &[RET]),
        body(30, &[RET]),
    ]);
    let routes = [route(
        0..1,
        vec![(funclets(&[10, 20]), UnwindEnd::Propagate)],
    )];
    let built = build(instructions, &routes);

    built.assert_exact(&routes, &[]);
    assert_eq!(built.route_edges(), BTreeSet::from([(0, 10), (11, 20)]));
}

#[test]
fn a_jump_inside_the_stream_is_no_return() {
    let instructions = stream(&[
        main_code(2),
        body(10, &[Flow::Jump { target: 12 }]),
        body(12, &[RET]),
        body(30, &[RET]),
    ]);
    let routes = [route(0..1, vec![(funclets(&[10]), UnwindEnd::Handler(30))])];
    let built = build(instructions, &routes);

    built.assert_exact(&routes, &[30]);
    assert_eq!(
        built.route_edges(),
        BTreeSet::from([(0, 10), (12, 30)]),
        "only the return at 12 enters the handler"
    );
}

#[test]
fn a_funclet_that_never_returns_has_no_way_on() {
    let instructions = stream(&[
        main_code(2),
        body(10, &[Flow::Jump { target: 10 }]),
        body(20, &[RET]),
    ]);
    let routes = [route(
        0..1,
        vec![
            (funclets(&[10]), UnwindEnd::Propagate),
            (funclets(&[20]), UnwindEnd::Propagate),
        ],
    )];
    let built = build(instructions, &routes);

    assert_eq!(
        built.paths_from(built.block_of(0), &[]),
        BTreeSet::from([(vec![20], UnwindEnd::Propagate)]),
        "the way through the funclet that never returns ends in the funclet"
    );
    assert_eq!(built.hops_of(built.block_of(10)), Vec::<&UnwindHop>::new());
    assert_eq!(built.route_edges(), BTreeSet::from([(0, 10), (0, 20)]));
}

#[test]
fn a_funclet_with_an_inner_branch_is_copied_with_all_its_blocks() {
    let instructions = stream(&[
        main_code(2),
        body(
            10,
            &[
                Flow::Conditional { target: 13 },
                NEXT,
                Flow::Jump { target: 14 },
                NEXT,
                RET,
            ],
        ),
        body(20, &[RET]),
        body(30, &[RET]),
    ]);
    let routes = two_contexts();
    let built = build(instructions, &routes);

    built.assert_exact(&routes, &[30]);
    assert_instances_isolated(&built, 10);
    assert_eq!(built.instances_of(14).len(), 2);
    assert_eq!(built.instances_of(13).len(), 2);
    assert_eq!(built.instances_of(11).len(), 2);
}

#[test]
fn a_funclet_that_loops_is_copied_with_a_loop_in_the_copy() {
    let instructions = stream(&[
        main_code(2),
        body(10, &[NEXT, Flow::Conditional { target: 10 }, RET]),
        body(20, &[RET]),
        body(30, &[RET]),
    ]);
    let routes = two_contexts();
    let built = build(instructions, &routes);

    built.assert_exact(&routes, &[30]);
    assert_instances_isolated(&built, 10);
    for entry in built.instances_of(10) {
        assert!(
            built.graph.cfg.successors(entry).any(|next| next == entry),
            "the loop of each instance goes back to the entry of that instance"
        );
    }
}

#[test]
fn a_call_in_a_funclet_keeps_its_callee_and_is_not_copied() {
    let instructions = stream(&[
        main_code(2),
        body(10, &[Flow::Call { target: 70 }, RET]),
        body(20, &[RET]),
        body(30, &[RET]),
        body(70, &[RET]),
    ]);
    let routes = two_contexts();
    let built = build(instructions, &routes);

    built.assert_exact(&routes, &[30]);
    assert_eq!(
        built.instances_of(70).len(),
        1,
        "the callee is no funclet block"
    );
    let callee = built.block_of(70);
    for entry in built.instances_of(10) {
        let calls = built
            .graph
            .cfg
            .outgoing(entry)
            .filter(|&edge| built.graph.cfg.edge(edge).data().kind() == EdgeKind::Call)
            .map(|edge| built.graph.cfg.edge(edge).target())
            .collect::<Vec<_>>();
        assert_eq!(calls, [callee], "each instance calls the callee");
    }
    assert_eq!(built.instances_of(11).len(), 2);
}

#[test]
fn a_funclet_that_falls_into_another_funclet_runs_a_copy_of_it() {
    // The funclet at 10 falls through into the entry of the funclet at 11,
    // which the routes name as well.
    let instructions = stream(&[
        main_code(2),
        body(10, &[NEXT]),
        body(11, &[RET]),
        body(30, &[RET]),
    ]);
    let routes = [
        route(0..1, vec![(funclets(&[10]), UnwindEnd::Handler(30))]),
        route(1..2, vec![(funclets(&[10, 11]), UnwindEnd::Propagate)]),
    ];
    let built = build(instructions, &routes);

    built.assert_exact(&routes, &[30]);
    assert_instances_isolated(&built, 10);
    assert_eq!(
        built.instances_of(11).len(),
        3,
        "the code at 11 runs in the frame of each instance of 10 and in its own"
    );
}

/// The code of a funclet at 10 with a protected instruction of its own, whose
/// handler at 13 goes back into the funclet at 12, and the funclet at 20 and
/// the handler at 30 that come after it.
fn a_try_in_a_funclet() -> Vec<Inst> {
    stream(&[
        main_code(2),
        body(10, &[NEXT, NEXT, RET, NEXT, Flow::Jump { target: 12 }]),
        body(20, &[RET]),
        body(30, &[RET]),
    ])
}

/// The way of the protected instruction in the funclet of
/// [`a_try_in_a_funclet`].
fn inner_route() -> UnwindRoute<u32> {
    route(
        10..11,
        vec![
            (vec![call(7)], UnwindEnd::Handler(13)),
            (vec![call(8)], UnwindEnd::Propagate),
        ],
    )
}

/// Checks that the instance of the funclet at `entry` holds its own handler,
/// and that every return of it goes to the address `next`.
fn assert_holds_its_handler(built: &Built, entry: BlockId, next: u32) {
    let ends: BTreeSet<_> = built.hops_of(entry).iter().map(|hop| hop.end).collect();
    let handler = built
        .instances_of(13)
        .into_iter()
        .find(|&handler| ends.contains(&HopEnd::Block(handler)))
        .expect("the protected instruction has a way to a handler");
    assert_eq!(
        ends,
        BTreeSet::from([HopEnd::Block(handler), HopEnd::Leave])
    );
    let after_handler = built.reach(handler);
    let ret = built
        .instances_of(12)
        .into_iter()
        .find(|block| after_handler.contains(block))
        .expect("the handler goes back into the funclet");
    assert!(
        built.reach(entry).contains(&ret),
        "the handler and the funclet share the return of the instance"
    );
    assert_eq!(built.first_address(built.next_block(ret)), next);
}

#[test]
fn each_instance_of_a_funclet_holds_the_handlers_of_its_code() {
    let routes: Vec<_> = two_contexts().into_iter().chain([inner_route()]).collect();
    let built = build(a_try_in_a_funclet(), &routes);

    for address in [10, 12, 13] {
        assert_eq!(built.instances_of(address).len(), 2, "{address}");
    }
    for (source, next) in [(0, 30), (1, 20)] {
        let entry = built.next_block(built.block_of(source));
        assert_holds_its_handler(&built, entry, next);
    }
}

#[test]
fn a_jump_runs_instances_of_its_funclets_with_their_handlers() {
    let instructions = stream(&[
        body(0, &[Flow::Jump { target: 2 }, RET, RET]),
        a_try_in_a_funclet().split_off(3),
    ]);
    let routes = [
        route(0..1, vec![(funclets(&[10]), UnwindEnd::Propagate)]),
        inner_route(),
        route(0..1, vec![(funclets(&[10, 20]), UnwindEnd::Jump(2))]),
    ];
    let mut graph = build_address_cfg(
        instructions,
        &[],
        AddressCfgOptions {
            routes: Some(&routes),
            ..AddressCfgOptions::default()
        },
        wire,
    )
    .expect("valid");
    let hops = graph.add_unwind_routes(&routes, wire).expect("valid");
    let built = Built { graph, hops };

    let site = built.block_of(0);
    let jumped = built
        .graph
        .cfg
        .outgoing(site)
        .map(|edge| built.graph.cfg.edge(edge))
        .find(|edge| edge.kind() == EdgeKind::Jump)
        .expect("the jump keeps its edge")
        .target();
    let raised = built.next_block(site);
    assert_ne!(
        jumped, raised,
        "an exception and the jump go on in two ways"
    );
    assert_holds_its_handler(&built, jumped, 20);
    let second = built
        .instances_of(20)
        .into_iter()
        .find(|&block| !built.hops_of(block).is_empty())
        .expect("the second funclet runs");
    assert_eq!(built.next_block(second), built.block_of(2));
    let raised_return = built
        .reach(raised)
        .into_iter()
        .find(|&block| built.first_address(block) == 12)
        .expect("the instance returns");
    assert_eq!(
        built
            .hops_of(raised_return)
            .iter()
            .map(|hop| hop.end)
            .collect::<Vec<_>>(),
        [HopEnd::Leave]
    );
}

#[test]
fn a_way_out_of_a_funclet_ends_in_the_function() {
    // The instruction at 10 unwinds out of the funclet to 30, which no other
    // way reaches and whose return is the return of the function.
    let routes: Vec<_> = two_contexts()
        .into_iter()
        .map(|mut route| {
            for path in &mut route.paths {
                path.end = UnwindEnd::Propagate;
            }
            route
        })
        .chain([route(10..11, vec![(vec![], UnwindEnd::Outer(30))])])
        .collect();
    let built = build(a_try_in_a_funclet(), &routes);

    assert_eq!(built.instances_of(30), [built.block_of(30)]);
    for entry in built.instances_of(10) {
        assert_eq!(built.next_block(entry), built.block_of(30));
    }
    assert_eq!(built.hops_of(built.block_of(30)), Vec::<&UnwindHop>::new());
}

#[test]
fn a_raise_in_a_funclet_leaves_it_for_the_handler_that_runs_after_it() {
    // The handler at 20 protects the function and the funclet at 10.
    let instructions = stream(&[
        main_code(1),
        body(10, &[Flow::Next, Flow::Return]),
        body(20, &[Flow::Return]),
    ]);
    let routes = [
        route(0..1, vec![(funclets(&[10]), UnwindEnd::Handler(20))]),
        route(10..11, vec![(Vec::new(), UnwindEnd::Handler(20))]),
    ];

    let built = build(instructions, &routes);

    let handler = built.block_of(20);
    for address in [10, 11] {
        assert_eq!(built.next_block(built.block_of(address)), handler);
    }
    assert!(
        built.hops_of(handler).is_empty(),
        "the return of the handler is a return of the function"
    );
}

#[test]
fn a_raise_in_a_funclet_takes_the_ways_of_its_activation() {
    // The filter at 10 decides about the raises at 0 and at 1. When it raises, the
    // runtime goes on as after its return, but only to the end that declines: the
    // cleanup at 20 stands before it for the raise at 1 alone.
    let instructions = stream(&[
        main_code(2),
        body(10, &[Flow::Next, Flow::Return]),
        body(20, &[Flow::Return]),
        body(30, &[Flow::Return]),
        body(40, &[Flow::Return]),
    ]);
    let ways = |cleanups: &[u32]| {
        let path = |abandoned: &[UnwindStep<u32>], end| {
            let steps = [&funclets(&[10]), abandoned, &funclets(cleanups)].concat();
            (steps, UnwindEnd::Handler(end))
        };
        vec![
            path(&[], 30),
            path(&[], 40),
            path(&[UnwindStep::Abandoned], 40),
        ]
    };
    let routes = [
        route(0..1, ways(&[])),
        route(1..2, ways(&[20])),
        route(10..11, vec![(Vec::new(), UnwindEnd::Abandon)]),
    ];

    let built = build(instructions, &routes);

    let raising = built.instances_of(10).into_iter();
    let mut found: Vec<u32> = raising
        .map(|block| built.first_address(built.next_block(block)))
        .collect();
    found.sort_unstable();
    assert_eq!(found, [20, 40]);
}
