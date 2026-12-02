//! The flow vocabulary on its own: how every [`Flow`] variant ends blocks,
//! continues, names targets, and expands into transfers with edge roles.
//!
//! Expectations are the table the `Flow` and `EdgeRole` documentation
//! states, written out once per variant.

use cfglib::{EdgeKind, EdgeRole, Flow, Transfer, UnresolvedRole};

type TestFlow = Flow<u32, char>;

/// `(target, structural kind, unresolved role)` of every transfer `flow`
/// makes from address 10 when the next position is `next`.
fn transfers(
    flow: &TestFlow,
    next: Option<u32>,
) -> Vec<(Option<u32>, EdgeKind, Option<UnresolvedRole>)> {
    flow.transfers(10, next)
        .map(|transfer| {
            (
                transfer.target,
                transfer.role.kind(),
                transfer.role.unresolved_role(),
            )
        })
        .collect()
}

struct Row {
    flow: TestFlow,
    ends_block: bool,
    continues: bool,
    is_call: bool,
    direct_target: Option<u32>,
    transfers: Vec<(Option<u32>, EdgeKind, Option<UnresolvedRole>)>,
}

/// The rows of the flows that name no direct target, in table order.
fn targetless_rows() -> Vec<Row> {
    use EdgeKind::{
        Call, CallReturn, ConditionalFalse, ConditionalTrue, ExceptionUnwind, Fallthrough, Jump,
    };
    vec![
        Row {
            flow: Flow::Next,
            ends_block: false,
            continues: true,
            is_call: false,
            direct_target: None,
            transfers: vec![(Some(11), Fallthrough, None)],
        },
        Row {
            flow: Flow::Return,
            ends_block: true,
            continues: false,
            is_call: false,
            direct_target: None,
            transfers: vec![],
        },
        Row {
            flow: Flow::ConditionalReturn,
            ends_block: true,
            continues: true,
            is_call: false,
            direct_target: None,
            transfers: vec![(Some(11), ConditionalFalse, None)],
        },
        Row {
            flow: Flow::Throw,
            ends_block: true,
            continues: false,
            is_call: false,
            direct_target: None,
            transfers: vec![],
        },
        Row {
            flow: Flow::Indirect,
            ends_block: true,
            continues: false,
            is_call: false,
            direct_target: None,
            transfers: vec![(None, Jump, Some(UnresolvedRole::Jump))],
        },
        Row {
            flow: Flow::ConditionalIndirect,
            ends_block: true,
            continues: true,
            is_call: false,
            direct_target: None,
            transfers: vec![
                (
                    None,
                    ConditionalTrue,
                    Some(UnresolvedRole::ConditionalTaken),
                ),
                (Some(11), ConditionalFalse, None),
            ],
        },
        Row {
            flow: Flow::IndirectCall,
            ends_block: true,
            continues: true,
            is_call: true,
            direct_target: None,
            transfers: vec![
                (None, Call, Some(UnresolvedRole::Call)),
                (Some(11), CallReturn, None),
            ],
        },
        Row {
            flow: Flow::Trap,
            ends_block: true,
            continues: false,
            is_call: false,
            direct_target: None,
            transfers: vec![(None, ExceptionUnwind, Some(UnresolvedRole::Exceptional))],
        },
        Row {
            flow: Flow::ConditionalTrap,
            ends_block: true,
            continues: true,
            is_call: false,
            direct_target: None,
            transfers: vec![
                (None, ExceptionUnwind, Some(UnresolvedRole::Exceptional)),
                (Some(11), Fallthrough, None),
            ],
        },
    ]
}

/// The rows of the flows that name one direct target, in table order.
fn single_target_rows() -> Vec<Row> {
    use EdgeKind::{
        Call, CallReturn, ConditionalFalse, ConditionalTrue, ExceptionUnwind, Fallthrough, Jump,
    };
    vec![
        Row {
            flow: Flow::Jump { target: 40 },
            ends_block: true,
            continues: false,
            is_call: false,
            direct_target: Some(40),
            transfers: vec![(Some(40), Jump, Some(UnresolvedRole::Jump))],
        },
        Row {
            flow: Flow::Conditional { target: 40 },
            ends_block: true,
            continues: true,
            is_call: false,
            direct_target: Some(40),
            transfers: vec![
                (
                    Some(40),
                    ConditionalTrue,
                    Some(UnresolvedRole::ConditionalTaken),
                ),
                (Some(11), ConditionalFalse, None),
            ],
        },
        Row {
            flow: Flow::Call { target: 40 },
            ends_block: true,
            continues: true,
            is_call: true,
            direct_target: Some(40),
            transfers: vec![
                (Some(40), Call, Some(UnresolvedRole::Call)),
                (Some(11), CallReturn, None),
            ],
        },
        Row {
            flow: Flow::TailCall { target: 40 },
            ends_block: true,
            continues: false,
            is_call: true,
            direct_target: Some(40),
            transfers: vec![(Some(40), Call, Some(UnresolvedRole::Call))],
        },
        Row {
            flow: Flow::Exceptional { target: 40 },
            ends_block: true,
            continues: true,
            is_call: false,
            direct_target: Some(40),
            transfers: vec![
                (Some(40), ExceptionUnwind, Some(UnresolvedRole::Exceptional)),
                (Some(11), Fallthrough, None),
            ],
        },
    ]
}

/// The row of the multi-way switch: a default and two keyed cases.
fn switch_row() -> Row {
    use EdgeKind::SwitchCase;
    Row {
        flow: Flow::Switch {
            default: 50,
            cases: vec![('a', 60), ('b', 70)],
        },
        ends_block: true,
        continues: false,
        is_call: false,
        direct_target: None,
        transfers: vec![
            (Some(50), SwitchCase, Some(UnresolvedRole::SwitchDefault)),
            (
                Some(60),
                SwitchCase,
                Some(UnresolvedRole::SwitchCase { index: 0 }),
            ),
            (
                Some(70),
                SwitchCase,
                Some(UnresolvedRole::SwitchCase { index: 1 }),
            ),
        ],
    }
}

fn rows() -> Vec<Row> {
    let mut rows = targetless_rows();
    rows.extend(single_target_rows());
    rows.push(switch_row());
    rows
}

#[test]
fn every_flow_variant_has_the_documented_block_and_transfer_shape() {
    for row in rows() {
        let flow = &row.flow;
        assert_eq!(flow.ends_block(), row.ends_block, "{flow:?} ends_block");
        assert_eq!(flow.continues(), row.continues, "{flow:?} continues");
        assert_eq!(flow.is_call(), row.is_call, "{flow:?} is_call");
        assert_eq!(
            flow.direct_target(),
            row.direct_target,
            "{flow:?} direct_target"
        );
        assert_eq!(
            transfers(flow, Some(11)),
            row.transfers,
            "{flow:?} transfers"
        );
    }
}

#[test]
fn a_flow_without_a_next_position_skips_only_its_continuation() {
    for row in rows() {
        // A flow that continues lists its continuation last, so losing the
        // next position drops exactly that one transfer.
        let expected = if row.continues {
            row.transfers[..row.transfers.len() - 1].to_vec()
        } else {
            row.transfers.clone()
        };
        assert_eq!(transfers(&row.flow, None), expected, "{:?}", row.flow);
    }
}

#[test]
fn a_call_continuation_names_the_calling_operation() {
    for flow in [TestFlow::Call { target: 40 }, TestFlow::IndirectCall] {
        let continuation: Transfer<'_, u32, char> = flow
            .transfers(10, Some(11))
            .nth(1)
            .expect("a call continues after it returns");
        assert_eq!(
            continuation.role,
            EdgeRole::CallContinuation { call_site: 10 }
        );
        assert_eq!(continuation.target, Some(11));
    }
}

#[test]
fn switch_cases_carry_their_dispatch_index_and_key() {
    let flow: TestFlow = Flow::Switch {
        default: 50,
        cases: vec![('x', 60), ('y', 70)],
    };
    let roles: Vec<_> = flow.transfers(10, Some(11)).map(|t| t.role).collect();
    assert_eq!(
        roles,
        [
            EdgeRole::SwitchDefault,
            EdgeRole::SwitchCase {
                index: 0,
                key: &'x'
            },
            EdgeRole::SwitchCase {
                index: 1,
                key: &'y'
            },
        ]
    );
}

/// Every role maps to one structural kind; only a call role is a call; a
/// continuation and an exception-model role have no unresolved form, and a
/// computed transfer reports the role a named one would.
#[test]
fn every_edge_role_maps_to_one_kind_call_flag_and_unresolved_form() {
    use UnresolvedRole as U;
    /// A role, its kind, whether it is a call, and its unresolved form.
    type RoleRow<'a> = (
        EdgeRole<'a, u32, char>,
        EdgeKind,
        bool,
        Option<UnresolvedRole>,
    );
    let key = 'k';
    let table: [RoleRow<'_>; 12] = [
        (EdgeRole::Sequential, EdgeKind::Fallthrough, false, None),
        (
            EdgeRole::ConditionalTaken,
            EdgeKind::ConditionalTrue,
            false,
            Some(U::ConditionalTaken),
        ),
        (
            EdgeRole::ConditionalFallThrough,
            EdgeKind::ConditionalFalse,
            false,
            None,
        ),
        (EdgeRole::Jump, EdgeKind::Jump, false, Some(U::Jump)),
        (
            EdgeRole::SwitchDefault,
            EdgeKind::SwitchCase,
            false,
            Some(U::SwitchDefault),
        ),
        (
            EdgeRole::SwitchCase {
                index: 3,
                key: &key,
            },
            EdgeKind::SwitchCase,
            false,
            Some(U::SwitchCase { index: 3 }),
        ),
        (EdgeRole::Call, EdgeKind::Call, true, Some(U::Call)),
        (
            EdgeRole::CallContinuation { call_site: 7 },
            EdgeKind::CallReturn,
            false,
            None,
        ),
        (
            EdgeRole::Exceptional,
            EdgeKind::ExceptionUnwind,
            false,
            Some(U::Exceptional),
        ),
        (
            EdgeRole::Unwind { handler: 2 },
            EdgeKind::ExceptionUnwind,
            false,
            None,
        ),
        (
            EdgeRole::Route { route: 1 },
            EdgeKind::ExceptionUnwind,
            false,
            None,
        ),
        (
            EdgeRole::Continue { route: 1 },
            EdgeKind::ExceptionContinue,
            false,
            None,
        ),
    ];
    for (role, kind, is_call, unresolved) in table {
        assert_eq!(role.kind(), kind, "{role:?}");
        assert_eq!(role.is_call(), is_call, "{role:?}");
        assert_eq!(role.unresolved_role(), unresolved, "{role:?}");
    }
}
