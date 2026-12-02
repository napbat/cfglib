use super::*;
use crate::flow::UnresolvedRole;
use crate::graph::traverse::depth_first_preorder;
use crate::graph::view::Direction;
use crate::test_util::{MockInst, ff, ret};
use alloc::vec;

/// An instruction of a stream with gotos and labels.
#[derive(Debug, Clone)]
struct GotoInst(FlowEffect<&'static str, ()>);

impl GotoInst {
    /// The token this instruction defines, if it is a label.
    fn label(&self) -> Option<&'static str> {
        match self.0 {
            FlowEffect::Label(name) => Some(name),
            _ => None,
        }
    }
}

fn gi(flow: Flow<&'static str, ()>) -> GotoInst {
    GotoInst(FlowEffect::Flow(flow))
}

fn goto(target: &'static str) -> GotoInst {
    gi(Flow::Jump { target })
}

fn label(name: &'static str) -> GotoInst {
    GotoInst(FlowEffect::Label(name))
}

impl FlowControl for GotoInst {
    type Target = &'static str;
    type CaseKey = ();

    fn flow_effect(&self) -> FlowEffect<&'static str, ()> {
        self.0.clone()
    }
}

/// Assert the built graph's blocks (by instruction mnemonic, in creation
/// order: block identities are observable) and its set of edges (as
/// `(source, target, kind)`, compared sorted so wiring order is not pinned).
/// `id` names the case in a failure message.
fn assert_shape(
    id: &str,
    cfg: &Cfg<MockInst>,
    blocks: &[&[&str]],
    edges: &[(usize, usize, EdgeKind)],
) {
    let actual_blocks: Vec<Vec<&str>> = cfg
        .block_ids()
        .map(|block| {
            cfg.block(block)
                .instructions()
                .iter()
                .map(|i| i.1)
                .collect()
        })
        .collect();
    let expected_blocks: Vec<Vec<&str>> = blocks.iter().map(|block| block.to_vec()).collect();
    assert_eq!(actual_blocks, expected_blocks, "blocks of {id}");
    let mut actual_edges: Vec<_> = cfg
        .edges()
        .map(|edge| {
            (
                edge.source().index(),
                edge.target().index(),
                edge.kind() as usize,
            )
        })
        .collect();
    let mut expected_edges: Vec<_> = edges
        .iter()
        .map(|&(source, target, kind)| (source, target, kind as usize))
        .collect();
    actual_edges.sort_unstable();
    expected_edges.sort_unstable();
    assert_eq!(actual_edges, expected_edges, "edges of {id}");
}

#[test]
fn leading_label_and_conditional_continuation_stay_connected() {
    // A label as the first instruction: the (empty) entry must still
    // reach it, or the whole function body is unreachable.
    let cfg = CfgBuilder::build(vec![label("head"), gi(Flow::Next), gi(Flow::Return)]).unwrap();
    let reachable = depth_first_preorder(&cfg, cfg.entry(), Direction::Forward);
    assert_eq!(reachable.len(), cfg.block_count(), "all blocks reachable");

    // A label directly after a conditional jump IS the false-path
    // continuation; the edge must exist.
    let cfg = CfgBuilder::build(vec![
        gi(Flow::Conditional { target: "skip" }),
        label("skip"),
        gi(Flow::Return),
    ])
    .unwrap();
    let reachable = depth_first_preorder(&cfg, cfg.entry(), Direction::Forward);
    assert_eq!(reachable.len(), cfg.block_count(), "false path connected");
}

#[test]
fn resolve_wires_forward_goto() {
    let mut cfg = CfgBuilder::build(vec![
        gi(Flow::Next),
        goto("exit"),
        gi(Flow::Next), // dead code between jump and label
        label("exit"),
        gi(Flow::Return),
    ])
    .unwrap();

    let resolution = resolve_jump_edges(&mut cfg);
    assert_eq!(resolution.resolved, 1);
    assert_eq!(
        resolution.unresolved,
        [] as [UnresolvedTransfer<&str, BlockId>; 0]
    );
    let jump_edge = cfg
        .edges()
        .find(|edge| edge.kind() == EdgeKind::Jump)
        .expect("goto edge wired");
    assert_eq!(jump_edge.source(), cfg.entry());
    let target_block = cfg.block(jump_edge.target());
    assert_eq!(target_block.instructions()[0].label(), Some("exit"));
}

#[test]
fn resolve_wires_backward_goto_and_conditional_taken_edge() {
    let mut cfg = CfgBuilder::build(vec![
        label("head"),
        gi(Flow::Next),
        gi(Flow::Conditional { target: "head" }),
        gi(Flow::Return),
    ])
    .unwrap();

    let resolution = resolve_jump_edges(&mut cfg);
    assert_eq!(resolution.resolved, 1);
    let taken = cfg
        .edges()
        .find(|edge| edge.kind() == EdgeKind::ConditionalTrue)
        .expect("taken edge wired");
    assert_eq!(
        cfg.block(taken.target()).instructions()[0].label(),
        Some("head")
    );
    // The builder's fallthrough continuation edge is still present.
    assert!(
        cfg.edges()
            .any(|edge| edge.kind() == EdgeKind::ConditionalFalse)
    );
}

#[test]
fn resolve_reports_unresolved_and_is_idempotent() {
    let mut cfg = CfgBuilder::build(vec![
        gi(Flow::Next),
        goto("nowhere"),
        label("here"),
        goto("here"),
    ])
    .unwrap();

    let first = resolve_jump_edges(&mut cfg);
    assert_eq!(first.resolved, 1);
    assert_eq!(
        first.unresolved,
        [UnresolvedTransfer {
            source: cfg.entry(),
            target: Some("nowhere"),
            role: UnresolvedRole::Jump,
        }]
    );

    let second = resolve_jump_edges(&mut cfg);
    assert_eq!(second.resolved, 0, "already-wired edges are not duplicated");
    assert_eq!(second.unresolved.len(), 1);
}

#[test]
fn resolve_wires_jumps_in_a_graph_with_an_edge_payload() {
    use crate::exception::ExceptionFlow;

    let mut cfg = Cfg::<GotoInst, ExceptionFlow<u8>>::with_edge_payload();
    let target = cfg.new_block();
    cfg.block_mut(cfg.entry()).push(goto("end"));
    cfg.block_mut(target).push(label("end"));

    let first = resolve_jump_edges(&mut cfg);
    assert_eq!(first.resolved, 1);
    let jump = cfg
        .edges()
        .find(|edge| edge.kind() == EdgeKind::Jump)
        .expect("the goto's edge is wired");
    assert_eq!((jump.source(), jump.target()), (cfg.entry(), target));
    assert_eq!(
        jump.payload(),
        &ExceptionFlow::default(),
        "a wired edge carries the default payload"
    );
    assert_eq!(resolve_jump_edges(&mut cfg).resolved, 0);
}

/// One structured stream and the graph its build must produce.
struct ShapeCase {
    id: &'static str,
    stream: Vec<MockInst>,
    blocks: &'static [&'static [&'static str]],
    edges: &'static [(usize, usize, EdgeKind)],
}

fn op(effect: FlowEffect<&'static str, ()>, name: &'static str) -> MockInst {
    MockInst(effect, name)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "a table test keeps all its rows in one table"
)]
fn structured_streams_build_their_exact_shape() {
    use EdgeKind::{
        Back, ConditionalFalse, ConditionalTrue, Fallthrough, SwitchCase, Unconditional,
    };
    use FlowEffect as E;
    let cases = vec![
        ShapeCase {
            id: "linear block",
            stream: vec![ff("a"), ff("b"), ff("c")],
            blocks: &[&["a", "b", "c"]],
            edges: &[],
        },
        // The trailing empty block after a return is trimmed.
        ShapeCase {
            id: "single return",
            stream: vec![ff("a"), ret("ret")],
            blocks: &[&["a", "ret"]],
            edges: &[],
        },
        // Without an `else`, the false path goes straight to the merge.
        ShapeCase {
            id: "if endif",
            stream: vec![
                ff("a"),
                op(E::ConditionalOpen, "if"),
                ff("b"),
                op(E::ConditionalClose, "endif"),
                ff("c"),
                ret("ret"),
            ],
            blocks: &[&["a", "if"], &["b"], &["c", "ret"]],
            edges: &[
                (0, 1, ConditionalTrue),
                (1, 2, Fallthrough),
                (0, 2, ConditionalFalse),
            ],
        },
        ShapeCase {
            id: "if else endif",
            stream: vec![
                ff("a"),
                op(E::ConditionalOpen, "if"),
                ff("b"),
                op(E::ConditionalAlternate, "else"),
                ff("c"),
                op(E::ConditionalClose, "endif"),
                ff("d"),
                ret("ret"),
            ],
            blocks: &[&["a", "if"], &["b"], &["else", "c"], &["d", "ret"]],
            edges: &[
                (0, 1, ConditionalTrue),
                (0, 2, ConditionalFalse),
                (1, 3, Fallthrough),
                (2, 3, Fallthrough),
            ],
        },
        // The header bb1 loops onto itself; the post-loop block bb2 is
        // unreachable without a break.
        ShapeCase {
            id: "simple loop",
            stream: vec![
                op(E::LoopOpen, "loop"),
                ff("a"),
                op(E::LoopClose, "endloop"),
                ret("ret"),
            ],
            blocks: &[&["loop"], &["a"], &["ret"]],
            edges: &[(0, 1, Fallthrough), (1, 1, Back)],
        },
        // The break reaches the post-loop block bb3. The loop's back edge
        // starts in bb2, the unreachable code after the break.
        ShapeCase {
            id: "loop with break",
            stream: vec![
                op(E::LoopOpen, "loop"),
                ff("a"),
                op(E::Break, "break"),
                op(E::LoopClose, "endloop"),
                ret("ret"),
            ],
            blocks: &[&["loop"], &["a", "break"], &[], &["ret"]],
            edges: &[(0, 1, Fallthrough), (2, 1, Back), (1, 3, Unconditional)],
        },
        // The taken path goes to an empty break block bb2, which leaves for
        // the post-loop block bb4; the other path continues into `b`.
        ShapeCase {
            id: "loop with conditional break",
            stream: vec![
                op(E::LoopOpen, "loop"),
                ff("a"),
                op(E::ConditionalBreak, "breakc"),
                ff("b"),
                op(E::LoopClose, "endloop"),
                ret("ret"),
            ],
            blocks: &[&["loop"], &["a", "breakc"], &[], &["b"], &["ret"]],
            edges: &[
                (0, 1, Fallthrough),
                (1, 2, ConditionalTrue),
                (1, 3, ConditionalFalse),
                (3, 1, Back),
                (2, 4, Unconditional),
            ],
        },
        // `continue` closes the header bb1 onto itself; the loop's own back
        // edge starts in `b`, the code after it.
        ShapeCase {
            id: "continue",
            stream: vec![
                op(E::LoopOpen, "loop"),
                ff("a"),
                op(E::Continue, "continue"),
                ff("b"),
                op(E::LoopClose, "endloop"),
                ret("ret"),
            ],
            blocks: &[&["loop"], &["a", "continue"], &["b"], &["ret"]],
            edges: &[(0, 1, Fallthrough), (1, 1, Back), (2, 1, Back)],
        },
        ShapeCase {
            id: "conditional continue",
            stream: vec![
                op(E::LoopOpen, "loop"),
                ff("a"),
                op(E::ConditionalContinue, "continuec"),
                ff("b"),
                op(E::LoopClose, "endloop"),
                ret("ret"),
            ],
            blocks: &[&["loop"], &["a", "continuec"], &["b"], &["ret"]],
            edges: &[
                (0, 1, Fallthrough),
                (1, 1, ConditionalTrue),
                (1, 2, ConditionalFalse),
                (2, 1, Back),
            ],
        },
        // retc splits into an empty terminal return block and the
        // continuation.
        ShapeCase {
            id: "conditional return",
            stream: vec![
                ff("a"),
                op(E::Flow(Flow::ConditionalReturn), "retc"),
                ff("b"),
                ret("ret"),
            ],
            blocks: &[&["a", "retc"], &[], &["b", "ret"]],
            edges: &[(0, 1, ConditionalTrue), (0, 2, ConditionalFalse)],
        },
        // abort ends its block with no successor.
        ShapeCase {
            id: "throw",
            stream: vec![
                ff("a"),
                op(E::Flow(Flow::Throw), "abort"),
                ff("b"),
                ret("ret"),
            ],
            blocks: &[&["a", "abort"], &["b", "ret"]],
            edges: &[],
        },
        ShapeCase {
            id: "label",
            stream: vec![
                ff("a"),
                op(E::Label("label_0"), "label_0"),
                ff("b"),
                ret("ret"),
            ],
            blocks: &[&["a"], &["label_0", "b", "ret"]],
            edges: &[(0, 1, Fallthrough)],
        },
        // The statements before the first marker are the first arm; every
        // arm falls through to the merge.
        ShapeCase {
            id: "switch with cases",
            stream: vec![
                op(E::SwitchOpen, "switch"),
                ff("a"),
                op(E::SwitchCase, "case"),
                ff("b"),
                op(E::SwitchCase, "default"),
                ff("c"),
                op(E::SwitchClose, "endswitch"),
                ff("d"),
                ret("ret"),
            ],
            blocks: &[
                &["switch"],
                &["a"],
                &["case", "b"],
                &["default", "c"],
                &["d", "ret"],
            ],
            edges: &[
                (0, 1, SwitchCase),
                (0, 2, SwitchCase),
                (0, 3, SwitchCase),
                (1, 4, Fallthrough),
                (2, 4, Fallthrough),
                (3, 4, Fallthrough),
            ],
        },
        // The break wires to the post-switch merge bb4; bb2 is the code
        // after the break.
        ShapeCase {
            id: "switch break",
            stream: vec![
                op(E::SwitchOpen, "switch"),
                ff("a"),
                op(E::Break, "break"),
                op(E::SwitchCase, "case"),
                ff("b"),
                op(E::SwitchClose, "endswitch"),
                ff("c"),
                ret("ret"),
            ],
            blocks: &[
                &["switch"],
                &["a", "break"],
                &[],
                &["case", "b"],
                &["c", "ret"],
            ],
            edges: &[
                (0, 1, SwitchCase),
                (0, 3, SwitchCase),
                (2, 4, Fallthrough),
                (3, 4, Fallthrough),
                (1, 4, Unconditional),
            ],
        },
        // The loop header bb1 holds the `if`; the merge bb4 closes the loop.
        ShapeCase {
            id: "if in loop",
            stream: vec![
                op(E::LoopOpen, "loop"),
                op(E::ConditionalOpen, "if"),
                ff("a"),
                op(E::ConditionalAlternate, "else"),
                ff("b"),
                op(E::ConditionalClose, "endif"),
                op(E::LoopClose, "endloop"),
                ret("ret"),
            ],
            blocks: &[&["loop"], &["if"], &["a"], &["else", "b"], &[], &["ret"]],
            edges: &[
                (0, 1, Fallthrough),
                (1, 2, ConditionalTrue),
                (1, 3, ConditionalFalse),
                (2, 4, Fallthrough),
                (3, 4, Fallthrough),
                (4, 1, Back),
            ],
        },
        // bb2 is the loop header, bb3 the break block, bb4 the loop's
        // continuation, bb5 the post-loop block, and bb6 the merge of the `if`.
        ShapeCase {
            id: "loop in if",
            stream: vec![
                op(E::ConditionalOpen, "if"),
                op(E::LoopOpen, "loop"),
                ff("a"),
                op(E::ConditionalBreak, "breakc"),
                op(E::LoopClose, "endloop"),
                op(E::ConditionalClose, "endif"),
                ret("ret"),
            ],
            blocks: &[
                &["if"],
                &["loop"],
                &["a", "breakc"],
                &[],
                &[],
                &[],
                &["ret"],
            ],
            edges: &[
                (0, 1, ConditionalTrue),
                (1, 2, Fallthrough),
                (2, 3, ConditionalTrue),
                (2, 4, ConditionalFalse),
                (4, 2, Back),
                (3, 5, Unconditional),
                (5, 6, Fallthrough),
                (0, 6, ConditionalFalse),
            ],
        },
        // The `break` in the first arm (bb2) reaches the switch merge bb5,
        // which holds the `breakc`; only that one leaves the loop, for bb8.
        ShapeCase {
            id: "switch in loop",
            stream: vec![
                op(E::LoopOpen, "loop"),
                op(E::SwitchOpen, "switch"),
                ff("a"),
                op(E::Break, "break"),
                op(E::SwitchCase, "case"),
                ff("b"),
                op(E::SwitchClose, "endswitch"),
                op(E::ConditionalBreak, "breakc"),
                op(E::LoopClose, "endloop"),
                ret("ret"),
            ],
            blocks: &[
                &["loop"],
                &["switch"],
                &["a", "break"],
                &[],
                &["case", "b"],
                &["breakc"],
                &[],
                &[],
                &["ret"],
            ],
            edges: &[
                (0, 1, Fallthrough),
                (1, 2, SwitchCase),
                (1, 4, SwitchCase),
                (3, 5, Fallthrough),
                (4, 5, Fallthrough),
                (2, 5, Unconditional),
                (5, 6, ConditionalTrue),
                (5, 7, ConditionalFalse),
                (7, 1, Back),
                (6, 8, Unconditional),
            ],
        },
        // Calls stay in their block; a tail call does not continue, so `c`
        // is code nothing reaches.
        ShapeCase {
            id: "calls and tail call",
            stream: vec![
                ff("a"),
                op(E::Flow(Flow::Call { target: "f" }), "call"),
                op(E::Flow(Flow::IndirectCall), "icall"),
                ff("b"),
                op(E::Flow(Flow::TailCall { target: "g" }), "tail"),
                ff("c"),
            ],
            blocks: &[&["a", "call", "icall", "b", "tail"], &["c"]],
            edges: &[],
        },
    ];
    for case in cases {
        let cfg = CfgBuilder::build(case.stream).unwrap();
        assert_shape(case.id, &cfg, case.blocks, case.edges);
    }
}

#[test]
fn a_transfer_that_continues_beside_a_way_out_falls_into_a_new_block() {
    // a; xbegin -> abort; b; trapc; ret; abort: ret
    let mut cfg = CfgBuilder::build(vec![
        ff("a"),
        MockInst(
            FlowEffect::Flow(Flow::Exceptional { target: "abort" }),
            "xbegin",
        ),
        ff("b"),
        MockInst(FlowEffect::Flow(Flow::ConditionalTrap), "trapc"),
        ret("ret"),
        MockInst(FlowEffect::Label("abort"), "abort"),
        ret("ret2"),
    ])
    .unwrap();
    let fallthrough = [
        (0, 1, EdgeKind::Fallthrough),
        (1, 2, EdgeKind::Fallthrough),
        (3, 4, EdgeKind::Fallthrough),
    ];
    let blocks: &[&[&str]] = &[
        &["a", "xbegin"],
        &["b", "trapc"],
        &["ret"],
        &[],
        &["abort", "ret2"],
    ];
    assert_shape("before resolve", &cfg, blocks, &fallthrough);

    // The alternate path is wired to its label; the trap's destination is
    // the platform's, so it stays unresolved.
    let resolution = resolve_jump_edges(&mut cfg);
    assert_eq!(resolution.resolved, 1);
    let trapping = cfg.block_ids().nth(1).unwrap();
    assert_eq!(
        resolution.unresolved,
        [UnresolvedTransfer {
            source: trapping,
            target: None,
            role: UnresolvedRole::Exceptional,
        }]
    );
    let mut edges = fallthrough.to_vec();
    edges.push((0, 4, EdgeKind::ExceptionUnwind));
    assert_shape("after resolve", &cfg, blocks, &edges);
}

#[test]
fn resolve_wires_switch_targets_and_reports_computed_jumps_but_not_calls() {
    let mut cfg = CfgBuilder::build(vec![
        MockInst(
            FlowEffect::Flow(Flow::Switch {
                default: "d",
                cases: vec![((), "one"), ((), "d")],
            }),
            "dispatch",
        ),
        MockInst(FlowEffect::Label("one"), "one"),
        MockInst(FlowEffect::Flow(Flow::Indirect), "ijmp"),
        MockInst(FlowEffect::Label("d"), "d"),
        MockInst(
            FlowEffect::Flow(Flow::TailCall {
                target: "elsewhere",
            }),
            "tail",
        ),
    ])
    .unwrap();

    let resolution = resolve_jump_edges(&mut cfg);
    // The default and the second case share one edge.
    assert_eq!(resolution.resolved, 2);
    let computed = cfg.block_ids().nth(2).unwrap();
    assert_eq!(
        resolution.unresolved,
        [UnresolvedTransfer {
            source: computed,
            target: None,
            role: UnresolvedRole::Jump,
        }],
        "a tail call names a function, not a label"
    );
    assert_shape(
        "switch resolve",
        &cfg,
        &[&["dispatch"], &[], &["one", "ijmp"], &[], &["d", "tail"]],
        &[
            (0, 2, EdgeKind::SwitchCase),
            (0, 4, EdgeKind::SwitchCase),
            (1, 2, EdgeKind::Fallthrough),
            (3, 4, EdgeKind::Fallthrough),
        ],
    );
}
