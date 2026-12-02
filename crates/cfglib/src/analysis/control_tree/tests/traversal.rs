//! Node handles, instruction positions, spans, and pseudocode headers.

extern crate alloc;
use alloc::vec::Vec;

use super::pseudocode;
use crate::ProgramPoint;
use crate::block::BlockId;
use crate::cfg::Cfg;
use crate::edge::EdgeKind;
use crate::flow::{Flow, FlowEffect};
use crate::test_util::{MockInst, ff};
use crate::{ControlNode, ControlNodeId, ControlTree};

/// `entry; if c { a } else { b }; loop-free merge`.
fn diamond() -> Cfg<MockInst> {
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let then_arm = cfg.new_block();
    let else_arm = cfg.new_block();
    let merge = cfg.new_block();
    cfg.block_mut(cfg.entry()).push(ff("prefix"));
    cfg.block_mut(cfg.entry()).push(ff("test"));
    cfg.block_mut(then_arm).push(ff("then"));
    cfg.block_mut(else_arm).push(ff("else"));
    cfg.block_mut(merge)
        .push(MockInst(FlowEffect::Flow(Flow::Return), "merge"));
    cfg.add_edge(cfg.entry(), then_arm, EdgeKind::ConditionalTrue);
    cfg.add_edge(cfg.entry(), else_arm, EdgeKind::ConditionalFalse);
    cfg.add_edge(then_arm, merge, EdgeKind::Fallthrough);
    cfg.add_edge(else_arm, merge, EdgeKind::Fallthrough);
    cfg
}

#[test]
fn children_have_lower_handles_than_their_parent() {
    let cfg = diamond();
    let tree = ControlTree::compute(&cfg);
    assert_eq!(tree.root().index(), tree.node_count() - 1);
    for id in tree.node_ids() {
        for body in tree.child_bodies(id) {
            for &child in tree.body(body) {
                assert!(child < id, "{child} should precede {id}");
            }
        }
    }
    assert_eq!(tree.node_ids().len(), tree.node_count());
}

#[test]
fn a_branch_header_shows_its_test_and_stays_bare_when_the_test_has_no_text() {
    let cfg = diamond();
    let tree = ControlTree::compute(&cfg);
    let silent = tree
        .to_pseudocode(|sink, point| {
            let text = cfg.block(point.block).instructions()[point.inst_idx].1;
            if text == "test" {
                Ok(())
            } else {
                sink.write_str(text)
            }
        })
        .expect("writing to a String cannot fail");
    assert_eq!(
        silent,
        "prefix\nif {\n    then\n} else {\n    else\n}\nmerge\n"
    );
}

#[test]
fn a_switch_header_shows_the_dispatch_instruction() {
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let case_a = cfg.new_block();
    let default_arm = cfg.new_block();
    let merge = cfg.new_block();
    cfg.block_mut(cfg.entry()).push(ff("load k"));
    cfg.block_mut(cfg.entry()).push(ff("dispatch k"));
    cfg.block_mut(case_a).push(ff("a"));
    cfg.block_mut(default_arm).push(ff("d"));
    cfg.block_mut(merge)
        .push(MockInst(FlowEffect::Flow(Flow::Return), "after"));
    cfg.add_edge(cfg.entry(), case_a, EdgeKind::SwitchCase);
    cfg.add_edge(cfg.entry(), default_arm, EdgeKind::Fallthrough);
    cfg.add_edge(case_a, merge, EdgeKind::Fallthrough);
    cfg.add_edge(default_arm, merge, EdgeKind::Fallthrough);

    let tree = ControlTree::compute(&cfg);
    assert_eq!(
        pseudocode(&cfg, &tree),
        "load k\nswitch (dispatch k) {\n    case {\n        a\n    }\n    default {\n        d\n    }\n}\nafter\n"
    );
}

#[test]
fn for_each_instruction_reports_positions() {
    let cfg = diamond();
    let tree = ControlTree::compute(&cfg);
    let mut points: Vec<ProgramPoint> = Vec::new();
    tree.for_each_instruction(&cfg, |point, inst: &MockInst| {
        assert_eq!(
            cfg.block(point.block).instructions()[point.inst_idx].1,
            inst.1
        );
        points.push(point);
    });
    let blocks: Vec<BlockId> = points.iter().map(|point| point.block).collect();
    assert_eq!(blocks[0], cfg.entry());
    assert_eq!(blocks[1], cfg.entry());
    assert_eq!(points[0].inst_idx, 0);
    assert_eq!(points[1].inst_idx, 1);
    assert_eq!(points.len(), 5);
}

#[test]
fn pseudocode_names_labels_and_gotos_by_block() {
    // A loop with two entries: the entry branches into `a` and into `b`,
    // and each leads to the other, so the second entry stays a labeled goto.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let a = cfg.new_block();
    let b = cfg.new_block();
    let exit = cfg.new_block();
    cfg.block_mut(cfg.entry()).push(ff("entry"));
    cfg.block_mut(a).push(ff("a"));
    cfg.block_mut(b).push(ff("b"));
    cfg.block_mut(exit).push(ff("exit"));
    cfg.add_edge(cfg.entry(), a, EdgeKind::ConditionalTrue);
    cfg.add_edge(cfg.entry(), b, EdgeKind::ConditionalFalse);
    cfg.add_edge(a, b, EdgeKind::Jump);
    cfg.add_edge(b, a, EdgeKind::ConditionalTrue);
    cfg.add_edge(b, exit, EdgeKind::ConditionalFalse);

    let tree = ControlTree::compute(&cfg);
    let text = pseudocode(&cfg, &tree);
    let [goto] = tree.report().gotos[..] else {
        panic!("one goto: {text}");
    };
    let target = goto.target;
    assert!(text.contains(&alloc::format!("goto .{target};")), "{text}");
    assert!(text.contains(&alloc::format!(".{target}:\n")), "{text}");
}

#[test]
fn a_failing_instruction_printer_fails_the_rendering() {
    let cfg = diamond();
    let tree = ControlTree::compute(&cfg);
    let result = tree.to_pseudocode(|_, _| Err(core::fmt::Error));
    assert!(result.is_err());
}

#[test]
fn a_span_names_a_run_of_one_blocks_instructions() {
    let cfg = diamond();
    let tree = ControlTree::compute(&cfg);
    let condition = tree
        .preorder()
        .find_map(|id| match *tree.node(id) {
            ControlNode::IfThenElse { condition, .. } => Some(condition),
            _ => None,
        })
        .expect("the diamond has a branch");
    assert_eq!(condition.block(), cfg.entry());
    assert_eq!((condition.start(), condition.end()), (0, 2));
    assert_eq!(condition.range(), 0..2);
    assert_eq!(condition.len(), 2);
    assert!(!condition.is_empty());
    let names: Vec<&str> = condition
        .instructions(&cfg)
        .iter()
        .map(|inst| inst.1)
        .collect();
    assert_eq!(names, ["prefix", "test"]);
    let points: Vec<ProgramPoint> = condition.points().collect();
    assert_eq!(
        points,
        [
            ProgramPoint {
                block: cfg.entry(),
                inst_idx: 0
            },
            ProgramPoint {
                block: cfg.entry(),
                inst_idx: 1
            }
        ]
    );
}

#[test]
fn node_handles_are_dense_identities() {
    use crate::DenseId;

    let id = ControlNodeId::from_index(3);
    assert_eq!(id.index(), 3);
    assert_eq!(<ControlNodeId as DenseId>::from_index(3), id);
    assert_eq!(<ControlNodeId as DenseId>::index(id), 3);
    assert_eq!(ControlNodeId::from_raw(3), id);
    assert_eq!(alloc::format!("{id}"), "node3");
}
