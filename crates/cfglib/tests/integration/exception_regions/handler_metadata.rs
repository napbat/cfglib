//! Consumer-owned handler data: the side table that keeps catch types and
//! filter predicates beside the CFG, keyed by handler identity.

use cfglib::{
    ControlNode, ControlTree, EdgeKind, HandlerKind, HandlerMetadata, HandlerRef, RegionId,
};

use crate::exception_regions::shapes::{Stmt, block_of, catch, protect};

fn key(region: u32, index: usize) -> HandlerRef {
    HandlerRef::new(RegionId::from_raw(region), index)
}

#[test]
fn iteration_is_in_handler_order_whatever_the_order_of_insertion() {
    let mut filters = HandlerMetadata::new();
    for (region, index, filter) in [
        (1, 0, "g"),
        (0, 2, "c"),
        (0, 0, "a"),
        (1, 3, "h"),
        (0, 1, "b"),
    ] {
        filters.set(key(region, index), filter);
    }

    let in_order: Vec<(HandlerRef, &str)> = filters
        .iter()
        .map(|(handler, filter)| (handler, *filter))
        .collect();

    assert_eq!(
        in_order,
        [
            (key(0, 0), "a"),
            (key(0, 1), "b"),
            (key(0, 2), "c"),
            (key(1, 0), "g"),
            (key(1, 3), "h"),
        ]
    );
}

#[test]
fn a_consumer_reads_a_catch_type_back_through_the_tree_by_handler_identity() {
    // try { risky() } catch (IOException e) { .. } catch (ArgumentException e) { .. }
    let mut cfg = cfglib::Cfg::<Stmt>::new();
    let entry = cfg.entry();
    cfg.block_mut(entry).push(Stmt::text("risky()"));
    let io = block_of(&mut cfg, &["on_io(e)"]);
    let argument = block_of(&mut cfg, &["on_argument(e)"]);
    let after = block_of(&mut cfg, &["return"]);
    cfg.add_edge(entry, after, EdgeKind::Fallthrough);
    cfg.add_edge(entry, io, EdgeKind::ExceptionHandler);
    cfg.add_edge(entry, argument, EdgeKind::ExceptionHandler);
    cfg.add_edge(io, after, EdgeKind::Fallthrough);
    cfg.add_edge(argument, after, EdgeKind::Fallthrough);
    let region = protect(&mut cfg, &[entry], vec![catch(io), catch(argument)]);
    let mut types = HandlerMetadata::new();
    types.set_all(region, [(0, "IOException"), (1, "ArgumentException")]);

    let tree = ControlTree::compute(&cfg);

    let handlers = tree
        .preorder()
        .find_map(|id| match *tree.node(id) {
            ControlNode::TryCatch { handlers, .. } => Some(handlers),
            _ => None,
        })
        .expect("the region is a try/catch");
    let caught: Vec<(&str, &str)> = tree
        .handlers(handlers)
        .iter()
        .map(|arm| {
            assert_eq!(arm.kind, HandlerKind::Catch);
            let ty = *types.metadata(arm.handler).expect("every arm is typed");
            let first = cfg.block(arm.entry).instructions()[0].as_str();
            (ty, first)
        })
        .collect();
    assert_eq!(
        caught,
        [
            ("IOException", "on_io(e)"),
            ("ArgumentException", "on_argument(e)")
        ]
    );
}
