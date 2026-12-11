//! Each rule of `Effect::compute`, on one Wren instruction each.

use cfglib::ir::rtl::{
    BitSlice, Bits, Control, InstructionBuilder, Place, Raise, RecordView, Selection, SpanAction,
    Statement, ValueRange, WriteTarget,
};
use cfglib::{
    Access, AccessMode, Addressing, CaptureBuilder, CapturedValue, Effect, Expr, ExprId, Exprs,
    MemoryAccessKind, MemoryAddress, MemoryAtomicity, Opaque, RaiseOrigin, Raised, StateTouch,
    Write, WriteKind,
};

use crate::effects::wren::{
    BASE, Eff, Fault, Op, Policy, Reg, Space, Undef, Wren, WrenEffects, bits, capture, constant,
    effect_of, keep, part, take, undefined, whole, write_plan, write_whole,
};

fn write(root: Reg, offset: u16, width: u16, kind: WriteKind) -> Write<Reg> {
    Write {
        place: part(root, offset, width),
        kind,
    }
}

#[test]
fn every_read_is_upward_exposed_and_one_root_is_listed_once() {
    let effect = effect_of(|b| {
        let low = b.read(Selection::Direct(part(Reg::A, 0, 16)));
        let high = b.read(Selection::Direct(part(Reg::A, 8, 24)));
        let other = b.read(Selection::Direct(part(Reg::B, 24, 8)));
        let again = b.read(Selection::Direct(part(Reg::B, 0, 8)));
        let sum = b.apply(&Op::Add, &[low, high], &[bits(16)]).first;
        let _ = (other, again);
        write_plan(b, Reg::A, &[take(0, 16, sum, 0), keep(16, 16)]);
        Control::Advance
    });
    assert_eq!(
        effect.reads,
        [part(Reg::A, 0, 32), part(Reg::B, 0, 8), part(Reg::B, 24, 8)]
    );
    assert_eq!(effect.writes, [write(Reg::A, 0, 16, WriteKind::Always)]);
    assert_eq!(effect.exit, Control::Advance);
    assert!(!effect.nondeterministic);
    assert_eq!(effect.memory, []);
    assert_eq!(effect.raises, []);
    assert!(effect.exprs.is_empty());
}

#[test]
fn a_select_of_the_old_bits_is_a_conditional_write() {
    let effect = effect_of(|b| {
        let guard = b.read(Selection::Direct(whole(Reg::Z)));
        let new = b.read(Selection::Direct(whole(Reg::B)));
        let old = b.read(Selection::Direct(whole(Reg::A)));
        let chosen = b.apply(&Op::Select, &[guard, new, old], &[bits(32)]).first;
        write_whole(b, Reg::A, chosen);
        Control::Advance
    });
    let [
        Write {
            place: written,
            kind: WriteKind::Conditional(guard),
        },
    ] = effect.writes[..]
    else {
        panic!("one conditional write of A: {:?}", effect.writes);
    };
    assert_eq!(written, whole(Reg::A));
    assert_eq!(
        effect.exprs.get(guard),
        Expr::Read(part(Reg::Z, 0, 1)),
        "the guard of the write is the guard of the select"
    );
    // The select reads the old value, so the conditional write keeps it live.
    assert_eq!(
        effect.reads,
        [part(Reg::A, 0, 32), part(Reg::B, 0, 32), part(Reg::Z, 0, 1)]
    );
}

#[test]
fn a_select_with_its_arms_in_the_other_order_is_conditional_too() {
    let effect = effect_of(|b| {
        let guard = b.read(Selection::Direct(whole(Reg::Z)));
        let old = b.read(Selection::Direct(part(Reg::A, 16, 16)));
        let new = constant(b, 7, 16);
        let chosen = b.apply(&Op::Mux, &[guard, old, new], &[bits(16)]).first;
        write_plan(b, Reg::A, &[keep(0, 16), take(16, 16, chosen, 0)]);
        Control::Advance
    });
    assert!(matches!(
        effect.writes[..],
        [Write {
            place: Place { root: Reg::A, .. },
            kind: WriteKind::Conditional(_),
        }]
    ));
    assert_eq!(effect.writes[0].place.slice, BitSlice::new(16, bits(16)));
}

#[test]
fn a_select_of_other_bits_is_an_unconditional_write() {
    let effect = effect_of(|b| {
        let guard = b.read(Selection::Direct(whole(Reg::Z)));
        let new = b.read(Selection::Direct(whole(Reg::B)));
        let other = b.read(Selection::Direct(whole(Reg::A)));
        let low = b.read(Selection::Direct(part(Reg::A, 0, 16)));
        let high = b.read(Selection::Direct(part(Reg::A, 16, 16)));
        let wide = b
            .apply(&Op::Select, &[guard, new, other], &[bits(32)])
            .first;
        let half = b.apply(&Op::Select, &[guard, low, high], &[bits(16)]).first;
        write_whole(b, Reg::B, wide);
        // The low half of A receives the high half of A when Z is zero: the
        // old bits of the select are not the bits that the span receives.
        write_plan(b, Reg::A, &[take(0, 16, half, 0), keep(16, 16)]);
        Control::Advance
    });
    assert_eq!(
        effect.writes,
        [
            write(Reg::B, 0, 32, WriteKind::Always),
            write(Reg::A, 0, 16, WriteKind::Always),
        ]
    );
}

#[test]
fn a_select_of_a_part_of_the_root_matches_the_span_offset() {
    let effect = effect_of(|b| {
        let guard = b.read(Selection::Direct(whole(Reg::Z)));
        let old = b.read(Selection::Direct(whole(Reg::A)));
        let new = b.read(Selection::Direct(whole(Reg::B)));
        let chosen = b.apply(&Op::Select, &[guard, new, old], &[bits(32)]).first;
        // The span at bit 8 takes the select from bit 8: these are the old
        // bits 8..16 of A when Z is zero.
        write_plan(
            b,
            Reg::A,
            &[keep(0, 8), take(8, 8, chosen, 8), keep(16, 16)],
        );
        Control::Advance
    });
    assert!(matches!(
        effect.writes[..],
        [Write {
            kind: WriteKind::Conditional(_),
            ..
        }]
    ));
    assert_eq!(effect.writes[0].place.slice, BitSlice::new(8, bits(8)));
}

#[test]
fn a_nondeterministic_span_is_an_undefined_write() {
    let effect = effect_of(|b| {
        let choice = b.nondet(Bits::BOOL, Undef::Flags);
        write_plan(b, Reg::Z, &[undefined(0, 1)]);
        write_whole(b, Reg::C, choice);
        Control::Advance
    });
    assert_eq!(
        effect.writes,
        [
            write(Reg::Z, 0, 1, WriteKind::Undefined),
            write(Reg::C, 0, 1, WriteKind::Undefined),
        ]
    );
    assert!(effect.nondeterministic);
    assert_eq!(effect.reads, []);
}

#[test]
fn a_kept_span_is_no_write_and_neighbor_spans_of_one_kind_merge() {
    let effect = effect_of(|b| {
        let value = b.read(Selection::Direct(whole(Reg::B)));
        let zero = constant(b, 0, 8);
        write_plan(
            b,
            Reg::A,
            &[
                take(0, 8, value, 0),
                take(8, 8, zero, 0),
                keep(16, 8),
                take(24, 4, value, 24),
                undefined(28, 4),
            ],
        );
        Control::Advance
    });
    assert_eq!(
        effect.writes,
        [
            write(Reg::A, 0, 16, WriteKind::Always),
            write(Reg::A, 24, 4, WriteKind::Always),
            write(Reg::A, 28, 4, WriteKind::Undefined),
        ]
    );
}

#[test]
fn an_indexed_access_touches_every_candidate() {
    let candidates = [whole(Reg::Slot(0)), whole(Reg::Slot(1))];
    let effect = effect_of(|b| {
        let index = b.read(Selection::Direct(whole(Reg::Z)));
        let key = b.read(Selection::Direct(whole(Reg::B)));
        let value = b.read(Selection::FiniteIndexed {
            index,
            candidates: &candidates,
        });
        let element = b.read(Selection::SparseIndexed {
            bank: Reg::Bank,
            key,
            slice: BitSlice::new(0, bits(16)),
        });
        b.write(
            WriteTarget::FiniteIndexed {
                index,
                candidates: &candidates,
                value: element,
            },
            Policy::Merge,
        );
        b.write(
            WriteTarget::SparseIndexed {
                bank: Reg::Bank,
                key,
                slice: BitSlice::new(16, bits(16)),
                value,
            },
            Policy::Zero,
        );
        Control::Advance
    });
    assert_eq!(
        effect.reads,
        [
            part(Reg::B, 0, 32),
            part(Reg::Z, 0, 1),
            part(Reg::Slot(0), 0, 16),
            part(Reg::Slot(1), 0, 16),
            part(Reg::Bank, 0, 16),
        ]
    );
    assert_eq!(
        effect.writes,
        [
            write(Reg::Slot(0), 0, 16, WriteKind::Indexed),
            write(Reg::Slot(1), 0, 16, WriteKind::Indexed),
            write(Reg::Bank, 16, 16, WriteKind::Indexed),
        ]
    );
}

#[test]
fn guarded_loads_and_stores_keep_their_guards_and_shapes() {
    let effect = effect_of(|b| {
        let guard = b.read(Selection::Direct(whole(Reg::Z)));
        let base = b.read(Selection::Direct(whole(Reg::A)));
        let four = constant(b, 4, 32);
        let address = b.apply(&Op::Add, &[base, four], &[bits(32)]).first;
        let loaded = b
            .effect(&Eff::LoadIf, &[guard, address], &[bits(16)], &[Fault::Page])
            .first;
        b.effect(&Eff::StoreIf, &[base, loaded, guard], &[], &[Fault::Page]);
        b.effect(&Eff::Store(Space::Stack), &[address, base], &[], &[]);
        b.effect(&Eff::AtomicAdd, &[base, four], &[bits(32)], &[]);
        Control::Advance
    });
    let guard = effect.memory[0].guard.expect("the load is guarded");
    let address = effect.memory[0].location.address;
    assert_eq!(effect.exprs.get(guard), Expr::Read(part(Reg::Z, 0, 1)));
    let Expr::Op {
        name: "add",
        args: &[base, four],
        result: 0,
        width,
    } = effect.exprs.get(address)
    else {
        panic!("the address is the sum: {:?}", effect.exprs.get(address));
    };
    assert_eq!(width, bits(32));
    assert_eq!(effect.exprs.get(base), Expr::Read(part(Reg::A, 0, 32)));
    assert!(matches!(
        effect.exprs.get(four),
        Expr::Const { words: &[4], .. }
    ));
    let access = |kind, atomicity, space, address, bytes, guard| Access {
        mode: AccessMode { kind, atomicity },
        location: MemoryAddress {
            space,
            address,
            addressing: Addressing::ADDRESS,
        },
        bytes: Some(bytes),
        guard,
    };
    assert_eq!(
        effect.memory,
        [
            access(
                MemoryAccessKind::Read,
                MemoryAtomicity::NonAtomic,
                Space::Data,
                address,
                2,
                Some(guard)
            ),
            access(
                MemoryAccessKind::Write,
                MemoryAtomicity::NonAtomic,
                Space::Data,
                base,
                2,
                Some(guard)
            ),
            access(
                MemoryAccessKind::Write,
                MemoryAtomicity::NonAtomic,
                Space::Stack,
                address,
                4,
                None
            ),
            access(
                MemoryAccessKind::ReadModifyWrite,
                MemoryAtomicity::Atomic,
                Space::Data,
                base,
                4,
                None
            ),
        ]
    );
    // The environment raises the page faults of the load and of the store,
    // the effects at positions 0 and 1.
    let environment = |position| Raised {
        outcome: Fault::Page,
        guard: Some(guard),
        origin: RaiseOrigin::Environment { effect: position },
    };
    assert_eq!(effect.raises, [environment(0), environment(1)]);
}

#[test]
fn a_raise_keeps_its_guard_and_its_bindings_are_not_writes() {
    let effect = effect_of(|b| {
        let divisor = b.read(Selection::Direct(whole(Reg::B)));
        let zero = constant(b, 0, 32);
        let is_zero = b.apply(&Op::Eq, &[divisor, zero], &[Bits::BOOL]).first;
        let flag = constant(b, 1, 1);
        b.raise(Raise {
            outcome: Fault::Divide,
            guard: Some(is_zero),
            payload: &[divisor],
            binds: &[(Reg::C, flag)],
        });
        let dividend = b.read(Selection::Direct(whole(Reg::A)));
        let results = b.apply(&Op::DivMod, &[dividend, divisor], &[bits(32), bits(32)]);
        write_whole(b, Reg::A, results.first);
        write_whole(b, Reg::B, results.get(1).expect("two results"));
        Control::Advance
    });
    let [
        Raised {
            outcome: Fault::Divide,
            guard: Some(guard),
            origin: RaiseOrigin::Raise,
        },
    ] = effect.raises[..]
    else {
        panic!("one guarded raise: {:?}", effect.raises);
    };
    assert!(matches!(
        effect.exprs.get(guard),
        Expr::Op { name: "eq", .. }
    ));
    assert_eq!(
        effect.writes,
        [
            write(Reg::A, 0, 32, WriteKind::Always),
            write(Reg::B, 0, 32, WriteKind::Always),
        ]
    );
}

#[test]
fn an_unconditional_raise_terminates() {
    let effect = effect_of(|b| {
        b.raise(Raise {
            outcome: Fault::Divide,
            guard: None,
            payload: &[],
            binds: &[],
        });
        Control::Terminating
    });
    assert_eq!(
        effect.raises,
        [Raised {
            outcome: Fault::Divide,
            guard: None,
            origin: RaiseOrigin::Raise,
        }]
    );
    assert_eq!(effect.exit, Control::Terminating);
}

#[test]
fn each_control_boundary_gives_its_exit() {
    let exit = |control: fn(cfglib::CapturedValue) -> Control<cfglib::CapturedValue>| {
        effect_of(|b| {
            let target = b.read(Selection::Direct(whole(Reg::A)));
            control(target)
        })
        .exit
    };
    assert_eq!(exit(|_| Control::Advance), Control::Advance);
    assert_eq!(
        exit(|target| Control::Jump { target }),
        Control::Jump { target: () }
    );
    assert_eq!(
        exit(|target| Control::Call { target }),
        Control::Call { target: () }
    );
    assert_eq!(
        exit(|target| Control::Return { target }),
        Control::Return { target: () }
    );
    assert_eq!(
        exit(|scrutinee| Control::Dispatch { scrutinee }),
        Control::Dispatch { scrutinee: () }
    );
    assert_eq!(
        exit(|taken| Control::Branch {
            condition: taken,
            taken,
            not_taken: None
        }),
        Control::Branch {
            condition: (),
            taken: (),
            not_taken: None
        }
    );
    assert_eq!(
        exit(|taken| Control::Branch {
            condition: taken,
            taken,
            not_taken: Some(taken)
        }),
        Control::Branch {
            condition: (),
            taken: (),
            not_taken: Some(())
        }
    );
    assert_eq!(exit(|_| Control::Terminating), Control::Terminating);
}

#[test]
fn a_call_lists_its_reads_and_writes_and_follows_no_callee() {
    let effect = effect_of(|b| {
        let target = b.read(Selection::Direct(whole(Reg::A)));
        let stack = b.read(Selection::Direct(whole(Reg::B)));
        let four = constant(b, 4, 32);
        let below = b.apply(&Op::Sub, &[stack, four], &[bits(32)]).first;
        b.effect(
            &Eff::Store(Space::Stack),
            &[below, target],
            &[],
            &[Fault::Page],
        );
        write_whole(b, Reg::B, below);
        Control::Call { target }
    });
    assert_eq!(effect.exit, Control::Call { target: () });
    assert_eq!(effect.reads, [part(Reg::A, 0, 32), part(Reg::B, 0, 32)]);
    assert_eq!(effect.writes, [write(Reg::B, 0, 32, WriteKind::Always)]);
    assert_eq!(effect.memory.len(), 1);
}

#[test]
fn intrinsics_report_the_state_they_can_change() {
    let quiet = effect_of(|b| {
        b.effect(&Eff::Fence, &[], &[], &[]);
        Control::Advance
    });
    assert_eq!(quiet.intrinsic_state, StateTouch::Preserved);

    let loud = effect_of(|b| {
        b.effect(&Eff::Fence, &[], &[], &[]);
        b.effect(&Eff::Opaque, &[], &[], &[Fault::Page]);
        Control::Advance
    });
    assert_eq!(loud.intrinsic_state, StateTouch::Unrestricted);
    assert_eq!(
        loud.raises,
        [Raised {
            outcome: Fault::Page,
            guard: None,
            origin: RaiseOrigin::Environment { effect: 1 },
        }]
    );
}

/// An intrinsic that declares an access keeps the state that it can change:
/// a gather of lane addresses and a sample through a resource are reads of
/// an unstated size, and the sample still changes anything.
#[test]
fn an_intrinsic_access_keeps_its_addressing_and_its_state() {
    let read = |address, addressing| Access {
        mode: AccessMode {
            kind: MemoryAccessKind::Read,
            atomicity: MemoryAtomicity::NonAtomic,
        },
        location: MemoryAddress {
            space: Space::Data,
            address,
            addressing,
        },
        bytes: None,
        guard: None,
    };
    let gather = effect_of(|b| {
        let lanes = b.read(Selection::Direct(whole(Reg::Bank)));
        b.effect(&Eff::Gather, &[lanes], &[bits(64)], &[]);
        Control::Advance
    });
    let lanes = gather.memory[0].location.address;
    assert_eq!(gather.exprs.get(lanes), Expr::Read(whole(Reg::Bank)));
    assert_eq!(
        gather.memory,
        [read(lanes, Addressing::Operand { lanes: 2 })]
    );
    assert_eq!(gather.intrinsic_state, StateTouch::Preserved);

    let sample = effect_of(|b| {
        let resource = b.read(Selection::Direct(whole(Reg::A)));
        b.effect(&Eff::Sample, &[resource], &[bits(32)], &[]);
        Control::Advance
    });
    let resource = sample.memory[0].location.address;
    assert_eq!(sample.memory, [read(resource, Addressing::Resource)]);
    assert_eq!(sample.intrinsic_state, StateTouch::Unrestricted);
}

/// Whether expression `id` depends on a result of the effect at `position`.
fn depends_on_effect(exprs: &Exprs<Reg>, id: ExprId, position: u32) -> bool {
    match exprs.get(id) {
        Expr::Opaque {
            origin: Opaque::Effect { ordinal, .. },
            ..
        } => ordinal == position,
        Expr::Op { args, .. } => args
            .iter()
            .any(|&arg| depends_on_effect(exprs, arg, position)),
        Expr::Read(_) | Expr::Const { .. } | Expr::Opaque { .. } => false,
    }
}

/// A consumer whose dialect runs a check at the start of each instruction
/// finds the raises of the check by the position of the check effect: the
/// outcomes that the effect declares, and the raises whose guards depend on
/// a result of the effect.
#[test]
fn a_reader_finds_the_raises_of_one_effect_by_its_position() {
    let effect = effect_of(|b| {
        let pending = b.read(Selection::Direct(whole(Reg::Check)));
        let fault = b
            .effect(
                &Eff::InstructionCheck,
                &[pending],
                &[Bits::BOOL],
                &[Fault::Check],
            )
            .first;
        let not = b.apply(&Op::Not, &[fault], &[Bits::BOOL]).first;
        let again = b.apply(&Op::Not, &[not], &[Bits::BOOL]).first;
        b.raise(Raise {
            outcome: Fault::Check,
            guard: Some(again),
            payload: &[],
            binds: &[],
        });
        let flag = b.read(Selection::Direct(whole(Reg::Z)));
        b.raise(Raise {
            outcome: Fault::Divide,
            guard: Some(flag),
            payload: &[],
            binds: &[],
        });
        let zero = constant(b, 0, 1);
        write_whole(b, Reg::Check, zero);
        Control::Advance
    });
    assert_eq!(effect.intrinsic_state, StateTouch::Preserved);
    let check = 0;
    let from_check = |raised: &Raised<Fault>| match raised.origin {
        RaiseOrigin::Environment { effect: position } => position == check,
        RaiseOrigin::Raise => raised
            .guard
            .is_some_and(|guard| depends_on_effect(&effect.exprs, guard, check)),
    };
    let checks: Vec<bool> = effect.raises.iter().map(from_check).collect();
    assert_eq!(checks, [true, true, false]);
    assert_eq!(
        effect.raises[0],
        Raised {
            outcome: Fault::Check,
            guard: None,
            origin: RaiseOrigin::Environment { effect: check },
        }
    );
}

/// The reads that feed only writes of check roots, and the raises whose
/// guards read only check roots, are check traffic, in lists of their own. A
/// read that reaches nothing is not check traffic, and a choice that only the
/// check traffic uses makes no nondeterministic effect.
#[test]
fn check_traffic_is_listed_apart() {
    let effect = effect_of(|b| {
        let pending = b.read(Selection::Direct(whole(Reg::Check)));
        let zero = constant(b, 0, 1);
        let fired = b.apply(&Op::Eq, &[pending, zero], &[Bits::BOOL]).first;
        let fire = b.apply(&Op::Not, &[fired], &[Bits::BOOL]).first;
        let chosen = b.nondet(Bits::BOOL, Undef::Flags);
        let taken = b.apply(&Op::And, &[fire, chosen], &[Bits::BOOL]).first;
        b.raise(Raise {
            outcome: Fault::Check,
            guard: Some(taken),
            payload: &[],
            binds: &[],
        });
        let request = b.read(Selection::Direct(whole(Reg::Z)));
        write_whole(b, Reg::Check, request);
        b.read(Selection::Direct(whole(Reg::C)));
        let value = b.read(Selection::Direct(whole(Reg::B)));
        write_whole(b, Reg::A, value);
        Control::Advance
    });
    assert_eq!(effect.reads, [whole(Reg::B), whole(Reg::C)]);
    assert_eq!(effect.check_reads, [whole(Reg::Z), whole(Reg::Check)]);
    assert_eq!(effect.raises, []);
    assert!(!effect.nondeterministic);
    let [
        Raised {
            outcome: Fault::Check,
            guard: Some(_),
            origin: RaiseOrigin::Raise,
        },
    ] = effect.check_raises[..]
    else {
        panic!("one check raise: {:?}", effect.check_raises);
    };
}

#[test]
fn a_value_that_two_rules_need_has_one_expression() {
    let effect = effect_of(|b| {
        let base = b.read(Selection::Direct(whole(Reg::A)));
        let flag = b.read(Selection::Direct(whole(Reg::Z)));
        let old = b.read(Selection::Direct(whole(Reg::B)));
        let chosen = b.apply(&Op::Select, &[flag, base, old], &[bits(32)]).first;
        b.effect(&Eff::Load(Space::Data), &[base], &[bits(8)], &[]);
        b.effect(&Eff::StoreIf, &[base, base, flag], &[], &[]);
        write_whole(b, Reg::B, chosen);
        Control::Advance
    });
    // The address A, the guard Z: one expression each, in the order of need.
    assert_eq!(effect.exprs.expr_count(), 2);
    assert_eq!(
        effect.memory[0].location.address,
        effect.memory[1].location.address
    );
    assert_eq!(
        effect.writes[0].kind,
        WriteKind::Conditional(effect.memory[1].guard.unwrap())
    );
}

/// Emits a conditional load, a select of the old value, an indexed read,
/// a raise on a choice, and a branch.
fn emit_mixed(
    b: &mut CaptureBuilder<'_, Wren>,
    candidates: &[Place<Reg>; 2],
) -> Control<CapturedValue> {
    let flag = b.read(Selection::Direct(whole(Reg::Z)));
    let base = b.read(Selection::Direct(whole(Reg::A)));
    let old = b.read(Selection::Direct(whole(Reg::B)));
    let slot = b.read(Selection::FiniteIndexed {
        index: flag,
        candidates,
    });
    let four = constant(b, 4, 32);
    let address = b.apply(&Op::Add, &[base, four], &[bits(32)]).first;
    let loaded = b
        .effect(&Eff::LoadIf, &[flag, address], &[bits(32)], &[Fault::Page])
        .first;
    let chosen = b
        .apply(&Op::Select, &[flag, loaded, old], &[bits(32)])
        .first;
    let undef = b.nondet(Bits::BOOL, Undef::Flags);
    b.raise(Raise {
        outcome: Fault::Divide,
        guard: Some(undef),
        payload: &[slot],
        binds: &[],
    });
    write_whole(b, Reg::B, chosen);
    write_plan(b, Reg::A, &[take(0, 16, address, 0), undefined(16, 16)]);
    Control::Branch {
        condition: flag,
        taken: address,
        not_taken: None,
    }
}

/// One record as plain data, with value handles from 1000.
struct Plain<'a> {
    statements: Vec<Statement<'a, Wren, usize>>,
    control: Control<usize>,
}

impl RecordView<Wren> for Plain<'_> {
    type Value = usize;

    fn statements(&self) -> impl ExactSizeIterator<Item = Statement<'_, Wren, usize>> + '_ {
        self.statements.iter().cloned()
    }

    fn control(&self) -> Control<usize> {
        self.control
    }

    fn width(&self, value: usize) -> Bits {
        match value - 1000 {
            0 | 8 => Bits::BOOL,
            3 => bits(16),
            _ => bits(32),
        }
    }
}

/// The statements of one instruction, written as plain data with value
/// handles from 1000, and the same instruction emitted into a capture.
#[test]
fn a_capture_and_the_same_statements_from_another_source_give_one_effect() {
    let candidates = [whole(Reg::Slot(2)), whole(Reg::Slot(3))];
    let captured = capture(|b| emit_mixed(b, &candidates));

    let v = |index: usize| 1000 + index;
    let four = [4_u64];
    let add_args = [v(1), v(4)];
    let load_args = [v(0), v(5)];
    let page = [Fault::Page];
    let select_args = [v(0), v(6), v(2)];
    let payload = [v(3)];
    let b_plan = [take(0, 32, v(7), 0)];
    let a_plan: [SpanAction<Wren, usize>; 2] = [take(0, 16, v(5), 0), undefined(16, 16)];
    let statements = vec![
        Statement::Read {
            result: v(0),
            source: Selection::Direct(whole(Reg::Z)),
        },
        Statement::Read {
            result: v(1),
            source: Selection::Direct(whole(Reg::A)),
        },
        Statement::Read {
            result: v(2),
            source: Selection::Direct(whole(Reg::B)),
        },
        Statement::Read {
            result: v(3),
            source: Selection::FiniteIndexed {
                index: v(0),
                candidates: &candidates,
            },
        },
        Statement::Constant {
            result: v(4),
            words: &four,
            width: bits(32),
        },
        Statement::Apply {
            results: ValueRange::new(v(5), 1),
            operator: &Op::Add,
            args: &add_args,
        },
        Statement::Effect {
            results: ValueRange::new(v(6), 1),
            operation: &Eff::LoadIf,
            args: &load_args,
            outcomes: &page,
        },
        Statement::Apply {
            results: ValueRange::new(v(7), 1),
            operator: &Op::Select,
            args: &select_args,
        },
        Statement::Nondet {
            result: v(8),
            width: Bits::BOOL,
            domain: Undef::Flags,
        },
        Statement::Raise(Raise {
            outcome: Fault::Divide,
            guard: Some(v(8)),
            payload: &payload,
            binds: &[],
        }),
        Statement::Write {
            target: WriteTarget::Root {
                root: Reg::B,
                plan: &b_plan,
            },
            policy: Policy::Merge,
        },
        Statement::Write {
            target: WriteTarget::Root {
                root: Reg::A,
                plan: &a_plan,
            },
            policy: Policy::Merge,
        },
    ];
    let plain = Plain {
        statements,
        control: Control::Branch {
            condition: v(0),
            taken: v(5),
            not_taken: None,
        },
    };

    assert_eq!(
        Effect::compute(&WrenEffects, &plain),
        Effect::compute(&WrenEffects, &captured)
    );
}

#[test]
fn the_mixed_instruction_has_a_conditional_an_assigned_and_an_undefined_write() {
    let candidates = [whole(Reg::Slot(2)), whole(Reg::Slot(3))];
    let effect = effect_of(|b| emit_mixed(b, &candidates));
    let flag = effect.raises[0].guard.expect("the load is guarded by Z");
    assert_eq!(
        effect.writes,
        [
            write(Reg::B, 0, 32, WriteKind::Conditional(flag)),
            write(Reg::A, 0, 16, WriteKind::Always),
            write(Reg::A, 16, 16, WriteKind::Undefined),
        ]
    );
    assert!(effect.nondeterministic);
    assert_eq!(
        effect.exit,
        Control::Branch {
            condition: (),
            taken: (),
            not_taken: None
        }
    );
}

#[test]
fn a_record_with_no_statement_has_an_empty_effect() {
    let effect = effect_of(|_| Control::Advance);
    assert!(effect.reads.is_empty() && effect.writes.is_empty());
    assert_eq!(effect.exit, Control::Advance);
    assert_eq!(effect.intrinsic_state, StateTouch::Preserved);
}

/// The summary keeps an operator without operands as an operator. A reader
/// that knows its value, here where it placed the module, rewrites the arena
/// in order, so every expression keeps its identity.
#[test]
fn a_reader_substitutes_the_value_of_an_operator_without_operands() {
    let effect = effect_of(|b| {
        let base = b.apply(&Op::Base, &[], &[bits(32)]).first;
        b.effect(&Eff::Load(Space::Data), &[base], &[bits(8)], &[]);
        Control::Advance
    });
    let address = effect.memory[0].location.address;
    assert_eq!(
        effect.exprs.get(address),
        Expr::Op {
            name: "base",
            args: &[],
            result: 0,
            width: bits(32)
        }
    );

    let mut placed = Exprs::new();
    for id in effect.exprs.ids() {
        let rewritten = match effect.exprs.get(id) {
            Expr::Op {
                name: "base",
                args: &[],
                width,
                ..
            } => placed.constant(&[BASE], width),
            Expr::Op {
                name,
                args,
                result,
                width,
            } => placed.op(name, args, result, width),
            Expr::Read(place) => placed.read(place),
            Expr::Const { words, width } => placed.constant(words, width),
            Expr::Opaque { origin, width } => placed.opaque(origin, width),
        };
        assert_eq!(rewritten, id);
    }
    assert_eq!(
        placed.get(address),
        Expr::Const {
            words: &[BASE],
            width: bits(32)
        }
    );
}
