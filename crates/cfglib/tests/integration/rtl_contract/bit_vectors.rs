//! `Bits`, `BitSlice`, and `Place`: the value type of every RTL record.

use cfglib::ir::rtl::{BitSlice, Bits, Dialect, Place};

use crate::rtl_contract::bits;
use crate::rtl_contract::kestrel::{Kestrel, Reg};
use crate::rtl_contract::tessera::{Slot, Tessera};

#[test]
fn bits_accept_exactly_the_widths_one_through_the_maximum() {
    assert_eq!(Bits::MAX_WIDTH, 8192);
    assert_eq!(Bits::new(0), None);
    assert_eq!(Bits::new(1), Some(Bits::BOOL));
    assert!(Bits::new(8192).is_some());
    assert_eq!(Bits::new(8193), None);
    assert_eq!(Bits::new(u16::MAX), None);
    for width in 0..=u16::MAX {
        let made = Bits::new(width);
        assert_eq!(made.is_some(), (1..=8192).contains(&width), "width {width}");
        if let Some(made) = made {
            assert_eq!(made.width(), width);
        }
    }
}

#[test]
fn words_hold_the_width_with_less_than_one_word_to_spare() {
    for width in 1..=Bits::MAX_WIDTH {
        let words = bits(width).words();
        let width = usize::from(width);
        assert!(words * 64 >= width, "{words} words hold {width} bits");
        assert!(
            (words - 1) * 64 < width,
            "{words} words are too many for {width} bits"
        );
    }
}

#[test]
fn bits_display_names_their_width() {
    assert!(bits(130).to_string().contains("130"));
}

#[test]
fn a_slice_ends_at_the_bit_after_its_last_bit_even_past_sixteen_bits() {
    assert_eq!(BitSlice::new(0, bits(8)).end(), 8);
    assert_eq!(BitSlice::new(24, bits(8)).end(), 32);
    // The offset and the width each fit in sixteen bits, the sum does not.
    assert_eq!(BitSlice::new(u16::MAX, bits(8192)).end(), 65_535 + 8_192);
}

#[test]
fn the_whole_place_of_every_root_covers_its_width_in_both_dialects() {
    for root in Reg::ALL {
        let place = Place::whole::<Kestrel>(root);
        assert_eq!(place.root, root);
        assert_eq!(place.slice, BitSlice::whole(Kestrel::root_width(root)));
    }
    for id in 0..10 {
        let root = Slot::of(id);
        let place = Place::whole::<Tessera>(root);
        assert_eq!(place.root, root);
        assert_eq!(place.slice.offset, 0);
        assert_eq!(place.slice.width, Tessera::root_width(root));
    }
    assert_eq!(Place::whole::<Kestrel>(Reg::Wide).slice.width.words(), 3);
    assert_eq!(Place::whole::<Tessera>(Slot::of(8)).slice.width.words(), 4);
}
