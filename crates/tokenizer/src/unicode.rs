//! The character classes of the pre-tokenizers.
//!
//! They are llama.cpp's, from the same table. `char::is_alphabetic` and
//! `char::is_numeric` are other sets, and the standard library's Unicode
//! version changes with the toolchain.

use crate::unicode_data::RANGES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// `\p{L}`
    Letter,
    /// `\p{N}`
    Number,
    /// `\p{M}`
    Mark,
    /// `\s`
    Space,
    /// Everything else, with the unassigned code points.
    Other,
}

pub(crate) fn class(c: char) -> Class {
    match c {
        'a'..='z' | 'A'..='Z' => Class::Letter,
        ' ' => Class::Space,
        '0'..='9' => Class::Number,
        _ => {
            let after = RANGES.partition_point(|&(start, _)| start <= u32::from(c));
            // The first range starts at 0, so there is always one before.
            let range = after.checked_sub(1).and_then(|last| RANGES.get(last));
            range.map_or(Class::Other, |&(_, class)| class)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_general_categories_and_whitespace() {
        for (chars, want) in [
            ("aZåßŉªǅʰ日ñ\u{10400}\u{323af}", Class::Letter),
            ("09²½Ⅷ٣𝟗〇", Class::Number),
            ("\u{301}\u{93f}\u{20dd}\u{e0100}", Class::Mark),
            (
                "\t\n\u{b}\u{c}\r \u{85}\u{a0}\u{1680}\u{2028}\u{202f}\u{3000}",
                Class::Space,
            ),
            (
                "\0'_$€\u{ad}\u{200b}\u{200d}\u{feff}😀\u{e000}",
                Class::Other,
            ),
            // Unassigned in Unicode 15.1, the first a letter since 16.0.
            ("\u{1c89}\u{378}\u{3ffff}\u{10ffff}", Class::Other),
        ] {
            for c in chars.chars() {
                assert_eq!(class(c), want, "U+{:04X}", u32::from(c));
            }
        }
    }

    #[test]
    fn the_ascii_shortcut_agrees_with_the_table() {
        for c in '\0'..='\u{7f}' {
            let after = RANGES.partition_point(|&(start, _)| start <= u32::from(c));
            assert_eq!(class(c), RANGES[after - 1].1, "{c:?}");
        }
    }

    #[test]
    fn the_table_starts_at_zero_and_ascends() {
        assert_eq!(RANGES[0].0, 0);
        assert!(RANGES.is_sorted_by(|a, b| a.0 < b.0 && a.1 != b.1));
    }
}
