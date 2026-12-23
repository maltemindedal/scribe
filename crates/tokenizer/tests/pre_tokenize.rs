//! What each rule of each pre-tokenizer does, with the pieces written by hand.
//! `oracle.rs` compares many more texts with the regular expressions.

use tokenizer::PreTokenizer::{self, Gpt2, Llama3, Qwen2, Qwen35, Smollm};
use tokenizer::pre_tokenize;

const ALL: [PreTokenizer; 5] = [Qwen2, Qwen35, Llama3, Smollm, Gpt2];
/// The three with rules for line breaks and contractions in any case.
const LINE_BREAKING: [PreTokenizer; 3] = [Qwen2, Qwen35, Llama3];
/// The two with GPT-2's expression.
const GPT2_LIKE: [PreTokenizer; 2] = [Smollm, Gpt2];

#[track_caller]
fn check(variants: &[PreTokenizer], pieces: &[&str]) {
    let text = pieces.concat();
    for &variant in variants {
        let got: Vec<&str> = pre_tokenize(variant, &text).collect();
        assert_eq!(got, pieces, "{variant:?}");
    }
}

#[test]
fn an_empty_text_has_no_pieces() {
    check(&ALL, &[]);
}

#[test]
fn a_run_of_letters_takes_the_space_before_it() {
    check(&ALL, &["Hello", ",", " world", "!"]);
    check(&ALL, &["Språk", " är", " 日本語", " \u{10400}x"]);
}

#[test]
fn a_run_of_letters_takes_any_one_character_that_is_no_digit_or_line_break() {
    check(
        &LINE_BREAKING,
        &["(foo", ".bar", "\tbaz", "\u{a0}å", "-->", "x"],
    );
    check(&LINE_BREAKING, &["1", "a", "\n", "b", "\r", "c"]);
    // GPT-2 takes only a space.
    check(
        &GPT2_LIKE,
        &["(", "foo", ".", "bar", "\t", "baz", "\u{a0}", "å"],
    );
}

#[test]
fn contractions_are_pieces_of_their_own() {
    for end in ["'s", "'t", "'m", "'d", "'re", "'ve", "'ll"] {
        check(&ALL, &["it", end]);
        check(&ALL, &["it", end, "x"]);
        check(&ALL, &[end]);
    }
    // Not a contraction, or cut short by the end of the text.
    check(&LINE_BREAKING, &["it", "'x", " '", "lx"]);
    check(&LINE_BREAKING, &["it", "'r"]);
    check(&GPT2_LIKE, &["it", "'", "r"]);
    check(&ALL, &["it", "'"]);
    // The rule for other characters takes the quote first.
    check(&ALL, &["a", " '", "s"]);
    check(&ALL, &["''", "s"]);
}

#[test]
fn contractions_ignore_ascii_case_except_in_gpt2() {
    for end in ["'S", "'T", "'M", "'D", "'RE", "'rE", "'Ve", "'lL"] {
        check(&LINE_BREAKING, &["IT", end, "x"]);
        check(&GPT2_LIKE, &["IT", "'", &format!("{}x", &end[1..])]);
    }
    // U+017F folds to `s` in Unicode, but llama.cpp does not fold it.
    check(&LINE_BREAKING, &["it", "'\u{17f}x"]);
}

#[test]
fn digits_are_split_by_one_three_or_not_at_all() {
    check(&[Qwen2, Qwen35], &["1", "2", "3", "4", "a", " ", "5", "6"]);
    check(&[Llama3], &["123", "456", "7", "a", " ", "567", "8"]);
    check(&[Smollm], &["1", "2", "3", "4", "a", " ", "5", "6"]);
    check(&[Gpt2], &["1234567", "a", " 5678"]);
    // Every \p{N}, not only ASCII.
    check(&[Qwen2, Qwen35, Smollm], &["½", "٣", "Ⅷ", "²"]);
    check(&[Llama3], &["½٣Ⅷ", "²"]);
    check(&[Gpt2], &["½٣Ⅷ²"]);
}

#[test]
fn a_run_of_other_characters_takes_a_space_before_it() {
    check(&ALL, &["a", " !?", " ", " +="]);
    check(&ALL, &["\u{200b}\u{378}😀\0", " €"]);
    // Only a space, and only one.
    check(&ALL, &["\t", "!"]);
}

#[test]
fn other_characters_take_the_line_breaks_after_them() {
    check(&LINE_BREAKING, &["a", ";\r\n\n", "b", " {\n", " ", " c"]);
    check(&LINE_BREAKING, &["a", ";", "\t\n", "b"]);
    check(&GPT2_LIKE, &["a", ";", "\n", "\n", "b"]);
    check(&GPT2_LIKE, &["a", ";", "\n\n"]);
}

#[test]
fn whitespace_is_cut_after_its_last_line_break() {
    check(&LINE_BREAKING, &["a", "  \n \r\n", " ", " b"]);
    check(&LINE_BREAKING, &["a", "\n\n", "b"]);
    check(&LINE_BREAKING, &["a", "\n", "\t "]);
    // U+0085 and U+2028 break no line here.
    check(&LINE_BREAKING, &["a", "\u{85}\u{2028}", " !"]);
    check(&GPT2_LIKE, &["a", "  \n \r\n ", " b"]);
}

#[test]
fn whitespace_leaves_its_last_character_to_what_follows() {
    check(&ALL, &["a", "  ", " b"]);
    check(&ALL, &["a", "  ", " !"]);
    check(&LINE_BREAKING, &["a", "\t", "\tb"]);
    check(&GPT2_LIKE, &["a", "\t", "\t", "b"]);
    check(&LINE_BREAKING, &["a", "  ", " ", "1"]);
    check(&[Gpt2], &["a", "  ", " 1"]);
    // smollm splits at the digits first, so the whitespace ends its part.
    check(&[Smollm], &["a", "   ", "1", "   ", "2", "!"]);
}

#[test]
fn whitespace_at_the_end_is_one_piece() {
    check(&ALL, &["a", " "]);
    check(&ALL, &["a", "   "]);
    check(&ALL, &["\u{a0}\u{3000}"]);
}

#[test]
fn combining_marks_are_letters_only_for_qwen35() {
    check(
        &[Qwen35],
        &["e\u{301}x", " \u{301}\u{302}", "1", "\u{301}", "."],
    );
    check(&[Qwen35], &["\u{301}a", " !", "\u{301}"]);
    check(&[Qwen35], &[" हिन्दी"]);
    check(
        &[Qwen2, Llama3],
        &["e", "\u{301}x", " \u{301}\u{302}", "1", "\u{301}."],
    );
    check(&[Qwen2, Llama3], &[" ह", "\u{93f}न", "\u{94d}द", "\u{940}"]);
    check(&GPT2_LIKE, &["e", "\u{301}", "x", " \u{301}\u{302}"]);
}

/// A piece of zero bytes, or one that ends inside a character, would loop or
/// panic.
#[test]
fn the_pieces_cover_every_short_text_without_an_empty_one() {
    let chars = [
        'a', 's', '\'', ' ', '\n', '1', '!', '\u{301}', '\u{2028}', '日', '😀',
    ];
    let mut texts = vec![String::new()];
    for _ in 0..4 {
        let longer: Vec<String> = texts
            .iter()
            .flat_map(|text| chars.map(|c| format!("{text}{c}")))
            .collect();
        for text in &longer {
            for variant in ALL {
                let mut at = 0;
                for piece in pre_tokenize(variant, text) {
                    assert!(!piece.is_empty(), "{variant:?} {text:?}");
                    assert!(text[at..].starts_with(piece), "{variant:?} {text:?}");
                    at += piece.len();
                }
                assert_eq!(at, text.len(), "{variant:?} {text:?}");
            }
        }
        texts = longer;
    }
}
