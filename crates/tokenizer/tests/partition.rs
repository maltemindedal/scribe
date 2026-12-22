//! Where a text is cut at special tokens: `tokenizer_st_partition` in
//! `tools/llama.cpp/src/src/llama-vocab.cpp`, line 3385, over the tokens that
//! lines 3161 to 3173 collect.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test code: a failed unwrap is the test failing"
)]

mod support;

use support::{CONTROL, Header, NORMAL, UNKNOWN, UNUSED, USER_DEFINED};
use tokenizer::Fragment::{self, Text, Token};

/// Cuts `text` with a vocabulary of these tokens.
fn cut<'t>(tokens: &[(&str, i32)], text: &'t str, parse_special: bool) -> Vec<Fragment<'t>> {
    Header::bpe("qwen2", tokens)
        .load()
        .unwrap()
        .vocab()
        .partition(text, parse_special)
}

const TOKENS: &[(&str, i32)] = &[
    ("a", NORMAL),
    ("<|im_start|>", CONTROL),
    ("<think>", USER_DEFINED),
    ("<unk>", UNKNOWN),
    ("[PAD4]", UNUSED),
    ("</s>", NORMAL),
];

#[test]
fn control_tokens_are_found_only_when_asked_for() {
    let text = "a<|im_start|>b";
    assert_eq!(cut(TOKENS, text, true), [Text("a"), Token(1), Text("b")]);
    assert_eq!(cut(TOKENS, text, false), [Text(text)]);
    // The loader made `</s>` a control token.
    assert_eq!(cut(TOKENS, "</s>", true), [Token(5)]);
    assert_eq!(cut(TOKENS, "</s>", false), [Text("</s>")]);
}

#[test]
fn unknown_tokens_count_as_control_tokens() {
    assert_eq!(cut(TOKENS, "<unk>", true), [Token(3)]);
    assert_eq!(cut(TOKENS, "<unk>", false), [Text("<unk>")]);
}

#[test]
fn user_defined_tokens_are_always_found() {
    for parse_special in [true, false] {
        assert_eq!(
            cut(TOKENS, "x<think>\n", parse_special),
            [Text("x"), Token(2), Text("\n")]
        );
    }
}

#[test]
fn a_user_defined_token_that_becomes_control_is_not_always_found() {
    let tokens = [("<|fim_pad|>", USER_DEFINED)];
    assert_eq!(cut(&tokens, "<|fim_pad|>", true), [Token(0)]);
    assert_eq!(cut(&tokens, "<|fim_pad|>", false), [Text("<|fim_pad|>")]);
}

#[test]
fn unused_and_normal_tokens_are_never_found() {
    assert_eq!(cut(TOKENS, "[PAD4]", true), [Text("[PAD4]")]);
    assert_eq!(cut(TOKENS, "a", true), [Text("a")]);
}

#[test]
fn no_empty_fragment_is_left() {
    assert_eq!(cut(TOKENS, "", true), []);
    assert_eq!(cut(TOKENS, "<think><think>", true), [Token(2), Token(2)]);
}

#[test]
fn whitespace_around_a_token_stays() {
    assert_eq!(
        cut(TOKENS, " <|im_start|> ", true),
        [Text(" "), Token(1), Text(" ")]
    );
}

#[test]
fn the_longest_token_wins_even_when_it_starts_later() {
    let tokens = [
        ("<a>", CONTROL),
        ("<a><b>", CONTROL),
        ("x<a", CONTROL),
        ("<b>", CONTROL),
    ];
    assert_eq!(cut(&tokens, "<a><b><a>", true), [Token(1), Token(0)]);
    // `x<a` is found first from the left, but `<a><b>` is longer.
    assert_eq!(cut(&tokens, "x<a><b>", true), [Text("x"), Token(1)]);
}

#[test]
fn length_is_counted_in_bytes() {
    // `abc` and `céé` both have 3 characters, but `céé` has 5 bytes.
    let tokens = [("abc", CONTROL), ("cé", CONTROL), ("céé", CONTROL)];
    assert_eq!(cut(&tokens, "abcéé", true), [Text("ab"), Token(2)]);
    // `cé` and `abc` both have 3 bytes: the lower id goes first.
    assert_eq!(cut(&tokens, "abcé", true), [Token(0), Text("é")]);
}
