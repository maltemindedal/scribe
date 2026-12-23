//! `Tokenizer::encode` and `decode` on small vocabularies that are written
//! here, so that every rule has a test without a model file. The expected ids
//! follow `llm_tokenizer_bpe_session::tokenize` and `token_to_piece` in
//! `tools/llama.cpp/src/src/llama-vocab.cpp` at the commit in
//! `tools/llama.cpp/PIN`. `goldens.rs` compares real vocabularies.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

mod support;

use std::collections::{HashMap, HashSet};

use support::{
    BYTE, CONTROL, Header, Meta, NORMAL, Random, UNKNOWN, UNUSED, USER_DEFINED, byte_alphabet,
};
use tokenizer::{Tokenizer, UnknownToken, pre_tokenize};

fn load(header: &Header) -> Tokenizer {
    header.load().unwrap()
}

fn id(tokenizer: &Tokenizer, text: &str) -> u32 {
    tokenizer
        .vocab()
        .id(text)
        .unwrap_or_else(|| panic!("no token {text:?}"))
}

/// The texts of the tokens that a text without special tokens becomes.
fn pieces(tokenizer: &Tokenizer, text: &str) -> Vec<String> {
    let ids = tokenizer.encode(text, false, false);
    ids.iter()
        .map(|&id| tokenizer.vocab().text(id).unwrap().to_owned())
        .collect()
}

// The merge loop.

#[test]
fn the_lowest_rank_merges_first_wherever_it_is() {
    // The pair on the right has the lower rank, and takes the `b`.
    let t = load(&Header::bytes("qwen2", &["b c", "a b"], &[]));
    assert_eq!(pieces(&t, "abc"), ["a", "bc"]);
    let t = load(&Header::bytes("qwen2", &["a b", "b c"], &[]));
    assert_eq!(pieces(&t, "abc"), ["ab", "c"]);
    // `ab c` gets possible late, and still goes before `d e`.
    let t = load(&Header::bytes("qwen2", &["a b", "ab c", "c d", "d e"], &[]));
    assert_eq!(pieces(&t, "abcde"), ["abc", "de"]);
}

#[test]
fn of_equal_ranks_the_leftmost_merges_first() {
    let t = load(&Header::bytes("qwen2", &["a a"], &[]));
    assert_eq!(pieces(&t, "aaa"), ["aa", "a"]);
    assert_eq!(pieces(&t, "aaaaa"), ["aa", "aa", "a"]);
    let t = load(&Header::bytes("qwen2", &["a b", "b a", "ab a"], &[]));
    assert_eq!(pieces(&t, "babab"), ["b", "ab", "ab"]);
    assert_eq!(pieces(&t, "ababa"), ["ab", "aba"]);
}

#[test]
fn a_pair_whose_symbols_have_changed_does_not_merge() {
    // `b c` is found first, but `a b` has taken the `b` when its turn comes.
    let t = load(&Header::bytes("qwen2", &["a b", "b c"], &[]));
    assert_eq!(pieces(&t, "abc"), ["ab", "c"]);
    // `x b` is found first, but `b` is `bc` when its turn comes.
    let t = load(&Header::bytes("qwen2", &["b c", "x b"], &[]));
    assert_eq!(pieces(&t, "xbc"), ["x", "bc"]);
    // The same, but the new pair can merge as well. It has to wait for its own
    // rank, and `bc d` goes first.
    let merges = ["b c", "x b", "bc d", "x bc"];
    let t = load(&Header::bytes("qwen2", &merges, &[]));
    assert_eq!(pieces(&t, "xbcd"), ["x", "bcd"]);
}

#[test]
fn merges_stay_inside_a_word() {
    let t = load(&Header::bytes("qwen2", &["b Ġ", "Ġ c", "b !"], &[]));
    assert_eq!(pieces(&t, "ab c!"), ["a", "b", "Ġc", "!"]);
}

/// llama.cpp's rule in its plainest form: of all adjacent texts with a rank,
/// join the pair of the lowest rank that is furthest left, and start again.
fn merge_by_trying_every_pair(ranks: &HashMap<(&str, &str), usize>, word: &str) -> Vec<String> {
    let alphabet = byte_alphabet();
    let mut symbols: Vec<String> = word
        .bytes()
        .map(|b| alphabet[usize::from(b)].to_string())
        .collect();
    while let Some((_, at)) = (1..symbols.len())
        .filter_map(|i| Some((ranks.get(&(&*symbols[i - 1], &*symbols[i]))?, i)))
        .min()
    {
        let right = symbols.remove(at);
        symbols[at - 1].push_str(&right);
    }
    symbols
}

/// Random merge tables, so a long token can have a lower rank than its parts,
/// which no trained vocabulary has.
#[test]
fn random_merges_give_what_trying_every_pair_gives() {
    let mut random = Random(16);
    let (mut merged, mut texts) = (0, 0);
    for _ in 0..300 {
        let mut symbols: Vec<String> = ["a", "b", "c", "Ã", "¥"].map(str::to_owned).to_vec();
        let mut merges: Vec<String> = Vec::new();
        for _ in 0..random.below(30) {
            let left = symbols[random.below(symbols.len())].clone();
            let right = symbols[random.below(symbols.len())].clone();
            let (merge, joined) = (format!("{left} {right}"), format!("{left}{right}"));
            if !merges.contains(&merge) {
                merges.push(merge);
            }
            if !symbols.contains(&joined) {
                symbols.push(joined);
            }
        }
        // Another order than the one in which the parts were made.
        for i in (1..merges.len()).rev() {
            merges.swap(i, random.below(i + 1));
        }
        let merges: Vec<&str> = merges.iter().map(|m| &**m).collect();
        let t = load(&Header::bytes("qwen2", &merges, &[]));
        let ranks = merges
            .iter()
            .enumerate()
            .map(|(rank, merge)| (merge.split_once(' ').unwrap(), rank))
            .collect();
        for _ in 0..20 {
            let text: String = (0..random.below(40))
                .map(|_| random.pick(&["a", "a", "b", "b", "c", "å"]))
                .collect();
            let want = merge_by_trying_every_pair(&ranks, &text);
            assert_eq!(pieces(&t, &text), want, "{text:?} with {merges:?}");
            merged += text.len() - want.len();
            texts += 1;
        }
    }
    assert_eq!(texts, 6000);
    assert!(merged > 15_000, "only {merged} merges");
}

// From text to tokens and back.

#[test]
fn every_byte_goes_through_the_byte_alphabet() {
    let t = load(&Header::bytes("qwen2", &[], &[]));
    let text: String = (0..0x800)
        .chain((0x800..0x11_0000).step_by(61))
        .filter_map(char::from_u32)
        .collect();
    // No text has the bytes C0, C1 and F5 to FF.
    assert_eq!(text.bytes().collect::<HashSet<u8>>().len(), 256 - 13);
    // The id of a byte is the byte in this vocabulary.
    let want: Vec<u32> = text.bytes().map(u32::from).collect();
    assert_eq!(t.encode(&text, false, false), want);
    assert_eq!(t.decode(&want).unwrap(), text.as_bytes());

    let all: Vec<u32> = (0..256).collect();
    let bytes: Vec<u8> = (0..=u8::MAX).collect();
    assert_eq!(t.decode(&all).unwrap(), bytes);
}

/// llama.cpp leaves such a byte out without an error. The bytes beside it do
/// not become neighbours.
#[test]
fn a_byte_without_a_token_is_left_out() {
    let tokens = [
        ("a", NORMAL),
        ("b", NORMAL),
        ("ab", NORMAL),
        ("abab", NORMAL),
    ];
    let header = Header::bpe("qwen2", &tokens).set("merges", support::texts(&["a b", "ab ab"]));
    let t = load(&header);
    assert_eq!(pieces(&t, "abab"), ["abab"]);
    for (text, want) in [
        ("zab", &["ab"] as &[&str]),
        ("abz", &["ab"]),
        ("azb", &["a", "b"]),
        ("abzzab", &["ab", "ab"]),
        ("ab ab", &["ab", "ab"]),
        ("z", &[]),
        ("zzz åä", &[]),
    ] {
        assert_eq!(pieces(&t, text), want, "{text:?}");
    }
}

#[test]
fn an_empty_text_has_no_tokens() {
    for pre in ["qwen2", "smollm", "llama-bpe"] {
        let header = Header::bytes(pre, &[], &[]).set("add_bos_token", Meta::Bool(false));
        for flags in 0..4 {
            assert_eq!(load(&header).encode("", flags & 1 > 0, flags & 2 > 0), []);
        }
    }
    assert_eq!(
        load(&Header::bytes("qwen2", &[], &[])).decode(&[]).unwrap(),
        b""
    );
}

/// `llama-bpe` has the rule that a word that is a token skips the merges, and
/// `qwen2` does not. The order of these merges never gives `abc`.
#[test]
fn a_word_that_is_a_token_skips_the_merges_only_with_that_rule() {
    let merges = ["b c", "a b", "Ġ a"];
    let more = [("abc", NORMAL), ("Ġabc", NORMAL), ("Ġabcx", NORMAL)];
    let no_bos = |pre| Header::bytes(pre, &merges, &more).set("add_bos_token", Meta::Bool(false));

    let llama = load(&no_bos("llama-bpe"));
    assert_eq!(pieces(&llama, "abc abc"), ["abc", "Ġabc"]);
    // Only a whole word: there is no token `abcb`.
    assert_eq!(pieces(&llama, "abcb"), ["a", "bc", "b"]);

    let qwen = load(&no_bos("qwen2"));
    assert_eq!(pieces(&qwen, "abc abc"), ["a", "bc", "Ġa", "bc"]);
}

/// The whole word is looked up before its bytes, so a byte without a token does
/// not matter. A control token counts as well: llama.cpp looks at the text only.
#[test]
fn the_whole_word_can_be_any_token() {
    let tokens = [("a", NORMAL), ("az", NORMAL), ("aa", CONTROL)];
    let t = load(&Header::bpe("llama-bpe", &tokens).set("add_bos_token", Meta::Bool(false)));
    assert_eq!(pieces(&t, "az"), ["az"]);
    assert_eq!(pieces(&t, "za"), ["a"]);
    assert_eq!(pieces(&t, "aa"), ["aa"]);
}

#[test]
fn bos_and_eos_are_added_only_when_asked_for_and_wanted_by_the_file() {
    let header = |bos: bool, eos: bool| {
        load(
            &Header::bytes("qwen2", &[], &[("<s>", CONTROL), ("</s>", CONTROL)])
                .set("bos_token_id", Meta::U32(256))
                .set("eos_token_id", Meta::U32(257))
                .set("add_bos_token", Meta::Bool(bos))
                .set("add_eos_token", Meta::Bool(eos)),
        )
    };
    let a = u32::from(b'a');
    for (bos, eos, want) in [
        (false, false, &[a] as &[u32]),
        (true, false, &[256, a]),
        (false, true, &[a, 257]),
        (true, true, &[256, a, 257]),
    ] {
        let t = header(bos, eos);
        assert_eq!(t.encode("a", true, false), want);
        assert_eq!(t.encode("a", false, false), [a]);
    }
    // Without any text too.
    assert_eq!(header(true, true).encode("", true, true), [256, 257]);
    // llama.cpp warns about the second BOS and keeps it.
    let ids = header(true, true).encode("<s>a</s>", true, true);
    assert_eq!(ids, [256, 256, a, 257, 257]);
}

#[test]
fn control_tokens_in_a_text_need_parse_special_and_user_defined_ones_do_not() {
    let special = [
        ("<x>", CONTROL),
        ("<u>", USER_DEFINED),
        ("<?>", UNKNOWN),
        ("<p>", UNUSED),
    ];
    let t = load(&Header::bytes("qwen2", &["a b"], &special));
    let text = "a<x>b<u>a<?>b<p>";
    assert_eq!(
        pieces(&t, text),
        [
            "a", "<", "x", ">", "b", "<u>", "a", "<", "?", ">", "b", "<", "p", ">"
        ]
    );
    let ids = t.encode(text, false, true);
    let texts: Vec<_> = ids.iter().map(|&id| t.vocab().text(id).unwrap()).collect();
    assert_eq!(
        texts,
        ["a", "<x>", "b", "<u>", "a", "<?>", "b", "<", "p", ">"]
    );
    for parse_special in [false, true] {
        let ids = t.encode(text, false, parse_special);
        assert_eq!(t.decode(&ids).unwrap(), text.as_bytes());
    }
}

/// `token_to_piece` with `special` = true, with two exceptions. For the character
/// that is not in the byte alphabet, llama.cpp writes `[UNK_BYTE_0x…` and the
/// whole text. Of a malformed byte token it reads the digits that are there.
#[test]
fn decode_renders_each_kind_of_token() {
    let t = load(&Header::bytes(
        "qwen2",
        &[],
        &[
            ("Ġhej", NORMAL),
            ("<Ġc>", CONTROL),
            ("<Ġu>", USER_DEFINED),
            ("<Ġ?>", UNKNOWN),
            ("<Ġp>", UNUSED),
            ("<Ġ9>", 9),
            ("Ġ😀", NORMAL),
            ("<0xF0>", BYTE),
            ("<0xfg>", BYTE),
            ("<0", BYTE),
            ("<0xF>", BYTE),
            ("<0x+F>", BYTE),
            ("<0x0F0>", BYTE),
        ],
    ));
    for (text, want) in [
        ("Ġhej", b" hej" as &[u8]),
        ("<Ġc>", "<Ġc>".as_bytes()),
        ("<Ġu>", "<Ġu>".as_bytes()),
        ("<Ġ?>", "<Ġ?>".as_bytes()),
        ("<Ġp>", b""),
        ("<Ġ9>", b""),
        ("Ġ😀", " 😀".as_bytes()),
        ("<0xF0>", b"\xf0"),
        ("<0xfg>", b""),
        ("<0", b""),
        ("<0xF>", b""),
        ("<0x+F>", b""),
        ("<0x0F0>", b""),
    ] {
        assert_eq!(t.decode(&[id(&t, text)]).unwrap(), want, "{text}");
    }
}

#[test]
fn an_id_outside_the_vocabulary_is_an_error() {
    let t = load(&Header::bpe("qwen2", &[("a", NORMAL), ("b", NORMAL)]));
    assert_eq!(t.decode(&[0, 1]).unwrap(), b"ab");
    for id in [2, u32::MAX] {
        let error = t.decode(&[1, 0, id, 9]).unwrap_err();
        let want = UnknownToken {
            position: 2,
            id,
            n_tokens: 2,
        };
        assert_eq!(error, want);
        assert_eq!(
            error.to_string(),
            format!("token {id} at position 2 is outside the vocabulary of 2")
        );
    }
}

/// Holds for every text and all flags when each byte has a token, no BOS or EOS
/// is added, and the merges give normal tokens only.
#[test]
fn random_texts_round_trip() {
    let special = [
        ("<|im_start|>", CONTROL),
        ("<think>", USER_DEFINED),
        ("  ", USER_DEFINED),
    ];
    let texts = special.map(|(text, _)| text);
    let mut random = Random(1616);
    for pre in ["qwen2", "qwen35", "llama-bpe", "smollm", "gpt-2"] {
        let merges = ["Ġ a", "a b", "Ã ¥", "Ċ Ċ", "Ġ Ġ", "ð Ł", "ðŁ ĺ"];
        let header = Header::bytes(pre, &merges, &special).set("add_bos_token", Meta::Bool(false));
        let t = load(&header);
        for _ in 0..500 {
            let text = random.text(&texts);
            for flags in 0..4 {
                let ids = t.encode(&text, flags & 1 > 0, flags & 2 > 0);
                assert_eq!(t.decode(&ids).unwrap(), text.as_bytes(), "{pre} {text:?}");
            }
        }
    }
}

/// Every word on its own gives the same ids as the text.
#[test]
fn a_text_is_its_words() {
    let t = load(&Header::bytes("smollm", &["Ġ a", "a b", "1 2"], &[]));
    let Tokenizer::Bpe(bpe) = &t else {
        panic!("not BPE");
    };
    let text = "ab  ab12 a\n ab";
    let words = pre_tokenize(bpe.pre_tokenizer(), text);
    let ids: Vec<u32> = words.flat_map(|w| t.encode(w, false, false)).collect();
    assert_eq!(t.encode(text, false, false), ids);
    assert_eq!(pieces(&t, "ab12"), ["ab", "1", "2"]);
}
