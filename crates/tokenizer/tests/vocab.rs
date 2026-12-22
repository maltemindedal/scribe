//! What a file's metadata turns into: defaults, attributes and the stop set.
//!
//! The rules are those of `llama_vocab::impl::load` in
//! `tools/llama.cpp/src/src/llama-vocab.cpp` at the commit in
//! `tools/llama.cpp/PIN`. Line numbers below are in that file. The headers are
//! small and written here. No Llama-3.2 or Qwen3.5 file is among the pinned
//! models, so their cases copy only the keys that matter.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

mod support;

use support::{CONTROL, Header, Meta, NORMAL, UNKNOWN, UNUSED, USER_DEFINED, text, texts};
use tokenizer::{Attributes, Bpe, Merge, PreTokenizer, Tokenizer, Vocab};

fn bpe(header: &Header) -> Bpe {
    let Tokenizer::Bpe(bpe) = header.load().unwrap() else {
        panic!("not BPE");
    };
    bpe
}

fn vocab(header: &Header) -> Vocab {
    bpe(header).vocab().clone()
}

/// The ids and types of Qwen3's special rows, moved down to start at 1.
fn qwen3() -> Header {
    Header::bpe(
        "qwen2",
        &[
            ("a", NORMAL),
            ("<|endoftext|>", CONTROL),
            ("<|im_start|>", CONTROL),
            ("<|im_end|>", CONTROL),
            ("<tool_call>", USER_DEFINED),
            ("<|fim_prefix|>", CONTROL),
            ("<|fim_pad|>", CONTROL),
            ("<|repo_name|>", CONTROL),
            ("<|file_sep|>", CONTROL),
            ("<think>", USER_DEFINED),
            ("</s>", NORMAL),
            ("[PAD11]", UNUSED),
            ("[PAD12]", UNUSED),
        ],
    )
    .set("bos_token_id", Meta::U32(1))
    .set("eos_token_id", Meta::U32(3))
    .set("padding_token_id", Meta::U32(1))
    .set("add_bos_token", Meta::Bool(false))
}

fn llama3() -> Header {
    Header::bpe(
        "llama-bpe",
        &[
            ("a", NORMAL),
            ("<|begin_of_text|>", CONTROL),
            ("<|eot_id|>", CONTROL),
        ],
    )
    .set("bos_token_id", Meta::U32(1))
    .set("eos_token_id", Meta::U32(2))
}

#[test]
fn llama_3_2_adds_bos_without_the_key() {
    // Lines 2286 to 2298: the `llama-bpe` group sets `add_bos`.
    let v = vocab(&llama3());
    assert_eq!((v.bos(), v.add_bos()), (Some(1), true));
    assert_eq!((v.eos(), v.add_eos()), (Some(2), false));
}

#[test]
fn qwen3_has_a_bos_id_and_adds_none() {
    // With the key, and by the default of `qwen2` without it.
    for header in [qwen3(), qwen3().without("add_bos_token")] {
        let v = vocab(&header);
        assert_eq!((v.bos(), v.add_bos()), (Some(1), false));
        assert_eq!(v.pad(), Some(1));
    }
}

#[test]
fn qwen35_has_no_bos_id() {
    let mut header = qwen3().without("add_bos_token").without("bos_token_id");
    header = header.set("pre", text("qwen35"));
    let v = vocab(&header);
    assert_eq!((v.bos(), v.add_bos()), (None, false));
}

#[test]
fn the_file_overrides_the_defaults() {
    // Lines 2758 to 2767.
    let header = llama3()
        .set("add_bos_token", Meta::Bool(false))
        .set("add_eos_token", Meta::Bool(true));
    let v = vocab(&header);
    assert!(!v.add_bos());
    assert!(v.add_eos());
}

#[test]
fn every_supported_pre_tokenizer_has_its_preset() {
    // Lines 2286 to 2298, 2329 to 2340, 2375 to 2385 and 2425 to 2428.
    // Name, preset, `add_bos` and `ignore_merges`.
    for (name, preset, llama3) in [
        ("qwen2", PreTokenizer::Qwen2, false),
        ("qwen35", PreTokenizer::Qwen35, false),
        ("llama-bpe", PreTokenizer::Llama3, true),
        ("llama3", PreTokenizer::Llama3, true),
        ("lfm2", PreTokenizer::Llama3, true),
        ("smollm", PreTokenizer::Smollm, false),
        ("gpt-2", PreTokenizer::Gpt2, false),
    ] {
        let bpe = bpe(&llama3_named(name));
        assert_eq!(bpe.pre_tokenizer(), preset, "{name}");
        assert_eq!(bpe.pre_tokenizer().ignore_merges(), llama3, "{name}");
        assert_eq!(bpe.vocab().add_bos(), llama3, "{name}");
    }
}

fn llama3_named(pre: &str) -> Header {
    llama3().set("pre", text(pre))
}

#[test]
fn qwen3_stops_at_every_token_that_llama_cpp_stops_at() {
    // Lines 2999 to 3056. The file names only `<|im_end|>`.
    let v = vocab(&qwen3());
    assert_eq!(v.end_of_generation(), [1, 3, 6, 7, 8, 10]);
    assert!(v.is_end_of_generation(10));
    assert!(!v.is_end_of_generation(9));
    assert_eq!(
        v.eot(),
        Some(3),
        "`<|im_end|>` comes before `<|endoftext|>`"
    );
}

#[test]
fn a_stop_text_becomes_a_control_token() {
    let v = vocab(&qwen3());
    assert_eq!(
        v.attributes(10),
        Some(Attributes::NORMAL | Attributes::CONTROL)
    );
    // Not in any list, so it keeps its type.
    assert_eq!(v.attributes(9), Some(Attributes::USER_DEFINED));
    assert_eq!(v.attributes(13), None);
}

#[test]
fn the_ids_in_the_file_are_stop_tokens_whatever_their_text() {
    // Lines 3070 to 3084. `x` and `y` are in no list. A text is looked for
    // only when the file has no id, so `<|im_end|>` stops by its text but is
    // not the EOT token.
    let header = Header::bpe(
        "qwen2",
        &[
            ("x", NORMAL),
            ("y", NORMAL),
            ("<|im_end|>", CONTROL),
            ("z", NORMAL),
        ],
    )
    .set("eos_token_id", Meta::U32(0))
    .set("eot_token_id", Meta::U32(1))
    .set("eom_token_id", Meta::U32(3));
    let v = vocab(&header);
    assert_eq!(v.eot(), Some(1));
    assert_eq!(v.end_of_generation(), [0, 1, 2, 3]);
    assert_eq!(v.attributes(0), Some(Attributes::NORMAL));
}

#[test]
fn fim_tokens_become_control_tokens_and_three_of_them_stop() {
    // Lines 2852 to 2967 and 3001 to 3011.
    let header = Header::bpe(
        "qwen2",
        &[
            ("<|fim_prefix|>", USER_DEFINED),
            ("<|fim_suffix|>", USER_DEFINED),
            ("<|fim_middle|>", USER_DEFINED),
            ("<|fim_pad|>", USER_DEFINED),
            ("<|repo_name|>", USER_DEFINED),
            ("<|file_sep|>", USER_DEFINED),
        ],
    );
    let v = vocab(&header);
    for id in 0..6 {
        let attributes = Attributes::USER_DEFINED | Attributes::CONTROL;
        assert_eq!(v.attributes(id), Some(attributes), "{id}");
    }
    assert_eq!(v.end_of_generation(), [3, 4, 5]);
}

/// The texts of one list, each as the only special token of a vocabulary.
fn alone(texts: &[&str]) -> impl Iterator<Item = (String, Vocab)> {
    texts.iter().map(|text| {
        let header = Header::bpe("qwen2", &[("a", NORMAL), (text, USER_DEFINED)]);
        ((*text).to_owned(), vocab(&header))
    })
}

#[test]
fn every_end_of_generation_text_is_a_stop_token() {
    // Lines 3016 to 3040. The file names another end-of-turn and end-of-message
    // token, so that only the list can make the text stop.
    let texts = &[
        "<|eot_id|>",
        "<|im_end|>",
        "<|end|>",
        "<|return|>",
        "<|call|>",
        "<|flush|>",
        "<|calls|>",
        "<end_of_turn>",
        "<|endoftext|>",
        "</s>",
        "<|eom_id|>",
        "<EOT>",
        "_<EOT>",
        "[EOT]",
        "[EOS]",
        "<|end_of_text|>",
        "<end_of_utterance>",
        "<eos>",
        "<turn|>",
        "<|tool_response>",
        "<｜end▁of▁sentence｜>",
        "[e~[",
        "<|ifm|im_end|>",
    ];
    for text in texts {
        let header = Header::bpe("qwen2", &[("a", NORMAL), (*text, USER_DEFINED)])
            .set("eot_token_id", Meta::U32(0))
            .set("eom_token_id", Meta::U32(0));
        let v = vocab(&header);
        assert_eq!(v.end_of_generation(), [0, 1], "{text}");
        let attributes = Attributes::USER_DEFINED | Attributes::CONTROL;
        assert_eq!(v.attributes(1), Some(attributes), "{text}");
    }
}

#[test]
fn every_end_of_turn_text_is_the_eot_token() {
    // Lines 2814 to 2836. An earlier text goes first, whatever its id.
    let texts = &[
        "<|eot_id|>",
        "<|im_end|>",
        "<|end|>",
        "<end_of_turn>",
        "<|endoftext|>",
        "<|end_of_text|>",
        "<EOT>",
        "_<EOT>",
        "[EOT]",
        "<｜end▁of▁sentence｜>",
        "<end_of_utterance>",
    ];
    for (text, v) in alone(texts) {
        assert_eq!(v.eot(), Some(1), "{text}");
    }
    for pair in texts.windows(2) {
        let tokens = [(pair[1], CONTROL), (pair[0], CONTROL)];
        let v = vocab(&Header::bpe("qwen2", &tokens));
        assert_eq!(v.eot(), Some(1), "{pair:?}");
    }
}

#[test]
fn every_fill_in_the_middle_text_becomes_a_control_token() {
    // Lines 2852 to 2967. The pad, repository and separator tokens also stop.
    let prefix_suffix_middle = &[
        "<|fim_prefix|>",
        "<fim-prefix>",
        "<fim_prefix>",
        "<｜fim▁begin｜>",
        "<PRE>",
        "▁<PRE>",
        "<|code_prefix|>",
        "<|prefix|>",
        "<|plamo:fim_prefix|>",
        "<|fim_suffix|>",
        "<fim-suffix>",
        "<fim_suffix>",
        "<｜fim▁hole｜>",
        "<SUF>",
        "▁<SUF>",
        "<|code_suffix|>",
        "<|suffix|>",
        "<|plamo:fim_suffix|>",
        "<|fim_middle|>",
        "<fim-middle>",
        "<fim_middle>",
        "<｜fim▁end｜>",
        "<MID>",
        "▁<MID>",
        "<|code_middle|>",
        "<|middle|>",
        "<|plamo:fim_middle|>",
    ];
    let pad_repository_separator = &[
        "<|fim_pad|>",
        "<fim-pad>",
        "<fim_pad>",
        "<PAD>",
        "[PAD]",
        "<|fim_repo|>",
        "<|repo_name|>",
        "<fim-repo>",
        "<REPO>",
        "<reponame>",
        "<|file_sep|>",
        "<|plamo:file_separator|>",
    ];
    let control = Some(Attributes::USER_DEFINED | Attributes::CONTROL);
    for (text, v) in alone(prefix_suffix_middle) {
        assert_eq!(v.attributes(1), control, "{text}");
        assert_eq!(v.end_of_generation(), [], "{text}");
    }
    for (text, v) in alone(pad_repository_separator) {
        assert_eq!(v.attributes(1), control, "{text}");
        assert_eq!(v.end_of_generation(), [1], "{text}");
    }
}

#[test]
fn only_the_first_text_of_a_role_is_corrected() {
    // llama.cpp takes one of the two in the order of its hash map.
    let tokens = [("[PAD]", USER_DEFINED), ("<fim_pad>", USER_DEFINED)];
    let v = vocab(&Header::bpe("qwen2", &tokens));
    assert_eq!(v.end_of_generation(), [1]);
    assert_eq!(v.attributes(0), Some(Attributes::USER_DEFINED));
}

#[test]
fn a_fim_id_in_the_file_replaces_the_search_by_text() {
    let header = Header::bpe(
        "qwen2",
        &[
            ("<|fim_pad|>", USER_DEFINED),
            ("x", NORMAL),
            ("<|fim_prefix|>", USER_DEFINED),
        ],
    )
    .set("fim_pad_token_id", Meta::U32(1))
    // The deprecated name of `fim_pre_token_id`.
    .set("prefix_token_id", Meta::U32(1));
    let v = vocab(&header);
    assert_eq!(v.end_of_generation(), [1]);
    assert_eq!(v.attributes(0), Some(Attributes::USER_DEFINED));
    assert_eq!(v.attributes(2), Some(Attributes::USER_DEFINED));
}

#[test]
fn gpt_oss_channel_tokens_become_user_defined() {
    // Lines 3058 to 3068.
    let texts = ["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"];
    let v = vocab(&Header::bpe("qwen2", &texts.map(|text| (text, CONTROL))));
    for id in 0..4 {
        assert_eq!(v.attributes(id), Some(Attributes::USER_DEFINED), "{id}");
    }
}

#[test]
fn end_is_no_stop_token_beside_return_and_call() {
    // Lines 3086 to 3128.
    let tokens = [
        ("<|end|>", CONTROL),
        ("<|call|>", CONTROL),
        ("<|return|>", CONTROL),
    ];
    let v = vocab(&Header::bpe("qwen2", &tokens));
    assert_eq!(v.end_of_generation(), [1, 2]);
    assert_eq!(v.attributes(0), Some(Attributes::USER_DEFINED));

    // One of the two is not enough.
    for other in [tokens[1], tokens[2]] {
        let v = vocab(&Header::bpe("qwen2", &[tokens[0], other]));
        assert_eq!(v.end_of_generation(), [0, 1], "{other:?}");
    }

    let solar = [
        ("<|end|>", CONTROL),
        ("<|calls|>", CONTROL),
        ("<|flush|>", CONTROL),
    ];
    let v = vocab(&Header::bpe("qwen2", &solar));
    assert_eq!(v.end_of_generation(), [1, 2]);
}

#[test]
fn s_is_a_normal_token_beside_tool_response() {
    // Lines 3130 to 3158.
    let v = vocab(&Header::bpe(
        "qwen2",
        &[("</s>", CONTROL), ("<|tool_response>", CONTROL)],
    ));
    assert_eq!(v.end_of_generation(), [1]);
    assert_eq!(v.attributes(0), Some(Attributes::NORMAL));

    // This text stops only when the file names it, and only then counts.
    let header = Header::bpe("qwen2", &[("</s>", CONTROL), ("<|plamo:eos|>", CONTROL)]);
    assert_eq!(vocab(&header).end_of_generation(), [0]);
    let v = vocab(&header.set("eos_token_id", Meta::U32(1)));
    assert_eq!(v.end_of_generation(), [1]);
}

#[test]
fn unused_tokens_are_never_sampled() {
    let v = vocab(&qwen3());
    assert_eq!(v.never_sample(), [11, 12]);
    // Lines 2970 to 2994: a control token is also unused when its text says so.
    let v = vocab(&Header::bpe(
        "qwen2",
        &[("<unused1>", CONTROL), ("unused", NORMAL)],
    ));
    assert_eq!(v.never_sample(), [0]);
}

#[test]
fn a_stop_token_can_be_sampled_even_when_it_is_unused() {
    let v = vocab(&Header::bpe(
        "qwen2",
        &[("<|im_end|>", UNUSED), ("[PAD1]", UNUSED)],
    ));
    assert_eq!(v.end_of_generation(), [0]);
    assert_eq!(v.never_sample(), [1]);
}

#[test]
fn token_types_and_scores_are_optional() {
    // Lines 2594 to 2662. An unknown type is `UNDEFINED`, which has no
    // attribute.
    let v = vocab(&qwen3().without("token_type"));
    assert_eq!(v.attributes(4), Some(Attributes::NORMAL));
    assert_eq!(v.score(4), Some(0.0));

    let tokens = [("a", NORMAL), ("b", 77), ("<unk>", UNKNOWN), ("d", 6)];
    let header = Header::bpe("qwen2", &tokens);
    let v = vocab(
        &header
            .clone()
            .set("scores", Meta::F32s(vec![0.5, 1.0, -2.0, 0.0])),
    );
    assert_eq!(v.score(2), Some(-2.0));
    assert_eq!(v.score(4), None);
    assert_eq!(v.attributes(1), Some(Attributes::UNDEFINED));
    assert_eq!(v.attributes(2), Some(Attributes::UNKNOWN));
    assert_eq!(v.attributes(3), Some(Attributes::BYTE));
    let v = vocab(&header.set("scores", Meta::I32s(vec![1, 2, 3, 4])));
    assert_eq!(v.score(1), Some(2.0));
}

#[test]
fn texts_and_ids_are_looked_up_both_ways() {
    let v = vocab(&qwen3());
    assert_eq!(v.len(), 13);
    assert!(!v.is_empty());
    assert_eq!(v.text(9), Some("<think>"));
    assert_eq!(v.text(13), None);
    assert_eq!(v.id("<think>"), Some(9));
    assert_eq!(v.id("<thin"), None);
}

#[test]
fn an_empty_token_text_gets_a_name() {
    // Lines 2633 to 2636.
    let v = vocab(&Header::bpe("qwen2", &[("a", NORMAL), ("", CONTROL)]));
    assert_eq!(v.text(1), Some("[EMPTY_1]"));
    assert_eq!(v.id(""), None);
}

#[test]
fn merges_map_a_pair_of_ids_to_rank_and_result() {
    let tokens = ["a", "b", "ab", "abab", "ba"].map(|t| (t, NORMAL));
    let header = Header::bpe("qwen2", &tokens);
    // A repeated pair keeps its first rank: `emplace` at line 2140.
    let bpe = bpe(&header.set("merges", texts(&["b a", "a b", "ab ab", "a b"])));
    assert_eq!(bpe.merge(1, 0), Some(Merge { rank: 0, id: 4 }));
    assert_eq!(bpe.merge(0, 1), Some(Merge { rank: 1, id: 2 }));
    assert_eq!(bpe.merge(2, 2), Some(Merge { rank: 2, id: 3 }));
    assert_eq!(bpe.merge(0, 0), None);
}
