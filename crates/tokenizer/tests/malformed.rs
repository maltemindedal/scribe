//! A valid header changed in one place is a typed error, never a panic.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

mod support;

use support::{CONTROL, Header, Meta, NORMAL, text, texts};
use tokenizer::Error;

fn valid() -> Header {
    Header::bpe(
        "qwen2",
        &[
            ("a", NORMAL),
            ("b", NORMAL),
            ("ab", NORMAL),
            ("<|im_end|>", CONTROL),
        ],
    )
    .set("merges", texts(&["a b"]))
    .set("scores", Meta::F32s([0.0; 4].to_vec()))
    .set("bos_token_id", Meta::U32(3))
    .set("eos_token_id", Meta::U32(3))
}

fn error(header: Header) -> Error {
    valid().load().expect("the unchanged header loads");
    match header.load() {
        Ok(_) => panic!("the changed header loads"),
        Err(e) => {
            assert!(!e.to_string().is_empty());
            e
        }
    }
}

#[test]
fn the_required_keys_are_required() {
    for (key, full) in [
        ("model", "tokenizer.ggml.model"),
        ("pre", "tokenizer.ggml.pre"),
        ("tokens", "tokenizer.ggml.tokens"),
        ("merges", "tokenizer.ggml.merges"),
    ] {
        assert_eq!(error(valid().without(key)), Error::MissingKey(full));
    }
}

#[test]
fn an_unknown_pre_tokenizer_is_named() {
    // llama.cpp knows the first two. Scribe has no pre-tokenizer for them.
    for name in ["default", "deepseek-llm", "Qwen2", "qwen2 ", ""] {
        let e = error(valid().set("pre", text(name)));
        assert_eq!(e, Error::UnsupportedPreTokenizer(name.to_owned()));
        assert!(e.to_string().contains(&format!("`{name}`")), "{e}");
    }
}

#[test]
fn a_sentencepiece_vocabulary_is_not_supported_yet() {
    let e = error(valid().set("model", text("llama")));
    assert_eq!(e, Error::SentencePieceNotSupported);
    assert!(e.to_string().contains("not supported yet"), "{e}");
}

#[test]
fn another_tokenizer_model_is_named() {
    let e = error(valid().set("model", text("bert")));
    assert_eq!(e, Error::UnsupportedModel("bert".to_owned()));
    assert!(e.to_string().contains("`bert`"), "{e}");
}

#[test]
fn a_value_of_another_type_is_an_error() {
    for (key, value) in [
        ("model", Meta::U32(1)),
        ("pre", Meta::Bool(true)),
        ("tokens", Meta::I32s(vec![1, 2, 3, 4])),
        ("tokens", text("a")),
        ("token_type", Meta::F32s([1.0; 4].to_vec())),
        ("scores", texts(&["a", "b", "c", "d"])),
        ("merges", Meta::I32s(vec![1])),
        ("bos_token_id", Meta::I32(1)),
        ("eot_token_id", text("a")),
        ("add_bos_token", Meta::U32(1)),
        ("add_eos_token", Meta::U32(0)),
    ] {
        let e = error(valid().set(key, value));
        let full = format!("tokenizer.ggml.{key}");
        assert!(
            matches!(&e, Error::WrongType { key, .. } if *key == full),
            "{key}: {e:?}"
        );
    }
}

#[test]
fn an_array_of_another_length_is_an_error() {
    for (key, value, len) in [
        ("token_type", Meta::I32s([1; 3].to_vec()), 3),
        ("token_type", Meta::I32s([1; 5].to_vec()), 5),
        ("scores", Meta::F32s([0.0; 3].to_vec()), 3),
        ("scores", Meta::I32s([0; 5].to_vec()), 5),
    ] {
        let e = error(valid().set(key, value));
        assert!(
            matches!(&e, Error::ArrayLength { key: k, len: l, n_tokens: 4 }
                if k.ends_with(key) && *l == len),
            "{key} {len}: {e:?}"
        );
    }
}

#[test]
fn an_id_outside_the_vocabulary_is_an_error() {
    for key in [
        "bos_token_id",
        "eos_token_id",
        "eot_token_id",
        "eom_token_id",
        "padding_token_id",
        "fim_pre_token_id",
        "fim_suf_token_id",
        "fim_mid_token_id",
        "fim_pad_token_id",
        "fim_rep_token_id",
        "fim_sep_token_id",
        "prefix_token_id",
        "suffix_token_id",
        "middle_token_id",
    ] {
        for id in [4, u32::MAX] {
            let e = error(valid().set(key, Meta::U32(id)));
            assert!(
                matches!(&e, Error::TokenOutOfRange { key: k, id: i, n_tokens: 4 }
                    if k.ends_with(key) && *i == id),
                "{key}: {e:?}"
            );
        }
        valid().set(key, Meta::U32(3)).load().unwrap();
    }
}

#[test]
fn a_flag_without_its_token_is_an_error() {
    for (flag, id) in [
        ("add_bos_token", "bos_token_id"),
        ("add_eos_token", "eos_token_id"),
    ] {
        let e = error(valid().set(flag, Meta::Bool(true)).without(id));
        assert!(
            matches!(&e, Error::MissingKey(key) if key.ends_with(id)),
            "{e:?}"
        );
    }
    // The `llama-bpe` group adds BOS by default.
    let e = error(
        valid()
            .set("pre", text("llama-bpe"))
            .without("bos_token_id"),
    );
    assert_eq!(e, Error::MissingKey("tokenizer.ggml.bos_token_id"));
}

#[test]
fn a_repeated_token_is_an_error() {
    let e = error(valid().set("tokens", texts(&["a", "b", "ab", "b"])));
    let expected = Error::DuplicateToken {
        text: "b".to_owned(),
        first: 1,
        second: 3,
    };
    assert_eq!(e, expected);
}

#[test]
fn the_name_of_an_empty_token_can_repeat_too() {
    let e = error(valid().set("tokens", texts(&["a", "b", "[EMPTY_3]", ""])));
    assert!(matches!(
        e,
        Error::DuplicateToken {
            first: 2,
            second: 3,
            ..
        }
    ));
}

#[test]
fn a_token_with_a_nul_byte_is_an_error() {
    // llama.cpp would cut the text there.
    let e = error(valid().set("tokens", texts(&["a", "b", "ab", "x\0y"])));
    assert_eq!(e, Error::NulInToken { id: 3 });
}

#[test]
fn a_token_that_is_not_utf8_never_gets_past_the_parser() {
    let mut bytes = valid()
        .set("tokens", texts(&["a", "b", "ab", "QQ"]))
        .encode();
    let at = bytes.windows(2).position(|w| w == b"QQ").unwrap();
    bytes[at] = 0xff;
    let e = gguf::Gguf::parse(&bytes).unwrap_err();
    assert!(matches!(e.kind, gguf::ErrorKind::InvalidUtf8 { .. }), "{e}");
}

#[test]
fn a_merge_needs_two_parts_and_one_space() {
    for merge in ["ab", "", " ", " ab", "ab ", "a  b", "a b ", "a b b"] {
        let e = error(valid().set("merges", texts(&["a b", merge])));
        let expected = Error::MalformedMerge {
            index: 1,
            text: merge.to_owned(),
        };
        assert_eq!(e, expected);
    }
}

#[test]
fn a_merge_names_only_tokens() {
    // The left part, the right part, and the result.
    for (merge, unknown) in [("x b", "x"), ("a x", "x"), ("b a", "ba")] {
        let e = error(valid().set("merges", texts(&["a b", merge])));
        let expected = Error::UnknownMergeToken {
            index: 1,
            text: unknown.to_owned(),
        };
        assert_eq!(e, expected);
    }
}

#[test]
fn a_model_whose_special_tokens_take_whitespace_is_an_error() {
    // Lines 3195 to 3262 of llama-vocab.cpp give the tokens of these models
    // the LSTRIP or RSTRIP attribute, by name.
    for (key, value) in [
        ("general.name", "My PHI-3 mini"),
        ("general.name", "phi3"),
        ("general.name", "Modern-BERT"),
        ("general.architecture", "nomic-bert-moe"),
        ("general.architecture", "jina-bert-v3"),
    ] {
        let e = error(valid().set_key(key, text(value)));
        let expected = Error::StripsWhitespace {
            key,
            value: value.to_owned(),
        };
        assert_eq!(e, expected);
    }
    let fine = valid().set_key("general.name", text("Qwen3 0.6B Instruct"));
    fine.set_key("general.architecture", text("qwen3"))
        .load()
        .unwrap();
}
