//! The generated models are the files the committed reference results came from.
#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

#[path = "../../xtask/src/sha256.rs"]
mod sha256;
#[path = "../../../tools/tiny-model/tiny_model.rs"]
mod tiny_model;
#[path = "../../../tools/reference/tiny-qwen3/tiny_qwen3.rs"]
mod tiny_qwen3;

use tiny_model::TinyModel;

#[test]
fn the_generator_still_writes_the_file_llama_cpp_read() {
    check(
        || TinyModel::new().to_gguf(),
        [
            include_str!("../../../tools/tiny-model/reference/1/BUILD_INFO"),
            include_str!("../../../tools/tiny-model/reference/17/BUILD_INFO"),
        ],
    );
}

#[test]
fn the_qwen3_generator_still_writes_the_file_transformers_read() {
    check(
        || tiny_qwen3::tiny_qwen3().to_gguf(),
        [
            include_str!("../../../tools/reference/tiny-qwen3/reference/1/BUILD_INFO"),
            include_str!("../../../tools/reference/tiny-qwen3/reference/17/BUILD_INFO"),
        ],
    );
}

fn check(generate: impl Fn() -> Vec<u8>, build_infos: [&str; 2]) {
    let digest = |bytes: Vec<u8>| sha256::hex_digest(&bytes[..]).unwrap();
    let first = digest(generate());
    assert_eq!(first, digest(generate()));
    for info in build_infos {
        let want = info.lines().find_map(|l| l.strip_prefix("model_sha256="));
        assert_eq!(Some(first.as_str()), want);
    }
}
