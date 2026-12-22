//! The generated model is the file the committed llama.cpp results came from.

#[path = "../../xtask/src/sha256.rs"]
mod sha256;
#[path = "../../../tools/tiny-model/tiny_model.rs"]
mod tiny_model;

use tiny_model::TinyModel;

#[test]
fn the_generator_still_writes_the_file_llama_cpp_read() {
    let digest = |bytes: Vec<u8>| sha256::hex_digest(&bytes[..]).unwrap();
    let first = digest(TinyModel::new().to_gguf());
    assert_eq!(first, digest(TinyModel::new().to_gguf()));
    for info in [
        include_str!("../../../tools/tiny-model/reference/1/BUILD_INFO"),
        include_str!("../../../tools/tiny-model/reference/17/BUILD_INFO"),
    ] {
        let want = info.lines().find_map(|l| l.strip_prefix("model_sha256="));
        assert_eq!(Some(first.as_str()), want);
    }
}
