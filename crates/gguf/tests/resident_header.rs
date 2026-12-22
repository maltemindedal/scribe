//! Resident set of `GgufHeader` on the real Qwen3-0.6B-Q8_0 file.
//!
//! Ignored until the model is on disk. Run with `cargo test -p gguf -- --ignored`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use gguf::GgufHeader;

#[allow(dead_code, reason = "this test needs only part of the module")]
mod rss;

#[test]
#[ignore = "needs models/Qwen3-0.6B-Q8_0.gguf (see #5)"]
fn inspecting_qwen3_reads_only_the_header() {
    let file_len = rss::file_len();
    let file_kib = file_len.div_ceil(1024);
    let before = rss::now();
    let header = GgufHeader::open(rss::model_path()).unwrap();
    let open = rss::now();
    let parsed = header.parsed().unwrap();
    let touch = rss::now();
    let header_kib = parsed.tensor_data_offset().div_ceil(1024);
    rss::report("inspection", before, open, touch, file_kib, header_kib);

    // The ranges come from the header and are checked against the length of
    // the whole file.
    assert_eq!(parsed.tensors().len(), 310);
    let last = parsed.tensors().last().unwrap();
    assert_eq!(
        parsed.tensor_data_offset() + last.offset + last.size,
        file_len
    );

    let limit_kib = header_kib + rss::SLACK_KIB;
    let grew = touch.vm.saturating_sub(before.vm);
    assert!(
        grew < limit_kib,
        "inspection grew VmRSS by {grew} KiB, limit {limit_kib} KiB, file {file_kib} KiB"
    );
    if let Some(file_grew) = rss::file_growth("inspection", before, touch) {
        assert!(
            file_grew < limit_kib,
            "inspection grew RssFile by {file_grew} KiB, limit {limit_kib} KiB, file {file_kib} KiB"
        );
    }
}
