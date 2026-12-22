//! Resident set of `GgufFile::open` on the real Qwen3-0.6B-Q8_0 file.
//!
//! Ignored until the model is on disk. Run with `cargo test -p gguf -- --ignored`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use gguf::{GgufFile, Storage};

mod rss;

#[test]
#[ignore = "needs models/Qwen3-0.6B-Q8_0.gguf (see #5)"]
fn owned_qwen3_holds_one_copy_of_the_file() {
    let file_kib = rss::file_len().div_ceil(1024);
    let before = rss::now();
    let file = GgufFile::open(rss::model_path()).unwrap();
    let open = rss::now();
    assert_eq!(file.storage(), Storage::Owned);
    assert_eq!(file.bytes().len() as u64, rss::file_len());

    let pages = file.bytes().iter().step_by(4096);
    let sum: u64 = pages.map(|byte| u64::from(*byte)).sum();
    std::hint::black_box(sum);
    let touch = rss::now();
    let header_kib = file.parsed().unwrap().tensor_data_offset().div_ceil(1024);
    rss::report("owned", before, open, touch, file_kib, header_kib);

    // The bytes are in memory when `open` returns. Half of the file is enough
    // to tell that from a lazy mapping, and leaves room for a system that is
    // short of memory and pages some of it out.
    let grew = open.vm.saturating_sub(before.vm);
    assert!(
        grew > file_kib / 2,
        "open grew VmRSS by {grew} KiB, less than half of the file ({file_kib} KiB)"
    );
    let limit_kib = file_kib + header_kib + rss::SLACK_KIB;
    let grew_touch = touch.vm.saturating_sub(before.vm);
    assert!(
        grew.max(grew_touch) < limit_kib,
        "VmRSS grew by {grew} KiB in open and {grew_touch} KiB after reading, limit {limit_kib} KiB, one copy is {file_kib} KiB"
    );

    // The copy belongs to the process and not to the file.
    if let Some(mapping) = rss::mapping("owned") {
        assert_eq!(mapping, None, "owned storage maps the model");
    }
    if let Some(file_grew) = rss::file_growth("owned", before, touch) {
        assert!(
            file_grew < rss::SLACK_KIB,
            "RssFile grew by {file_grew} KiB for owned storage"
        );
    }
}
