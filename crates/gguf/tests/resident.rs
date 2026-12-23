//! Resident set of `GgufFile::map` on the real Qwen3-0.6B-Q8_0 file.
//!
//! Ignored until the model is on disk. Run with `cargo test -p gguf -- --ignored`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use gguf::{GgufFile, MapOptions, Storage};

mod rss;

#[test]
#[ignore = "needs models/Qwen3-0.6B-Q8_0.gguf (see #5)"]
fn open_qwen3_does_not_resident_the_file() {
    let file_kib = rss::file_len().div_ceil(1024);
    let before = rss::now();

    // verify.sh sets this so the same assertion fails when map prefaults.
    // That is MAP_POPULATE inside map_with; crates/mapfile/src/lib.rs says
    // where it applies. Elsewhere the test faults the mapping map returned.
    let eager = std::env::var_os("SCRIBE_EAGER_READ").is_some();
    let file = GgufFile::map_with(
        rss::model_path(),
        MapOptions {
            populate: eager,
            ..MapOptions::default()
        },
    )
    .unwrap();
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    if eager {
        println!(
            "unavailable mode=mapped check=populate: the flag does nothing here, so the control reads every page"
        );
        std::hint::black_box(fault_mapped_pages(file.bytes()));
    }
    let open = rss::now();
    assert_eq!(file.storage(), Storage::Mapped);

    assert!(file.parsed().unwrap().tensor("output.weight").is_none());
    let emb = file.tensor_bytes("token_embd.weight").unwrap();
    let out = file.output_weight().unwrap();
    assert!(std::ptr::eq(emb.as_ptr(), out.as_ptr()));
    assert_eq!(emb.len(), out.len());

    let norm = file.tensor_bytes("blk.0.attn_q_norm.weight").unwrap();
    let sum: u64 = norm.iter().map(|byte| u64::from(*byte)).sum();
    std::hint::black_box(sum);

    let touch = rss::now();
    let header_kib = file.parsed().unwrap().tensor_data_offset().div_ceil(1024);
    let limit_kib = header_kib + rss::SLACK_KIB;

    rss::report("mapped", before, open, touch, file_kib, header_kib);
    if let Some(mapping) = rss::mapping("mapped") {
        let line = mapping.expect("the model mapping is missing from smaps");
        assert_eq!(line.split_whitespace().nth(1), Some("r--p"), "{line}");
    }

    let grew = open.vm.saturating_sub(before.vm);
    assert!(
        grew < limit_kib,
        "open grew VmRSS by {grew} KiB, limit {limit_kib} KiB (header {header_kib} KiB plus 32 MiB), file {file_kib} KiB"
    );
    let grew_touch = touch.vm.saturating_sub(before.vm);
    assert!(
        grew_touch < limit_kib,
        "touching blk.0.attn_q_norm.weight grew VmRSS by {grew_touch} KiB, limit {limit_kib} KiB, file {file_kib} KiB"
    );
    if let Some(file_grew) = rss::file_growth("mapped", before, open) {
        assert!(
            file_grew < limit_kib,
            "open grew RssFile by {file_grew} KiB, limit {limit_kib} KiB, file {file_kib} KiB"
        );
    }
}

/// Touch one byte per page of the mapping `map` returned.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn fault_mapped_pages(bytes: &[u8]) -> u64 {
    let mut n = 0u64;
    let mut i = 0usize;
    while i < bytes.len() {
        n = n.wrapping_add(u64::from(bytes[i]));
        i = i.saturating_add(4096);
    }
    n
}
