//! A session on real model files, through the public API.
//!
//! CI runs the first test. The other one runs by hand, because it takes minutes
//! and one of its files is written by `cargo xtask reference`:
//!
//! ```sh
//! cargo test --release -p model --test real_models -- --ignored --nocapture qwen3
//! ```
#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::path::PathBuf;
use std::time::Instant;

use gguf::GgufFile;
use kernels::Kernels;
use model::{ForwardError, Limits, Model, OutputRows, Session};

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

fn load(file: &str) -> Model {
    let models = std::env::var_os("SCRIBE_MODELS");
    let models = models.map_or_else(|| repo_root().join("models"), PathBuf::from);
    let file = GgufFile::open(models.join(file)).unwrap();
    Model::load(file.bytes()).unwrap()
}

/// This model has a context of 128, below the default of 2,048.
#[test]
#[ignore = "needs models/stories260K.gguf"]
fn stories260k_refuses_a_token_past_its_context() {
    let model = load("stories260K.gguf");
    let mut session = Session::new(&model, &Limits::default()).unwrap();
    assert_eq!(session.n_ctx(), 128);
    let full = |count, pos0| {
        let n_ctx = 128;
        Err(ForwardError::ContextFull { count, pos0, n_ctx })
    };
    let prompt = [1; 129];
    let refused = session.forward(&prompt, 0, OutputRows::Last);
    assert_eq!(refused, full(129, 0));

    session
        .forward(&prompt[..100], 0, OutputRows::None)
        .unwrap();
    for position in 100..128 {
        let logits = session.forward(&[1], position, OutputRows::Last).unwrap();
        assert_eq!(logits.len(), model.n_vocab());
        assert!(logits.iter().all(|v| v.is_finite()));
    }
    assert_eq!(session.forward(&[1], 128, OutputRows::Last), full(1, 128));
    assert_eq!(session.len(), 128);
    // The error is not final.
    session.kv_truncate(127).unwrap();
    session.forward(&[1], 127, OutputRows::Last).unwrap();
}

/// Every position after one chunk, single tokens and chunks of 7, 64 and 512,
/// with the kernels of this CPU and with the scalar ones. The runs share the
/// weights and each has its own session.
#[test]
#[ignore = "needs models/Qwen3-0.6B-Q8_0.gguf and models/Qwen3-0.6B-F32.gguf (cargo xtask reference), and --release"]
fn qwen3_has_the_same_bits_for_every_split() {
    const POSITIONS: usize = 520;
    let ids = repo_root().join("tools/reference/tokens/Qwen3-0.6B-1000.txt");
    let ids = std::fs::read_to_string(ids).unwrap();
    let ids = ids.split_whitespace().map(|id| id.parse().unwrap());
    let ids: Vec<u32> = ids.take(POSITIONS).collect();
    assert_eq!(ids.len(), POSITIONS);

    for file in ["Qwen3-0.6B-Q8_0.gguf", "Qwen3-0.6B-F32.gguf"] {
        let mut model = load(file);
        // The first run. Every other one has to be equal, also with other kernels.
        let mut want = None;
        for kernels in [Kernels::detected(), Kernels::scalar()] {
            model.set_kernels(kernels);
            let isa = kernels.isa().name();
            // A digest of the logits of each position. All of them take 316 MB.
            let run = |size: usize| {
                let start = Instant::now();
                let limits = Limits {
                    n_batch: size,
                    logit_rows: size,
                    ..Limits::default()
                };
                let mut session = Session::new(&model, &limits).unwrap();
                let mut digests = Vec::new();
                for call in ids.chunks(size) {
                    let pos0 = session.len();
                    let logits = session.forward(call, pos0, OutputRows::All).unwrap();
                    digests.extend(logits.chunks_exact(model.n_vocab()).map(digest));
                }
                println!("{file}, {isa}, chunks of {size}: {:.1?}", start.elapsed());
                digests
            };
            std::thread::scope(|scope| {
                let runs = [POSITIONS, 1, 7, 64, 512];
                for (size, run) in runs.map(|size| (size, scope.spawn(move || run(size)))) {
                    let digests = run.join().unwrap();
                    let want = want.get_or_insert_with(|| digests.clone());
                    let differs = want.iter().zip(&digests).position(|(a, b)| a != b);
                    assert_eq!(
                        (digests.len(), differs),
                        (POSITIONS, None),
                        "{file}, {isa}: {size}"
                    );
                }
            });
        }
    }
}

/// FNV-1a over the bits.
fn digest(row: &[f32]) -> u64 {
    row.iter().fold(0xcbf2_9ce4_8422_2325, |hash, v| {
        (hash ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
    })
}
