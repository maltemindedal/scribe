//! Each test takes a valid index or dump, changes one thing, and names the
//! rule that refuses it.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::path::PathBuf;

use bench::dump::{self, Dump, DumpError, IndexError, Tensor, Writer, parse_index};

const VALID: &str = "l_out-0\tf32\t2,1,1,1\tl_out-0.f32\nlogits\tf32\t3,2,1,1\tlogits.f32\n";

#[track_caller]
fn refused(index: &str, line: usize, name: Option<&str>, reason: IndexError) {
    match parse_index(index) {
        Err(DumpError::Index {
            line: l,
            name: n,
            reason: r,
        }) => assert_eq!((l, n.as_deref(), r), (line, name, reason)),
        other => panic!("{other:?}"),
    }
}

/// [`VALID`] with the logits dimensions replaced.
fn with_logits(dims: &str) -> String {
    let (before, after) = VALID.split_once("3,2,1,1").unwrap();
    format!("{before}{dims}{after}")
}

/// A private directory holding a valid dump, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let name = format!("scribe-bench-dump-{}-{tag}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&dir);
        let t = Tensor {
            ne: [3, 2, 1, 1],
            data: vec![1.0, -2.5, 3.25, 0.0, f32::MIN_POSITIVE, f32::MAX],
        };
        dump::write(&dir, &[("logits", &t)]).unwrap();
        Scratch(dir)
    }

    fn read(&self) -> Result<Tensor, DumpError> {
        Dump::open(&self.0).unwrap().read("logits")
    }

    fn set_len(&self, file: &str, len: u64) {
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(self.0.join(file))
            .unwrap();
        f.set_len(len).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_unchanged_index_and_dump_are_valid() {
    let entries = parse_index(VALID).unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[1].ne, [3, 2, 1, 1]);
    assert_eq!(Scratch::new("valid").read().unwrap().data.len(), 6);
}

#[test]
fn a_zero_dimension_is_refused_on_every_axis() {
    for (axis, dims) in ["0,2,1,1", "3,0,1,1", "3,2,0,1", "3,2,1,0"]
        .iter()
        .enumerate()
    {
        let reason = IndexError::ZeroDimension { axis };
        refused(&with_logits(dims), 2, Some("logits"), reason);
    }
}

#[test]
fn a_shape_whose_element_count_or_byte_size_overflows_is_refused() {
    let quarter = usize::MAX / 4 + 1;
    for dims in [
        // 3 * ne1 wraps to 2 elements.
        format!("3,{},1,1", usize::MAX / 3 + 1),
        // 4 * ne0 wraps to 0 elements.
        format!("{quarter},4,1,1"),
        // The count fits and 4 bytes each wraps to 0.
        format!("{quarter},1,1,1"),
    ] {
        let index = with_logits(&dims);
        refused(&index, 2, Some("logits"), IndexError::TooLarge);
    }
    // The largest count whose byte size fits.
    assert!(parse_index(&with_logits(&format!("{},1,1,1", quarter - 1))).is_ok());
}

#[test]
fn a_dimension_that_is_not_a_count_is_refused() {
    for dims in [
        "-3,2,1,1",
        "x,2,1,1",
        ",2,1,1",
        "99999999999999999999,2,1,1",
    ] {
        let index = with_logits(dims);
        refused(&index, 2, Some("logits"), IndexError::Dimension);
    }
    for dims in ["3,2,1", "3,2,1,1,1"] {
        let index = with_logits(dims);
        refused(&index, 2, Some("logits"), IndexError::DimensionCount);
    }
}

#[test]
fn logits_need_a_vocabulary_axis_and_a_position_axis_only() {
    // With one token per row, every softmax is 1 and any two dumps agree.
    for dims in ["1,6,1,1", "3,1,2,1", "3,1,1,2"] {
        let index = with_logits(dims);
        refused(&index, 2, Some("logits"), IndexError::LogitsAxes);
    }
    // Other tensors may use all four axes, and `ne0 = 1`.
    assert!(parse_index("Kcur-0\tf32\t1,6,2,2\tKcur-0.f32\n").is_ok());
}

#[test]
fn a_name_is_not_empty_and_is_used_once() {
    let index = format!("\tf32\t1,1,1,1\tx.f32\n{VALID}");
    refused(&index, 1, None, IndexError::EmptyName);
    let index = format!("{VALID}\nl_out-0\tf32\t2,1,1,1\tother.f32\n");
    let reason = IndexError::DuplicateName { first_line: 1 };
    refused(&index, 4, Some("l_out-0"), reason);
}

#[test]
fn a_line_needs_four_fields_and_a_plain_file_name() {
    refused("x\tf32\t1,1,1,1\n", 1, None, IndexError::Fields);
    for file in ["../etc/passwd", "/etc/passwd", "a/b.f32", ".."] {
        let index = format!("x\tf32\t1,1,1,1\t{file}\n");
        refused(&index, 1, Some("x"), IndexError::File);
    }
}

#[test]
fn an_index_error_names_the_line_and_the_tensor() {
    let e = parse_index(&with_logits("3,0,1,1")).unwrap_err();
    assert_eq!(
        e.to_string(),
        "dump: index.tsv line 2: `logits`: dimension ne1 is zero"
    );
}

#[test]
fn a_file_of_another_size_than_its_shape_is_refused() {
    let s = Scratch::new("size");
    // The last file is sparse and larger than memory, so it must not be read.
    for len in [0, 23, 25, 1 << 40] {
        s.set_len("logits.f32", len);
        match s.read() {
            Err(DumpError::Size {
                name,
                expected: 24,
                actual,
            }) => assert_eq!((name.as_str(), actual), ("logits", len)),
            other => panic!("{len}: {other:?}"),
        }
    }
}

#[test]
fn an_oversized_index_is_refused_without_reading_it_all() {
    let s = Scratch::new("index-size");
    s.set_len("index.tsv", 1 << 40);
    let e = Dump::open(&s.0).unwrap_err();
    assert!(matches!(e, DumpError::IndexTooLarge(_)), "{e}");
}

#[test]
fn a_value_that_is_not_finite_is_refused() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let s = Scratch::new("finite");
        let mut bytes = std::fs::read(s.0.join("logits.f32")).unwrap();
        bytes[16..20].copy_from_slice(&bad.to_le_bytes());
        std::fs::write(s.0.join("logits.f32"), bytes).unwrap();
        let e = s.read().unwrap_err();
        assert_eq!(e.to_string(), format!("dump: `logits` value 4 is {bad}"));
        assert!(matches!(e, DumpError::NonFinite { index: 4, .. }), "{e:?}");
    }
}

fn new_dir(tag: &str) -> Scratch {
    let s = Scratch::new(tag);
    std::fs::remove_dir_all(&s.0).unwrap();
    s
}

#[test]
fn a_streamed_dump_reads_back_and_has_the_files_of_write() {
    let (a, b) = (new_dir("streamed"), new_dir("written"));
    let tensors = [
        (
            "l_out-0",
            [2, 3, 1, 1],
            vec![1.0, -2.5, 0.0, f32::MIN_POSITIVE, 5e-45, 7.0],
        ),
        ("logits", [2, 1, 1, 1], vec![0.1, 0.2]),
    ];
    let mut writer = Writer::create(&a.0).unwrap();
    for (name, ne, data) in &tensors {
        writer.add(name, *ne, data).unwrap();
    }
    writer.finish().unwrap();
    let owned = tensors.map(|(name, ne, data)| (name, Tensor { ne, data }));
    let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(n, t)| (*n, t)).collect();
    dump::write(&b.0, &refs).unwrap();

    let dump = Dump::open(&a.0).unwrap();
    for (name, tensor) in &owned {
        assert_eq!(dump.read(name).unwrap(), *tensor);
    }
    for file in ["index.tsv", "l_out-0.f32", "logits.f32"] {
        let read = |s: &Scratch| std::fs::read(s.0.join(file)).unwrap();
        assert_eq!(read(&a), read(&b), "{file}");
    }
}

/// Otherwise the index of an earlier run would name the new files.
#[test]
fn a_dump_that_was_not_finished_cannot_be_opened() {
    let s = Scratch::new("unfinished");
    assert!(Dump::open(&s.0).is_ok());
    let mut writer = Writer::create(&s.0).unwrap();
    writer.add("logits", [3, 2, 1, 1], &[0.0; 6]).unwrap();
    drop(writer);
    let e = Dump::open(&s.0).unwrap_err();
    assert!(matches!(e, DumpError::Io(..)), "{e}");
}

#[test]
#[expect(clippy::disallowed_methods, reason = "the test sets the size")]
fn values_that_do_not_fill_their_shape_are_not_written() {
    let s = new_dir("values");
    let mut writer = Writer::create(&s.0).unwrap();
    for (ne, len) in [
        ([3, 2, 1, 1], 5),
        ([3, 2, 1, 1], 7),
        ([usize::MAX, 2, 1, 1], 6),
    ] {
        assert!(
            writer.add("x", ne, &vec![0.0; len]).is_err(),
            "{ne:?} {len}"
        );
    }
    assert!(!s.0.join("x.f32").exists());
}

/// A disk that fills while the index is written must not leave half of one,
/// because `compare` would read it as a smaller dump.
#[test]
fn an_index_that_cannot_be_written_whole_leaves_none() {
    let s = new_dir("index-fails");
    let mut writer = Writer::create(&s.0).unwrap();
    writer.add("logits", [3, 2, 1, 1], &[0.0; 6]).unwrap();
    std::fs::create_dir(s.0.join("index.tsv.partial")).unwrap();
    let e = writer.finish().unwrap_err().to_string();
    assert!(e.starts_with("index.tsv.partial: "), "{e}");
    assert!(!s.0.join("index.tsv").exists());
}

#[test]
fn a_file_that_cannot_be_written_is_named() {
    let s = new_dir("file-fails");
    let mut writer = Writer::create(&s.0).unwrap();
    std::fs::create_dir(s.0.join("l_out-1.f32")).unwrap();
    let e = writer.add("l_out-1", [1, 1, 1, 1], &[0.0]).unwrap_err();
    assert!(e.to_string().starts_with("l_out-1.f32: "), "{e}");
}
