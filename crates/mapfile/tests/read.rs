//! `read_file` against real files in the temp directory.

use std::path::PathBuf;

use mapfile::{ReadError, read_file};

fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("scribe-readfile-{tag}-{}", std::process::id()))
}

#[test]
fn a_file_at_the_limit_is_read_and_one_byte_over_is_refused() {
    let path = temp_path("limit");
    let bytes: Vec<u8> = (0..=255).cycle().take(10_000).collect();
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(read_file(&path, 10_000).unwrap(), bytes);
    let over = read_file(&path, 9_999).unwrap_err();
    std::fs::remove_file(&path).unwrap();
    assert!(
        matches!(
            over,
            ReadError::TooLarge {
                len: 10_000,
                limit: 9_999
            }
        ),
        "{over:?}"
    );
}

#[test]
fn an_empty_file_gives_no_bytes() {
    let path = temp_path("empty");
    std::fs::write(&path, []).unwrap();
    let bytes = read_file(&path, 0).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(bytes.is_empty());
}

#[test]
fn a_missing_file_is_an_io_error() {
    let missing = read_file(&temp_path("missing"), u64::MAX).unwrap_err();
    assert!(
        matches!(&missing, ReadError::Io(err) if err.kind() == std::io::ErrorKind::NotFound),
        "{missing:?}"
    );
}

/// The length of a device means nothing. Reading by length would return no
/// bytes, as if the file were empty.
#[test]
fn a_device_and_a_directory_are_io_errors() {
    for path in [PathBuf::from("/dev/null"), std::env::temp_dir()] {
        let err = read_file(&path, u64::MAX).unwrap_err();
        assert!(
            matches!(&err, ReadError::Io(err) if err.to_string() == "not a regular file"),
            "{}: {err:?}",
            path.display()
        );
    }
}
