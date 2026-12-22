//! Stop strings across token boundaries: what is released and when.

#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use sampler::{Error, StopMatcher};

fn matcher(stops: &[&str]) -> StopMatcher {
    StopMatcher::new(stops.iter().map(|&s| s.to_owned()).collect()).unwrap()
}

/// What each piece releases, up to the piece that stops, and whether one did.
fn steps(stops: &[&str], pieces: &[&str]) -> (Vec<String>, bool) {
    let mut matcher = matcher(stops);
    let mut released = Vec::new();
    for piece in pieces {
        let mut out = String::new();
        let stopped = matcher.push(piece, &mut out);
        released.push(out);
        if stopped {
            return (released, true);
        }
    }
    (released, false)
}

/// All text of a stream, including the final flush.
fn text(stops: &[&str], pieces: &[&str]) -> (String, bool) {
    let mut matcher = matcher(stops);
    let mut out = String::new();
    let stopped = pieces.iter().any(|piece| matcher.push(piece, &mut out));
    matcher.finish(&mut out);
    (out, stopped)
}

fn owned(released: &[&str]) -> Vec<String> {
    released.iter().map(|&s| s.to_owned()).collect()
}

#[test]
fn a_stop_inside_one_token() {
    let (released, stopped) = steps(&["STOP"], &["Hello", " STOP and more"]);
    assert_eq!(released, owned(&["Hello", " "]));
    assert!(stopped);
}

#[test]
fn a_stop_that_spans_two_tokens() {
    let (released, stopped) = steps(&["<|end|>"], &["Hi", " <|en", "d|> tail"]);
    assert_eq!(released, owned(&["Hi", " ", ""]));
    assert!(stopped);
}

#[test]
fn a_stop_that_spans_three_tokens() {
    let (released, stopped) = steps(&["<|end|>"], &["Hi<", "|end", "|>"]);
    assert_eq!(released, owned(&["Hi", "", ""]));
    assert!(stopped);
}

#[test]
fn a_near_miss_is_released_when_it_is_disambiguated() {
    let (released, stopped) = steps(&["<|end|>"], &["a<|", "en", "ter|>", "b"]);
    assert_eq!(released, owned(&["a", "", "<|enter|>", "b"]));
    assert!(!stopped);
}

#[test]
fn the_end_of_the_stream_releases_what_is_held() {
    let mut matcher = matcher(&["<|end|>"]);
    let mut out = String::new();
    assert!(!matcher.push("a<|end|", &mut out));
    assert_eq!(out, "a");
    matcher.finish(&mut out);
    assert_eq!(out, "a<|end|");
    matcher.finish(&mut out);
    assert_eq!(out, "a<|end|");
}

#[test]
fn nothing_is_released_after_a_stop() {
    let mut matcher = matcher(&["ab"]);
    let mut out = String::new();
    assert!(matcher.push("xab<", &mut out));
    assert!(matcher.push("more", &mut out));
    matcher.finish(&mut out);
    assert_eq!(out, "x");
}

/// After `aa`, another `a` keeps `aa` held. Dropping it all would miss the
/// stop.
#[test]
fn a_failed_match_can_contain_the_start_of_the_next() {
    let (released, stopped) = steps(&["aab"], &["a", "a", "a", "a", "b"]);
    assert_eq!(released, owned(&["", "", "a", "a", ""]));
    assert!(stopped);
    assert_eq!(text(&["abac"], &["ababac"]), ("ab".to_owned(), true));
}

/// `abcd` fails at `x`, but `bcx` is still possible inside it.
#[test]
fn one_stop_can_start_inside_the_near_miss_of_another() {
    let (released, stopped) = steps(&["abcd", "bcx"], &["ab", "c", "x"]);
    assert_eq!(released, owned(&["", "", "a"]));
    assert!(stopped);
    let (released, stopped) = steps(&["abcd", "bcx"], &["abc", "y"]);
    assert_eq!(released, owned(&["", "abcy"]));
    assert!(!stopped);
}

#[test]
fn the_stop_that_completes_first_wins() {
    // `b` completes inside `abc`.
    assert_eq!(text(&["abc", "b"], &["xabc"]), ("xa".to_owned(), true));
    // `ab` completes before `abc`.
    assert_eq!(text(&["abc", "ab"], &["xabc"]), ("x".to_owned(), true));
    // Both complete at `c`. The longer one leaves less behind.
    for stops in [["bc", "abc"], ["abc", "bc"]] {
        assert_eq!(text(&stops, &["xabc"]), ("x".to_owned(), true));
    }
}

#[test]
fn characters_of_several_bytes_stay_whole() {
    let (released, stopped) = steps(&["終わり"], &["ねこ終", "わ", "る。終わ", "り。"]);
    assert_eq!(released, owned(&["ねこ", "", "終わる。", ""]));
    assert!(stopped);
    // é and è share their first byte.
    assert_eq!(text(&["é"], &["è"]), ("è".to_owned(), false));
}

#[test]
fn no_stops_passes_everything_through() {
    let (released, stopped) = steps(&[], &["a", "", "é"]);
    assert_eq!(released, owned(&["a", "", "é"]));
    assert!(!stopped);
}

#[test]
fn an_empty_stop_string_is_an_error() {
    let stops = vec!["a".to_owned(), String::new()];
    assert_eq!(StopMatcher::new(stops).err(), Some(Error::EmptyStopString));
}

/// Every text of up to seven letters over `a`, `b` and `é`, one character at a
/// time and in one piece, against a search of the whole text.
#[test]
fn agrees_with_a_search_of_the_whole_text() {
    let stop_sets: [&[&str]; 5] = [
        &["aab"],
        &["aba", "bb"],
        &["abab", "ba", "éa"],
        &["aaaa", "ab", "b"],
        &["éé", "aéa"],
    ];
    let mut texts = vec![String::new()];
    let mut start = 0;
    for _ in 0..7 {
        let end = texts.len();
        for i in start..end {
            for c in ['a', 'b', 'é'] {
                texts.push(format!("{}{c}", texts[i]));
            }
        }
        start = end;
    }
    assert_eq!(texts.len(), 3280);

    let mut stopped = 0;
    for stops in stop_sets {
        for whole in &texts {
            // The first end of a stop string, then its earliest start.
            let expected = (0..=whole.len())
                .filter(|&end| whole.is_char_boundary(end))
                .find_map(|end| {
                    let head = &whole[..end];
                    let longest = stops
                        .iter()
                        .filter(|s| head.ends_with(**s))
                        .map(|s| s.len());
                    longest.max().map(|n| (head[..end - n].to_owned(), true))
                })
                .unwrap_or_else(|| (whole.clone(), false));
            stopped += usize::from(expected.1);

            let mut buffer = [0; 4];
            let mut single = matcher(stops);
            let mut out = String::new();
            let hit = whole
                .chars()
                .any(|c| single.push(c.encode_utf8(&mut buffer), &mut out));
            single.finish(&mut out);
            assert_eq!((out, hit), expected, "{stops:?} in {whole}");
            assert_eq!(text(stops, &[whole]), expected, "{stops:?} in {whole}");
        }
    }
    assert!((1000..15_000).contains(&stopped), "{stopped}");
}
