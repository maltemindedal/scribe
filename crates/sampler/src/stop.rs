//! Stop strings over streamed text.

use crate::error::Error;

/// Finds stop strings in the text of one request, piece by piece.
///
/// Text that could be the start of a stop string is held back until later
/// text decides. The stop string itself is never released. The result does
/// not depend on where the text is split into pieces.
///
/// The stop string that completes first ends the text. If several complete at
/// the same character, the longest does.
///
/// ```
/// use sampler::StopMatcher;
///
/// let mut matcher = StopMatcher::new(vec!["<end>".to_owned()])?;
/// let mut out = String::new();
/// assert!(!matcher.push("a < b <e", &mut out));
/// assert_eq!(out, "a < b ");
/// assert!(matcher.push("nd> c", &mut out));
/// assert_eq!(out, "a < b ");
/// # Ok::<(), sampler::Error>(())
/// ```
#[derive(Debug)]
pub struct StopMatcher {
    stops: Vec<String>,
    /// The longest end of the text so far that is the start of a stop string.
    held: String,
    stopped: bool,
}

impl StopMatcher {
    /// No stop strings is valid and lets all text through.
    ///
    /// There is no length limit. One character can cost time quadratic in the
    /// longest stop string, so limit the length of strings from a client.
    pub fn new(stops: Vec<String>) -> Result<Self, Error> {
        if stops.iter().any(String::is_empty) {
            return Err(Error::EmptyStopString);
        }
        // `held` is shorter than the longest stop string, and `push` adds one
        // character to it before it looks for a match.
        let longest = stops.iter().map(String::len).max().unwrap_or(0);
        #[expect(
            clippy::disallowed_methods,
            reason = "one character more than a string that is in memory"
        )]
        let held = String::with_capacity(longest + char::MAX.len_utf8());
        Ok(Self {
            stops,
            held,
            stopped: false,
        })
    }

    /// Takes the next piece of text and appends what can be released to `out`.
    ///
    /// Returns true once a stop string has matched. From then on, nothing is
    /// released. Only `out` can allocate.
    #[must_use = "true means that the text has ended"]
    pub fn push(&mut self, piece: &str, out: &mut String) -> bool {
        for c in piece.chars() {
            if self.stopped {
                break;
            }
            self.push_char(c, out);
        }
        self.stopped
    }

    /// Ends the stream and appends the text that was still held back to `out`.
    pub fn finish(&mut self, out: &mut String) {
        out.push_str(&self.held);
        self.held.clear();
    }

    fn push_char(&mut self, c: char, out: &mut String) {
        self.held.push(c);
        let held = self.held.as_str();

        // A stop string that ends here starts inside `held`, because all of it
        // but `c` was held back.
        let matched = self.stops.iter().filter(|s| held.ends_with(s.as_str()));
        if let Some(len) = matched.map(String::len).max() {
            self.stopped = true;
            self.release(self.held.len() - len, out);
            self.held.clear();
            return;
        }

        let is_start = |tail: &str| self.stops.iter().any(|s| s.starts_with(tail));
        let keep_from = held
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| held.get(i..).is_some_and(is_start))
            .unwrap_or(held.len());
        self.release(keep_from, out);
    }

    /// Moves the first `n` bytes of `held` to `out`.
    fn release(&mut self, n: usize, out: &mut String) {
        out.extend(self.held.drain(..n));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As for the sampler's buffers, this shows that the text held back is
    /// never regrown, not that nothing is allocated and freed.
    #[test]
    fn the_held_text_does_not_move_or_grow() {
        let mut matcher = StopMatcher::new(vec!["aaaaaaaé".to_owned(), "b".to_owned()]).unwrap();
        let before = (matcher.held.as_ptr(), matcher.held.capacity());
        assert!(before.1 > 0);
        let mut out = String::new();
        for piece in ["aaaaaaaaaaaaaaaaaaaa", "aaa", "🦀", "aaaaaaa", "🦀🦀"] {
            assert!(!matcher.push(piece, &mut out));
            assert_eq!((matcher.held.as_ptr(), matcher.held.capacity()), before);
        }
        assert_eq!(out, "aaaaaaaaaaaaaaaaaaaaaaa🦀aaaaaaa🦀🦀");
    }
}
