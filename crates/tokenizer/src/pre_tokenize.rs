//! Splits a text into the words that BPE merges inside of.
//!
//! A port of the state machines in llama.cpp's `src/unicode.cpp`
//! (`unicode_regex_split_custom_*`), which it picks by the regular expression
//! of the model. `docs/tokenizer.md` has the expressions. The comments below
//! quote the alternative that each step stands for, in the order in which the
//! expression tries them.

use crate::PreTokenizer;
use crate::unicode::{self, Class};

/// The words of `text`, in order. Together they are the whole text, and none
/// is empty.
///
/// llama.cpp calls this for each piece of ordinary text between two special
/// tokens ([`Vocab::partition`](crate::Vocab::partition)), so the end of such a
/// piece counts as the end of the text.
///
/// Nothing is allocated. Each character is read a small, fixed number of times,
/// whatever the text.
pub fn pre_tokenize(variant: PreTokenizer, text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let (word, after) = rest.split_at(first_word(variant, rest));
        rest = after;
        Some(word)
    })
}

/// The length in bytes of the first word of `text`, which must not be empty.
/// Where a word ends depends only on what follows its start.
fn first_word(variant: PreTokenizer, text: &str) -> usize {
    let text = Text(text);
    match variant {
        PreTokenizer::Qwen2 => line_breaking(text, 1, false),
        PreTokenizer::Qwen35 => line_breaking(text, 1, true),
        PreTokenizer::Llama3 => line_breaking(text, 3, false),
        PreTokenizer::Smollm => gpt2(text, true),
        PreTokenizer::Gpt2 => gpt2(text, false),
    }
}

/// `qwen2`, `qwen35` and `llama3`: digits go in groups of up to `max_digits`,
/// and a mark is a letter if `marks_are_letters`.
fn line_breaking(text: Text<'_>, max_digits: usize, marks_are_letters: bool) -> usize {
    let is_letter =
        |c: Char| c.class == Class::Letter || (marks_are_letters && c.class == Class::Mark);
    let is_other = |c: Char| !matches!(c.class, Class::Space | Class::Number) && !is_letter(c);
    let breaks_line = |c: Char| matches!(c.char, '\r' | '\n');

    // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
    if let Some(end) = contraction(text, |b| b.to_ascii_lowercase()) {
        return end;
    }
    let Some(first) = text.at(0) else {
        return 0;
    };
    // [^\r\n\p{L}\p{N}]?\p{L}+
    let takes_letters = !breaks_line(first) && first.class != Class::Number;
    if is_letter(first) || (takes_letters && text.at(first.end).is_some_and(is_letter)) {
        return text.skip(first.end, is_letter);
    }
    // \p{N}{1,3} or \p{N}
    if first.class == Class::Number {
        let mut digits = 1;
        return text.skip(first.end, |c| {
            digits += 1;
            c.class == Class::Number && digits <= max_digits
        });
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    let start = if first.char == ' ' { first.end } else { 0 };
    if text.at(start).is_some_and(is_other) {
        return text.skip(text.skip(start, is_other), breaks_line);
    }

    whitespace(text, breaks_line, |_| false)
}

/// `gpt-2`, and `smollm`, which first makes each digit a part of its own and
/// then splits the parts between them. So in `smollm` a digit ends the text.
fn gpt2(text: Text<'_>, split_digits: bool) -> usize {
    // 's|'t|'re|'ve|'m|'ll|'d
    if let Some(end) = contraction(text, |b| b) {
        return end;
    }
    let Some(first) = text.at(0) else {
        return 0;
    };
    let ends_part = |c: Char| split_digits && c.class == Class::Number;
    if ends_part(first) {
        return first.end;
    }
    //  ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+
    let kind = |c: Char| match c.class {
        Class::Mark => Class::Other,
        class => class,
    };
    let start = if first.char == ' ' { first.end } else { 0 };
    if let Some(c) = text.at(start)
        && c.class != Class::Space
        && !ends_part(c)
    {
        return text.skip(c.end, |next| kind(next) == kind(c));
    }

    whitespace(text, |_| false, ends_part)
}

/// Where the whitespace at the start of `text` ends. This reads the whole run,
/// even if the word is shorter. No run is read more than three times: as a whole,
/// again after its last line break, and its last character once more.
fn whitespace(
    text: Text<'_>,
    breaks_line: impl Fn(Char) -> bool,
    ends_part: impl Fn(Char) -> bool,
) -> usize {
    let mut last = 0;
    let mut end = 0;
    let mut after_line_break = None;
    let mut next = text.at(0);
    while let Some(c) = next.filter(|c| c.class == Class::Space) {
        (last, end) = (end, c.end);
        if breaks_line(c) {
            after_line_break = Some(end);
        }
        next = text.at(end);
    }
    if let Some(end) = after_line_break {
        // \s*[\r\n]+
        end
    } else if last > 0 && next.is_some_and(|c| !ends_part(c)) {
        // \s+(?!\S), which leaves the last character to what follows
        last
    } else {
        // \s+
        end
    }
}

/// The length of `'s`, `'t`, `'m`, `'d`, `'re`, `'ve` or `'ll` at the start.
/// llama.cpp folds with its table of lower-case letters, which gives these
/// letters for ASCII only, so U+017F is not an `s`.
fn contraction(text: Text<'_>, fold: impl Fn(u8) -> u8) -> Option<usize> {
    let letters = text.0.as_bytes().strip_prefix(b"'")?;
    let letter = |i: usize| letters.get(i).map(|&b| fold(b));
    match (letter(0)?, letter(1)) {
        (b's' | b't' | b'm' | b'd', _) => Some(2),
        (b'r' | b'v', Some(b'e')) | (b'l', Some(b'l')) => Some(3),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct Char {
    char: char,
    class: Class,
    /// Where the next character starts.
    end: usize,
}

#[derive(Clone, Copy)]
struct Text<'t>(&'t str);

impl Text<'_> {
    /// The character at byte `at`, or `None` at the end.
    fn at(self, at: usize) -> Option<Char> {
        #[cfg(test)]
        tests::READS.set(tests::READS.get() + 1);
        let char = self.0[at..].chars().next()?;
        Some(Char {
            char,
            class: unicode::class(char),
            end: at + char.len_utf8(),
        })
    }

    /// The end of the run from `at` on in which `pred` is true.
    fn skip(self, mut at: usize, mut pred: impl FnMut(Char) -> bool) -> usize {
        while let Some(c) = self.at(at).filter(|&c| pred(c)) {
            at = c.end;
        }
        at
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    thread_local! {
        /// How often [`Text::at`] was called. Every loop in this file reads
        /// through it, and one call takes constant time.
        pub(super) static READS: Cell<usize> = const { Cell::new(0) };
    }

    /// Texts of 1 MB on which a wrong look-ahead reads the same characters again
    /// and again. The work is counted and not timed (ADR 0002).
    #[test]
    fn work_is_linear_in_the_text() {
        const SIZE: usize = 1 << 20;
        let run = |unit: &str| unit.repeat(SIZE / unit.len());
        let texts = [
            ("letters", run("a")),
            ("spaces", run(" ")),
            ("digits", run("1")),
            ("line breaks", run("\n")),
            ("marks", run("\u{301}")),
            ("quotes", run("'")),
            ("spaces, then a letter", run(" ") + "a"),
            ("spaces, then a digit", run(" ") + "1"),
            ("line breaks, then a letter", run("\n") + "a"),
            (
                "a line break, spaces, then a letter",
                format!("\n{}a", run(" ")),
            ),
            ("punctuation, then line breaks", run("!") + &run("\n")),
            ("lines of spaces", run("  \n")),
            ("line breaks between spaces", run(" \n \t")),
            ("two spaces and a letter", run("  a")),
            ("two spaces and a digit", run("  1")),
            ("contractions", run("'re")),
            ("contractions cut short", run("'r")),
        ];
        let count = &|variant| {
            for (name, text) in &texts {
                READS.set(0);
                let chars = text.chars().count();
                let mut bytes = 0;
                for word in pre_tokenize(variant, text) {
                    bytes += word.len();
                    // Here, so that quadratic work fails and does not run on.
                    let reads = READS.get();
                    assert!(
                        reads <= 5 * chars,
                        "{variant:?}, {name}: {reads} reads after {bytes} of {} bytes",
                        text.len()
                    );
                }
                assert_eq!(bytes, text.len());
            }
        };
        // `READS` is of one thread.
        std::thread::scope(|scope| {
            for variant in [
                PreTokenizer::Qwen2,
                PreTokenizer::Qwen35,
                PreTokenizer::Llama3,
                PreTokenizer::Smollm,
                PreTokenizer::Gpt2,
            ] {
                scope.spawn(move || count(variant));
            }
        });
    }
}
