//! The merge loop of byte-level BPE: of all adjacent pairs that can merge, the
//! one with the lowest rank merges, and of equal ranks the leftmost, until none
//! is left (`llm_tokenizer_bpe_session::tokenize` in llama.cpp).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::Merge;

/// The buffers of [`merge`](Self::merge), so that a word needs no new ones.
#[derive(Default)]
pub(crate) struct Scratch {
    symbols: Vec<Symbol>,
    /// The rank of a pair and the index of its left symbol, the smallest first.
    /// An entry stays when its pair changes, and is skipped when it comes up.
    queue: BinaryHeap<Reverse<(u32, usize)>>,
}

/// A token so far. A symbol that has merged into the one before it stays in
/// the list and is no longer linked.
struct Symbol {
    id: u32,
    /// Indices into the list, or one outside it at either end.
    prev: usize,
    next: usize,
    /// What this symbol and the next one become. It decides whether an entry of
    /// the queue is still true.
    merge: Option<Merge>,
}

impl Scratch {
    /// Merges one word, given as the token of each byte, and appends its tokens
    /// to `out`. The time is O(n log n) in the length of the word: a merge adds
    /// at most two entries to the queue and removes one.
    pub(crate) fn merge(
        &mut self,
        ids: impl Iterator<Item = u32>,
        lookup: impl Fn(u32, u32) -> Option<Merge>,
        out: &mut Vec<u32>,
    ) {
        self.symbols.clear();
        self.queue.clear();
        self.symbols.extend(ids.enumerate().map(|(at, id)| Symbol {
            id,
            prev: at.wrapping_sub(1),
            next: at + 1,
            merge: None,
        }));
        for left in 0..self.symbols.len() {
            self.look_up(left, &lookup);
        }

        while let Some(Reverse((rank, left))) = self.queue.pop() {
            let current = self.symbols[left].merge;
            let Some(merge) = current.filter(|merge| merge.rank == rank) else {
                continue;
            };
            let right = self.symbols[left].next;
            let after = self.symbols[right].next;
            self.symbols[right].merge = None;
            self.symbols[left].id = merge.id;
            self.symbols[left].next = after;
            if let Some(after) = self.symbols.get_mut(after) {
                after.prev = left;
            }
            self.look_up(self.symbols[left].prev, &lookup);
            self.look_up(left, &lookup);
        }

        // The first symbol has none before it to merge into.
        let mut next = self.symbols.first();
        while let Some(symbol) = next {
            out.push(symbol.id);
            next = self.symbols.get(symbol.next);
        }
    }

    /// Finds what the symbol at `left` and its next one become.
    fn look_up(&mut self, left: usize, lookup: impl Fn(u32, u32) -> Option<Merge>) {
        let Some(symbol) = self.symbols.get(left) else {
            return;
        };
        let right = self.symbols.get(symbol.next);
        let merge = right.and_then(|right| lookup(symbol.id, right.id));
        self.symbols[left].merge = merge;
        self.queue
            .extend(merge.map(|merge| Reverse((merge.rank, left))));
    }

    /// Gives back the memory of an unusually long word.
    pub(crate) fn release(&mut self) {
        const KEEP: usize = 4096;
        self.symbols.clear();
        self.symbols.shrink_to(KEEP);
        self.queue.clear();
        self.queue.shrink_to(KEEP);
    }

    /// Where the symbols are, and the capacity of both buffers.
    #[cfg(test)]
    pub(crate) fn buffers(&self) -> (usize, usize, usize) {
        let symbols = &self.symbols;
        (
            symbols.as_ptr().addr(),
            symbols.capacity(),
            self.queue.capacity(),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    const SIZE: usize = 1 << 20;

    /// The token `id` stands for a run of that many letters, so a merge adds
    /// the two and needs no table.
    fn run(left: u32, right: u32, rank: u32) -> Option<Merge> {
        Some(Merge {
            rank,
            id: left + right,
        })
    }

    /// Words of 1 MB on which a merge loop can be slow. The work is counted and
    /// not timed (ADR 0002): a pair is looked up once at the start and at most
    /// twice after each merge, and only a lookup adds to the queue. Doubling
    /// the word doubles the count and the memory.
    #[test]
    fn work_and_memory_are_linear_in_the_word() {
        type Rule = fn(u32, u32) -> Option<Merge>;
        /// The symbol at an index of a word of that size.
        type Letter = fn(usize, usize) -> u32;
        let rules: [(&str, Rule, Letter); 6] = [
            // One letter, whose runs double: a, aa, aaaa.
            ("doubling", |l, r| run(l, r, l).filter(|_| l == r), |_, _| 1),
            // The first run takes one letter at a time, so each merge makes
            // the next pair of the run and leaves the one after it.
            (
                "growing from the left",
                |l, r| run(l, r, u32::MAX - l).filter(|_| r == 1),
                |_, _| 1,
            ),
            // The last run takes the letter before it.
            (
                "growing from the right",
                |l, r| run(l, r, u32::MAX - r).filter(|_| l == 1 && r > 1),
                |i, size| 1 + u32::from(i == size - 1),
            ),
            // Every pair can merge and is in the queue, and each merge makes
            // one of them stale.
            ("one rank", |l, r| run(l, r, 0), |_, _| 1),
            // abab…, where 1 and 2 merge, and then the results.
            (
                "alternating",
                |l, r| run(l, r, l).filter(|_| l == r || (l, r) == (1, 2)),
                |i, _| 1 + (i % 2) as u32,
            ),
            ("no merge", |_, _| None, |_, _| 1),
        ];
        let check = |(name, rule, letter): (&str, Rule, Letter)| {
            let measure = |size: usize| {
                let lookups = Cell::new(0);
                let mut scratch = Scratch::default();
                let mut out = Vec::new();
                let lookup = |l, r| {
                    lookups.set(lookups.get() + 1);
                    // Here, so that quadratic work fails and does not run on.
                    assert!(
                        lookups.get() < 3 * size,
                        "{name}: over {} lookups",
                        3 * size
                    );
                    rule(l, r)
                };
                scratch.merge((0..size).map(|i| letter(i, size)), lookup, &mut out);
                let letters: u32 = (0..size).map(|i| letter(i, size)).sum();
                assert_eq!(out.iter().sum::<u32>(), letters, "{name}");
                assert!(scratch.symbols.capacity() <= 2 * size, "{name}");
                assert!(scratch.queue.capacity() <= 4 * size, "{name}");
                (out.len(), lookups.get())
            };
            let (tokens, lookups) = measure(SIZE);
            let (_, half) = measure(SIZE / 2);
            println!("{name}: {tokens} tokens, {lookups} lookups, {half} for half the word");
            assert!(
                lookups.abs_diff(2 * half) <= 64,
                "{name}: {lookups}, {half}"
            );
            assert_eq!(tokens, if name == "no merge" { SIZE } else { 1 }, "{name}");
        };
        std::thread::scope(|scope| {
            for rule in rules {
                scope.spawn(move || check(rule));
            }
        });
    }
}
