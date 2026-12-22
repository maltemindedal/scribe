# 0005: Load weights into owned memory, with the mapping as an option

- **Status:** Accepted, built in
  [issue #86](https://github.com/maltemindedal/scribe/issues/86). Supplements
  [ADR 0004](0004-mapfile-and-safe-open.md). `GgufFile::open` is the owned
  read, with a default limit of 4 GiB, and `GgufFile::map` is the mapping.
  The [reference](../../reference/gguf-parser.md#opening-a-file) describes
  both. The text below is the decision as it was made.
- **Source:** [issue #99](https://github.com/maltemindedal/scribe/issues/99).
  The maintainer decided this on 2026-12-22.

## Context

[ADR 0004](0004-mapfile-and-safe-open.md) made `GgufFile::open` a safe
function and recorded that it is unsound in the strict sense: if something
else writes the file while it is mapped, safe code can hit undefined
behaviour. No code at the call site can prevent that.

`GgufFile` is `gguf`'s only type that opens a file by path, and it always
maps. `Gguf::parse` and `Gguf::tensor_bytes` do not need a mapping. They accept
any byte slice.

`Model::load` decodes F32 weights into owned vectors and does not keep the
file. Weights kept in their quantised form will need their bytes for as long
as the model lives, so who owns those bytes has to be settled first.

`memmap2` 0.9.12 added `MmapOptions::map_if_safe`, a safe function that maps
a file only when the kernel guarantees that it cannot change. Issue #86 first
asked for an evaluation of it.

## Decision

- Loading weights reads the file into an owned buffer by default. The read
  has a size limit, checked before anything is allocated, and the allocation
  is fallible. A file over the limit or a refused allocation is an error, not
  an abort. The limit is the real protection, because an operating system can
  grant more memory than it can back: on the machine below,
  `Vec::try_reserve_exact` granted 1000 GiB. The limit's value and the API are
  left to the implementation.
- Today's read-only private mapping stays as an explicit option. Its
  [file contract](../../../crates/mapfile/src/lib.rs) does not change, and a
  caller who picks the mapping accepts it.
- `map_if_safe` is not used. It cannot map a downloaded model file on macOS,
  and on Linux it cannot map an ordinary one:
  - On macOS it always fails. `memmap2` 0.9.12 implements the check only for
    Linux, Android and FreeBSD, and returns a "not supported" error on every
    other Unix target. Calling it on the pinned Qwen3 file on arm64 macOS
    returned that error.
  - On Linux and Android it accepts a memfd sealed against shrinking and
    writing, or a file with fs-verity enabled. On FreeBSD it accepts only the
    sealed memfd. `cargo xtask models fetch` writes an ordinary file, which is
    neither. This is from the source of 0.9.12. It was not run there.
  - Filling a sealed memfd from the model file is itself a full copy, so it
    has the memory cost of the owned buffer and works on fewer targets.
- Reconsider the default when models approach the size of memory. An owned
  buffer and the page cache can briefly hold the file twice.

## Measured read times

The file is the pinned [Qwen3-0.6B-Q8_0](../../../MODELS.md), 639,446,688
bytes. Times are in milliseconds, over 40 runs per row.

| Page cache | Method | Median | Min | Quartiles | Max |
|---|---|---|---|---|---|
| Cold | Owned read | 63.9 | 60.5 | 62.8 to 64.7 | 66.3 |
| Cold | Mapping, one byte per page | 206.5 | 199.8 | 203.9 to 209.9 | 336.3 |
| Warm | Owned read | 48.2 | 47.2 | 47.7 to 48.9 | 52.0 |
| Warm | Mapping, one byte per page | 17.7 | 17.2 | 17.5 to 18.0 | 19.5 |

With a warm cache the owned read took about 30 ms longer than touching the
mapping. With a cold cache it took about a third of the time of faulting the
mapping in page by page. The mapping had no read-ahead advice, so the cold
rows do not show the fastest that a mapping can be.

The cost is memory. After every cold run the whole file was in the page cache,
whichever method read it. The mapping used those pages, and its process had a
peak footprint of 1.6 MiB. The owned read added its own copy, with a peak
footprint of 611 MiB, so the file was in memory twice instead of once.

- **Machine:** MacBook Pro (`Mac17,8`), Apple M5 Pro, 24 GiB, on mains power,
  macOS 27.3 (26C62), internal SSD, APFS. Measured on 2026-12-22 with a
  program built by rustc 1.100.1 with `-O`.
- **Conditions:** no build or test was running, and the CPU was at least 97%
  idle before and after. Endpoint protection software was active, which can
  slow file reads. The runs are two sets of 20, one straight after the other.
  Their medians differ by at most 2.2 ms.
- **Owned read:** open, reserve the file's length with
  `Vec::try_reserve_exact`, then `read_to_end`.
- **Mapping:** open, map read-only and private, then read one byte of every
  16 KiB page in file order, with no advice to the kernel.
- **Runs:** each run is a new process, timed from before the open until the
  last byte is available. The order of the four cases is reversed on every
  other round.
- **Cold:** `msync` with `MS_INVALIDATE` drops the file from the page cache.
  Before each run `mincore` must report no resident page, and the process must
  then be charged with reading the whole file from the drive.
- **Warm:** the file is read once first. `mincore` must report every page
  resident, and the process must read nothing from the drive.

The cold rows empty the page cache only. A cache inside the drive is not
controlled, and the same blocks are read in every run. The numbers describe
one machine and one file. They time getting the bytes into memory, not
parsing or inference. The program that made them is not in the repository.
They are a record, not a target: CI does not measure speed
([ADR 0002](0002-correctness-only-ci.md)).

## Consequences

- Until #86 lands nothing changes: `GgufFile::open` maps, and its file
  contract applies.
- With owned storage, writing or truncating the file after the read cannot
  affect the loaded weights. A write during the read can still leave a mix of
  old and new bytes. That can give wrong weights, but not undefined behaviour,
  because the buffer does not change once it is borrowed. Truncation during
  the read gives fewer bytes than expected, which the implementation has to
  treat as an error. The mapping keeps its file contract.
- An owned load needs free memory for the whole file, and always reads all of
  it. The mapping reads pages when they are first used, and uses the page
  cache's copy instead of its own.
- Work that needs only bytes does not wait for #86, because the parser
  accepts any slice.
