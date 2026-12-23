//! `scribe dump-logits`: run token ids through a model and print its largest
//! logits. With `--dump-dir` it also writes every activation and all logits in
//! the format `compare` reads, with the record of the run that `accept` needs.

use std::error::Error;
use std::io::{self, Write};

use bench::dump::Writer;
use bench::evidence;
use gguf::{GgufFile, GgufHeader};
use model::{Activation, Budget, Limits, Model, ModelConfig, OutputRows, Session, weight_bytes};

const USAGE: &str =
    "usage: scribe dump-logits <MODEL> --ids <IDS> [--all-positions] [--dump-dir <DIR>]";

/// The number of tokens printed for a position.
const TOP: usize = 5;

/// The most memory a run may take. Above the default of `model`, because the
/// logits of every position are in memory together.
const MAX_BYTES: u64 = 32 << 30;

struct Args {
    model: String,
    ids: Vec<u32>,
    all_positions: bool,
    dump_dir: Option<String>,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let (mut model, mut ids, mut dump_dir) = (None, None, None);
    let mut all_positions = false;
    while let Some(arg) = args.next() {
        let slot = match arg.as_str() {
            "--ids" => &mut ids,
            "--dump-dir" => &mut dump_dir,
            "--all-positions" => {
                if std::mem::replace(&mut all_positions, true) {
                    return Err(format!("{arg} is given twice\n{USAGE}"));
                }
                continue;
            }
            _ if arg.starts_with('-') => return Err(format!("unknown option '{arg}'\n{USAGE}")),
            _ => {
                if model.replace(arg).is_some() {
                    return Err(format!("more than one model\n{USAGE}"));
                }
                continue;
            }
        };
        let value = args
            .next()
            .ok_or_else(|| format!("{arg} needs a value\n{USAGE}"))?;
        if slot.replace(value).is_some() {
            return Err(format!("{arg} is given twice\n{USAGE}"));
        }
    }
    let (Some(model), Some(ids)) = (model, ids) else {
        return Err(USAGE.to_owned());
    };
    // An unset shell variable. It would write into the current directory.
    if dump_dir.as_deref() == Some("") {
        return Err(format!("--dump-dir needs a value\n{USAGE}"));
    }
    Ok(Args {
        model,
        ids: parse_ids(&ids)?,
        all_positions,
        dump_dir,
    })
}

/// Ids separated by commas or whitespace, so a `tokens.txt` can be passed as is.
fn parse_ids(text: &str) -> Result<Vec<u32>, String> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|id| !id.is_empty())
        .map(|id| {
            id.parse()
                .map_err(|_| format!("'{id}' is not a token id\n{USAGE}"))
        })
        .collect()
}

/// A session for exactly the tokens of `args`. A dump needs them in one chunk,
/// because it has one file per tensor.
fn limits(args: &Args) -> Limits {
    let n = args.ids.len().max(1);
    let mut limits = Limits {
        n_ctx: n,
        max_bytes: MAX_BYTES,
        ..Limits::default()
    };
    if args.dump_dir.is_some() {
        limits.n_batch = n;
    }
    if args.dump_dir.is_some() || args.all_positions {
        limits.logit_rows = n;
    }
    limits
}

pub fn run(args: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let args = parse(args)?;
    let limits = limits(&args);
    {
        // From the header alone, before the weights are read. While they are
        // copied, the file is in memory next to them.
        let header = GgufHeader::open(&args.model)?;
        let gguf = header.parsed()?;
        let file = std::fs::metadata(&args.model)?.len();
        let config = ModelConfig::from_gguf(&gguf)?;
        Budget::new(&config, weight_bytes(&gguf), &Limits { file, ..limits })?;
    }
    let (model, model_sha256) = {
        let file = GgufFile::open(&args.model)?;
        let model = Model::load(file.bytes())?;
        let dumping = args.dump_dir.is_some();
        (model, dumping.then(|| bench::sha256::of(file.bytes())))
    };
    let mut session = Session::new(&model, &limits)?;
    let rows = match limits.logit_rows {
        1 => OutputRows::Last,
        _ => OutputRows::All,
    };
    session.check(&args.ids, 0, rows)?;
    // Nobody reading stderr is no reason to stop.
    let _ = writeln!(io::stderr(), "memory: {}", session.budget());

    let (logits, wrote) = match (&args.dump_dir, &model_sha256) {
        (Some(dir), Some(sha256)) => {
            let (logits, activations) =
                dump(&mut session, &args.ids, sha256, dir).map_err(|e| format!("{dir}: {e}"))?;
            let (vocab, n) = (model.n_vocab(), args.ids.len());
            let wrote =
                format!("wrote {activations} activations and logits [{vocab} x {n}] to {dir}\n");
            (logits, wrote)
        }
        _ => (session.forward(&args.ids, 0, rows)?, String::new()),
    };

    // The rows are the last ones, and there can be only one.
    let rows = logits.chunks_exact(model.n_vocab());
    let rows = (args.ids.len() - rows.len()..).zip(rows);
    let first = match args.all_positions {
        true => 0,
        false => args.ids.len() - 1,
    };
    let rows = rows.skip_while(|(position, _)| *position < first);
    let mut out: String = rows.map(|(position, row)| line(position, row)).collect();
    out.push_str(&wrote);
    crate::print(&out)
}

/// Runs the model and writes each result as it is computed, because together
/// they can be larger than memory. Returns the logits and the number of activations.
fn dump<'s>(
    session: &'s mut Session,
    ids: &[u32],
    model_sha256: &str,
    dir: &str,
) -> Result<(&'s [f32], usize), Box<dyn Error>> {
    let model = session.model();
    let mut writer = Writer::create(dir)?;
    let mut activations = 0;
    // The pass cannot stop half way, so after an error it runs on for nothing.
    let mut written: io::Result<()> = Ok(());
    let logits = session.forward_traced(ids, 0, OutputRows::All, |a: Activation| {
        if written.is_ok() {
            let name = match a.layer {
                Some(layer) => format!("{}-{layer}", a.name),
                None => a.name.to_owned(),
            };
            written = writer.add(&name, a.ne, a.data);
            activations += 1;
        }
    })?;
    written?;
    writer.add("logits", [model.n_vocab(), ids.len(), 1, 1], logits)?;
    writer.finish()?;
    // The vector kernels, then whether an activation is quantised. K and V are
    // `f32`. A profile names one mode, so it refuses a dump of other kernels.
    let activations_in = match model.runs_q8_0() {
        true => "q8_0",
        false => "f32",
    };
    let run = evidence::Run {
        ids,
        model_sha256,
        architecture: model.config().arch.name(),
        mode: &format!("{}-{activations_in}", model.kernels().isa().name()),
        threads: 1,
    };
    evidence::write(dir, &run)?;
    Ok((logits, activations))
}

/// The position and its largest logits, separated by tabs. A NaN comes first,
/// so that it cannot be missed.
fn line(position: usize, row: &[f32]) -> String {
    let mut ids: Vec<usize> = (0..row.len()).collect();
    let order = |&a: &usize, &b: &usize| {
        let nan = row[b].is_nan().cmp(&row[a].is_nan());
        nan.then(row[b].total_cmp(&row[a])).then(a.cmp(&b))
    };
    if row.len() > TOP {
        ids.select_nth_unstable_by(TOP, order);
        ids.truncate(TOP);
    }
    ids.sort_unstable_by(order);
    let mut out = position.to_string();
    for id in ids {
        out.push_str(&format!("\t{id}:{:?}", row[id]));
    }
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_has_the_largest_logits_first_and_equal_ones_by_id() {
        let row = [0.5, 3.0, -1.0, 3.0, 2.25, 0.0, 1e-9];
        assert_eq!(line(7, &row), "7\t1:3.0\t3:3.0\t4:2.25\t0:0.5\t6:1e-9\n");
        assert_eq!(line(0, &[1.0, 2.0]), "0\t1:2.0\t0:1.0\n");
    }

    #[test]
    fn a_nan_comes_before_every_number() {
        let row = [f32::INFINITY, 1.0, -f32::NAN, 2.0, 3.0, 4.0];
        let want = "0\t2:NaN\t0:inf\t5:4.0\t4:3.0\t3:2.0\n";
        assert_eq!(line(0, &row), want);
    }
}
