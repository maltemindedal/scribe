//! `scribe dump-logits`: run token ids through a model and write every
//! activation and all logits in the format `compare` reads, with the record of
//! the run that `accept` needs.

use std::error::Error;

use bench::dump::{self, Tensor};
use bench::evidence;
use gguf::GgufFile;
use model::Model;

const USAGE: &str = "usage: scribe dump-logits <MODEL> --ids <IDS> --dump-dir <DIR>";

struct Args {
    model: String,
    ids: Vec<u32>,
    dump_dir: String,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let (mut model, mut ids, mut dump_dir) = (None, None, None);
    while let Some(arg) = args.next() {
        let slot = match arg.as_str() {
            "--ids" => &mut ids,
            "--dump-dir" => &mut dump_dir,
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
    let (Some(model), Some(ids), Some(dump_dir)) = (model, ids, dump_dir) else {
        return Err(USAGE.to_owned());
    };
    Ok(Args {
        model,
        ids: parse_ids(&ids)?,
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

pub fn run(args: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let args = parse(args)?;
    let (model, model_sha256) = {
        let file = GgufFile::open(&args.model)?;
        (Model::load(file.bytes())?, bench::sha256::of(file.bytes()))
    };

    let mut tensors: Vec<(String, Tensor)> = Vec::new();
    let logits = model.forward(&args.ids, &mut |a| {
        let name = match a.layer {
            Some(layer) => format!("{}-{layer}", a.name),
            None => a.name.to_owned(),
        };
        let data = a.data.to_vec();
        tensors.push((name, Tensor { ne: a.ne, data }));
    })?;
    let ne = [model.n_vocab(), args.ids.len(), 1, 1];
    tensors.push(("logits".to_owned(), Tensor { ne, data: logits }));

    let named: Vec<(&str, &Tensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let run = evidence::Run {
        ids: &args.ids,
        model_sha256: &model_sha256,
        architecture: model.config().arch.name(),
        // `Model::forward` has one path: scalar kernels, `f32` K and V, one thread.
        mode: "scalar-f32",
        threads: 1,
    };
    dump::write(&args.dump_dir, &named)
        .and_then(|()| evidence::write(&args.dump_dir, &run))
        .map_err(|e| format!("{}: {e}", args.dump_dir))?;
    println!(
        "wrote {} activations and logits [{} x {}] to {}",
        tensors.len() - 1,
        model.n_vocab(),
        args.ids.len(),
        args.dump_dir
    );
    Ok(())
}
