//! Report how a test dump differs from a reference dump. This is for finding a
//! difference, and never an acceptance decision: it checks neither where the
//! dumps came from nor the bounds of a profile. `accept` does.
//!
//! Usage: compare <REF_DIR> <TEST_DIR> [--perturb REL] [--max-kld X] [--max-max-kld X]
//!                [--min-same-top PCT]
//!
//! Says that it is a report. Then it prints NMSE and its band for every tensor
//! in both dumps, and mean KLD and same-top-token % for `logits`.
//! `--perturb REL` compares the reference with a perturbed copy of itself
//! (TEST_DIR is ignored and may be `-`), which is how the self-test shows the
//! check can fail. Exits 1 when an `index.tsv`
//! breaks a rule of the format (see [`bench::dump`]), a tensor is in the `bad`
//! band, a tensor cannot be read or holds a value that is not finite, a
//! reference tensor or the logits are missing from the test dump, the
//! reference is empty, or a `--max-kld` (mean), `--max-max-kld` (worst
//! position) or `--min-same-top` bound is broken. A dump without logits can be
//! compared as long as no such bound is given. Exits 2 on a usage error: the
//! KLD bounds are finite and at least 0, PCT is from 0 to 100, and REL is
//! finite. Same-top can flip on near-tied logits, so keep its bound below 100
//! when comparing different implementations.
#![forbid(unsafe_code)]

use std::process::ExitCode;

use bench::compare::{Band, compare};
use bench::dump::{Dump, Tensor};
use bench::kld::{kld, perturb};

const USAGE: &str = "usage: compare <REF_DIR> <TEST_DIR> [--perturb REL] [--max-kld X] [--max-max-kld X] [--min-same-top PCT]";
const KLD: &str = "a finite number that is at least 0";

struct Args {
    reference: String,
    test: String,
    perturb: Option<f32>,
    max_kld: Option<f64>,
    max_max_kld: Option<f64>,
    min_same_top: Option<f64>,
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut pos = Vec::new();
    let (mut perturb, mut max_kld, mut max_max_kld, mut min_same_top) = (None, None, None, None);
    while let Some(a) = it.next() {
        // No comparison with NaN is true, so a range also refuses NaN.
        let mut num = |min: f64, max: f64, what: &str| -> Result<f64, String> {
            it.next()
                .and_then(|v| v.parse().ok())
                .filter(|v| (min..=max).contains(v))
                .ok_or(format!("{a} needs {what}"))
        };
        match a.as_str() {
            "--perturb" => {
                let max = f64::from(f32::MAX);
                perturb = Some(num(-max, max, "a finite f32")? as f32);
            }
            "--max-kld" => max_kld = Some(num(0.0, f64::MAX, KLD)?),
            "--max-max-kld" => max_max_kld = Some(num(0.0, f64::MAX, KLD)?),
            "--min-same-top" => {
                min_same_top = Some(num(0.0, 100.0, "a percentage from 0 to 100")?);
            }
            "-h" | "--help" => return Err(USAGE.to_string()),
            _ if a.starts_with("--") => return Err(format!("unknown option {a}\n{USAGE}")),
            _ => pos.push(a),
        }
    }
    let [reference, test] = <[String; 2]>::try_from(pos).map_err(|_| USAGE.to_string())?;
    Ok(Args {
        reference,
        test,
        perturb,
        max_kld,
        max_max_kld,
        min_same_top,
    })
}

fn run(args: &Args) -> Result<bool, String> {
    let open = |side: &str, dir: &str| Dump::open(dir).map_err(|e| format!("{side} {e}"));
    let reference = open("reference", &args.reference)?;
    let test = if args.perturb.is_some() {
        None
    } else {
        Some(open("test", &args.test)?)
    };
    // The reference and test tensors `name`, or why they cannot be compared.
    let load = |name: &str| -> Result<(Tensor, Tensor), String> {
        let read = |side: &str, dump: &Dump| dump.read(name).map_err(|e| format!("{side} {e}"));
        let r = read("reference", &reference)?;
        let t = match (&test, args.perturb) {
            (_, Some(rel)) => Tensor {
                ne: r.ne,
                data: perturb(&r.data, rel),
            },
            (Some(t), None) if t.entry(name).is_some() => read("test", t)?,
            _ => return Err("missing from the test dump".to_string()),
        };
        if t.ne != r.ne {
            return Err(format!("shape {:?} != reference {:?}", t.ne, r.ne));
        }
        Ok((r, t))
    };

    println!(
        "report only: no acceptance profile was applied, so exit code 0 accepts nothing (see `accept`)"
    );
    let mut ok = true;
    if reference.entries.is_empty() {
        println!("reference dump {} is empty", args.reference);
        ok = false;
    }
    println!("{:<20} {:>12} {:>12}  band", "tensor", "max_abs", "nmse");
    for entry in reference.entries.iter().filter(|e| e.name != "logits") {
        let (r, t) = match load(&entry.name) {
            Ok(pair) => pair,
            Err(e) => {
                println!("{:<20} {e}", entry.name);
                ok = false;
                continue;
            }
        };
        let s = compare(&r.data, &t.data);
        let band = Band::of(s.nmse);
        ok &= band != Band::Bad;
        println!(
            "{:<20} {:>12.3e} {:>12.3e}  {}",
            entry.name,
            s.max_abs,
            s.nmse,
            band.describe()
        );
    }

    if reference.entry("logits").is_some() {
        let stats = load("logits")
            .and_then(|(r, t)| kld(&r.data, &t.data, r.ne[0]).map_err(|e| e.to_string()));
        let k = match stats {
            Ok(k) => k,
            Err(e) => {
                println!("logits: {e}");
                return Ok(false);
            }
        };
        println!(
            "logits: positions={} mean_kld={:.6e} max_kld={:.6e} same_top={:.2}%",
            k.positions, k.mean_kld, k.max_kld, k.same_top_pct
        );
        if let Some(max) = args.max_kld {
            let pass = k.mean_kld <= max;
            println!(
                "check mean_kld <= {max:e}: {}",
                if pass { "PASS" } else { "FAIL" }
            );
            ok &= pass;
        }
        if let Some(max) = args.max_max_kld {
            let pass = k.max_kld <= max;
            println!(
                "check max_kld <= {max:e}: {}",
                if pass { "PASS" } else { "FAIL" }
            );
            ok &= pass;
        }
        if let Some(min) = args.min_same_top {
            let pass = k.same_top_pct >= min;
            println!(
                "check same_top >= {min}%: {}",
                if pass { "PASS" } else { "FAIL" }
            );
            ok &= pass;
        }
    } else if args.max_kld.is_some() || args.max_max_kld.is_some() || args.min_same_top.is_some() {
        println!("logits: missing from the reference dump, so the KLD bounds cannot be checked");
        ok = false;
    }
    Ok(ok)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
