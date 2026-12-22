//! Decide whether a test dump is accepted under a published profile.
//!
//! Usage: accept <PROFILE> <VERSION> <REF_DIR> <TEST_DIR>
//!
//! REF_DIR and TEST_DIR hold one dump per case of the profile, in a directory
//! named by the number of positions. The profile fixes what both must be made
//! of and bounds every metric (see [`bench::profile`]). There is no way to run
//! this without one; `compare` prints a report without a decision.
//!
//! Exits 0 and ends with `ACCEPTED by ...` only when all evidence is there and
//! every value is within its bound. Exits 1 when evidence is refused, a bound
//! is broken or the profile is not published, and 2 on a usage error.
#![forbid(unsafe_code)]

use std::error::Error;
use std::path::Path;
use std::process::ExitCode;

use bench::accept;
use bench::profile::{self, Profile};

const USAGE: &str = "usage: accept <PROFILE> <VERSION> <REF_DIR> <TEST_DIR>";

fn run([name, version, reference, test]: &[String; 4]) -> Result<bool, Box<dyn Error>> {
    let published = profile::find(name, version)?;
    let profile = Profile::parse(published.text)?;
    println!(
        "profile {name} version {version}, SHA-256 {}",
        published.sha256()
    );
    let report = accept::run(&profile, Path::new(reference), Path::new(test))?;
    let accepted = report.failure.is_none();
    let verdict = if accepted { "ACCEPTED" } else { "REJECTED" };
    print!("{report}");
    println!("{verdict} by {name} version {version}");
    Ok(accepted)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Ok(args) = <[String; 4]>::try_from(args) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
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
