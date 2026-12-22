//! The acceptance gate: checks that two dumps are the evidence a
//! [`Profile`] asks for, then scores them against its bounds.
//!
//! Each side is a directory with one dump per case, named by its number of
//! positions. Every case is checked and read before the first one is scored.
//! Every position of every tensor is scored on its own, so that one wrong
//! position cannot hide in an average. A NaN or infinity in a scored tensor of
//! the test dump is a wrong result and fails where it is. In the reference it is
//! refused.

use std::fmt;
use std::path::Path;

use crate::compare::compare;
use crate::dump::{Dump, DumpError, Tensor};
use crate::evidence::{self, Evidence};
use crate::kld::{KldStats, kld};
use crate::profile::{Case, Expected, Profile};

/// `BUILD_INFO` keys that are recorded in the report and not constrained: the
/// compiler, the target, the instruction set and the threads of each side.
const REFERENCE_RECORDS: [&str; 4] = ["compiler", "host", "system_info", "threads"];
const TEST_RECORDS: [&str; 4] = ["compiler", "target", "isa", "threads"];

/// Evidence that is missing or not what the profile asks for. Nothing was
/// decided about the numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub case: usize,
    /// `reference` or `test`.
    pub side: &'static str,
    pub reason: String,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "case {}: {}: {}", self.case, self.side, self.reason)
    }
}

impl std::error::Error for Refusal {}

/// A measured value past its bound.
#[derive(Debug, Clone, PartialEq)]
pub struct Failure {
    pub case: usize,
    pub tensor: String,
    /// The number at the end of the tensor's name. The final norm and the
    /// logits have none.
    pub layer: Option<usize>,
    /// `None` for a mean over all positions.
    pub position: Option<usize>,
    pub metric: &'static str,
    pub measured: f64,
    pub bound: f64,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "case {}, tensor {}", self.case, self.tensor)?;
        if let Some(layer) = self.layer {
            write!(f, " (layer {layer})")?;
        }
        match self.position {
            Some(position) => write!(f, ", position {position}")?,
            None => write!(f, ", all positions")?,
        }
        write!(
            f,
            ": {} is {:?}, the bound is {:?}",
            self.metric, self.measured, self.bound
        )
    }
}

/// The result of a comparison that was scored.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// What was compared and the worst values, one item per line.
    pub lines: Vec<String>,
    /// The first bound that was broken, in the order the values are computed.
    /// `None` means accepted.
    pub failure: Option<Failure>,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for line in &self.lines {
            writeln!(f, "{line}")?;
        }
        if let Some(failure) = &self.failure {
            writeln!(f, "first failure: {failure}")?;
        }
        Ok(())
    }
}

/// Compares the dumps in `reference` and `test` under `profile`.
pub fn run(profile: &Profile, reference: &Path, test: &Path) -> Result<Report, Refusal> {
    let mut report = Report {
        lines: Vec::new(),
        failure: None,
    };
    let mut checked = Vec::new();
    for case in &profile.cases {
        let r = Side::reference(profile, case, reference)?;
        let t = Side::test(profile, case, test, &r.evidence.ids)?;
        for side in [&r, &t] {
            report.lines.push(side.describe());
        }
        let unscored = t.outside(&profile.tensors);
        if !unscored.is_empty() {
            report.lines.push(format!(
                "case {}: test: not in the profile and not scored: {}",
                case.positions,
                unscored.join(" ")
            ));
        }
        checked.push((r, t));
    }
    for (r, t) in &checked {
        let tensors = r.tensors.iter().zip(&t.tensors);
        for (expected, (r, t)) in profile.tensors.iter().zip(tensors) {
            score(profile, expected, r, t, &mut report);
        }
    }
    Ok(report)
}

/// One side of one case, after its evidence was checked.
struct Side {
    case: usize,
    name: &'static str,
    records: [&'static str; 4],
    evidence: Evidence,
    /// The tensors of the profile, in its order.
    tensors: Vec<Tensor>,
}

impl Side {
    fn reference(profile: &Profile, case: &Case, dir: &Path) -> Result<Side, Refusal> {
        let mut side = Side::open("reference", REFERENCE_RECORDS, case, dir)?;
        side.check(&profile.reference, &profile.tensors)?;
        if let Some(name) = side.outside(&profile.tensors).first() {
            return Err(side.refuse(format!("the profile has no bound for the tensor {name}")));
        }
        side.load(&profile.tensors, Dump::read)?;
        // Last, because the checks above say what is wrong and this cannot.
        if side.evidence.sums_sha256 != case.reference_sha256 {
            return Err(side.refuse(format!(
                "SHA256SUMS has the SHA-256 {}, the profile needs {}",
                side.evidence.sums_sha256, case.reference_sha256
            )));
        }
        Ok(side)
    }

    fn test(profile: &Profile, case: &Case, dir: &Path, ids: &[u32]) -> Result<Side, Refusal> {
        let mut side = Side::open("test", TEST_RECORDS, case, dir)?;
        side.check(&profile.test, &profile.tensors)?;
        let pairs = side.evidence.ids.iter().zip(ids);
        if let Some((i, (test, reference))) = pairs.enumerate().find(|(_, (t, r))| t != r) {
            return Err(side.refuse(format!(
                "token id {i} is {test}, the reference ran {reference}"
            )));
        }
        side.load(&profile.tensors, Dump::read_any)?;
        Ok(side)
    }

    fn open(
        name: &'static str,
        records: [&'static str; 4],
        case: &Case,
        dir: &Path,
    ) -> Result<Side, Refusal> {
        let case = case.positions;
        let evidence = evidence::read(dir.join(case.to_string())).map_err(|e| Refusal {
            case,
            side: name,
            reason: e.to_string(),
        })?;
        Ok(Side {
            case,
            name,
            records,
            evidence,
            tensors: Vec::new(),
        })
    }

    fn refuse(&self, reason: String) -> Refusal {
        Refusal {
            case: self.case,
            side: self.name,
            reason,
        }
    }

    /// The value of a `BUILD_INFO` key. An empty one counts as missing.
    fn info(&self, key: &str) -> Option<&str> {
        let value = self.evidence.info.get(key)?;
        (!value.is_empty()).then_some(value.as_str())
    }

    fn check(&self, fixed: &[(String, String)], tensors: &[Expected]) -> Result<(), Refusal> {
        for (key, want) in fixed {
            match self.info(key) {
                Some(value) if value == want => {}
                Some(value) => {
                    return Err(self.refuse(format!("{key} is `{value}`, not `{want}`")));
                }
                None => {
                    return Err(self.refuse(format!(
                        "BUILD_INFO has no {key}, the profile needs `{want}`"
                    )));
                }
            }
        }
        for key in self.records {
            let value = self
                .info(key)
                .ok_or_else(|| self.refuse(format!("BUILD_INFO has no {key}")))?;
            if key == "threads" && !value.parse().is_ok_and(|n: usize| n > 0) {
                return Err(self.refuse(format!("threads is `{value}`, not a number above 0")));
            }
        }
        let ids = self.evidence.ids.len();
        if ids != self.case {
            return Err(self.refuse(format!("tokens.txt has {ids} ids, not {}", self.case)));
        }
        for t in tensors {
            let entry = self
                .evidence
                .dump
                .entry(&t.name)
                .ok_or_else(|| self.refuse(format!("there is no tensor {}", t.name)))?;
            let ne = [t.width, self.case, 1, 1];
            if entry.ne != ne || entry.ggml_type != t.ggml_type {
                return Err(self.refuse(format!(
                    "{} is {} {:?}, not {} {ne:?}",
                    t.name, entry.ggml_type, entry.ne, t.ggml_type
                )));
            }
        }
        Ok(())
    }

    fn describe(&self) -> String {
        let mut out = format!("case {}: {}:", self.case, self.name);
        for key in self.records {
            out.push_str(&format!(" {key}={}", self.info(key).unwrap_or_default()));
        }
        out.push_str(&format!(" SHA256SUMS={}", self.evidence.sums_sha256));
        out
    }

    /// The names in the dump that the profile does not have.
    fn outside(&self, tensors: &[Expected]) -> Vec<&str> {
        let names = self.evidence.dump.entries.iter().map(|e| e.name.as_str());
        names
            .filter(|name| !tensors.iter().any(|t| t.name == *name))
            .collect()
    }

    fn load(
        &mut self,
        tensors: &[Expected],
        read: impl Fn(&Dump, &str) -> Result<Tensor, DumpError>,
    ) -> Result<(), Refusal> {
        for t in tensors {
            let tensor = read(&self.evidence.dump, &t.name);
            let tensor = tensor.map_err(|e| self.refuse(e.to_string()))?;
            self.tensors.push(tensor);
        }
        Ok(())
    }
}

/// The largest value so far and its position. The first NaN stays.
#[derive(Clone, Copy, Default)]
struct Worst {
    value: f64,
    position: usize,
}

impl Worst {
    fn add(&mut self, value: f64, position: usize) {
        if !self.value.is_nan() && (value.is_nan() || value > self.value) {
            *self = Worst { value, position };
        }
    }
}

impl fmt::Display for Worst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.3e} (position {})", self.value, self.position)
    }
}

/// Scores one tensor of one case, position by position.
fn score(profile: &Profile, expected: &Expected, r: &Tensor, t: &Tensor, report: &mut Report) {
    let (name, width, bounds) = (&expected.name, expected.width, &profile.bounds);
    let case = r.ne[1];
    let mut check = |position, metric, measured: f64, bound: f64, pass: bool| {
        if !pass && report.failure.is_none() {
            report.failure = Some(Failure {
                case,
                tensor: name.clone(),
                layer: name.rsplit_once('-').and_then(|(_, n)| n.parse().ok()),
                position,
                metric,
                measured,
                bound,
            });
        }
    };
    let rows = || {
        let test = t.data.chunks_exact(width);
        r.data.chunks_exact(width).zip(test).enumerate()
    };
    let (mut nmse, mut max_abs) = (Worst::default(), Worst::default());
    for (position, (r, t)) in rows() {
        let s = compare(r, t);
        nmse.add(s.nmse, position);
        max_abs.add(s.max_abs, position);
        for (metric, value, bound) in [
            ("nmse", s.nmse, bounds.nmse),
            ("max_abs", s.max_abs, bounds.max_abs),
        ] {
            // False for NaN, so a NaN fails.
            check(Some(position), metric, value, bound, value <= bound);
        }
    }
    let mut line = format!("case {case}: {name}: nmse={nmse} max_abs={max_abs}");

    if name == "logits" {
        // The shapes were checked, so the only error is a test value that is
        // not finite. As NaN it is past every bound.
        let stats = |reference: &[f32], test: &[f32]| {
            kld(reference, test, width).unwrap_or(KldStats {
                positions: test.len() / width,
                mean_kld: f64::NAN,
                max_kld: f64::NAN,
                same_top_pct: f64::NAN,
            })
        };
        let mut max_kld = Worst::default();
        let mut first_other_top = None;
        for (position, (r, t)) in rows() {
            let k = stats(r, t);
            max_kld.add(k.max_kld, position);
            if k.same_top_pct != 100.0 {
                first_other_top = first_other_top.or(Some(position));
            }
            let (value, bound) = (k.max_kld, bounds.max_kld);
            check(Some(position), "max_kld", value, bound, value <= bound);
        }
        let all = stats(&r.data, &t.data);
        let (value, bound) = (all.mean_kld, bounds.mean_kld);
        check(None, "mean_kld", value, bound, value <= bound);
        let (value, bound) = (all.same_top_pct, bounds.min_same_top);
        check(
            first_other_top,
            "min_same_top",
            value,
            bound,
            value >= bound,
        );
        line.push_str(&format!(
            " max_kld={max_kld} mean_kld={:.3e} same_top={:.2}%",
            all.mean_kld, all.same_top_pct
        ));
    }
    report.lines.push(line);
}
