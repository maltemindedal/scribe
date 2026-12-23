//! Acceptance profiles: what a comparison must be made of, and the bounds that
//! decide it.
//!
//! A profile is a text file of `key = value` lines. An empty line and a line
//! that starts with `#` are skipped. Every key is used at most once:
//!
//! | Key | Value |
//! |---|---|
//! | `format` | `1` for a llama.cpp reference, `2` for a Hugging Face `transformers` one. |
//! | `profile`, `version` | The name and version that `accept` is given. |
//! | `reference.KEY`, `test.KEY` | The exact value of `KEY` in that side's `BUILD_INFO`. |
//! | `case.N` | The SHA-256 of `N/SHA256SUMS` in the reference, for a run of `N` positions. |
//! | `tensor.NAME` | The ggml type and `ne0` of a tensor, in the order they are computed. In format 2 also `ne0,ne1`, for a tensor with one row per head. |
//! | `bound.METRIC` | `nmse`, `max_abs`, `max_kld`, `mean_kld` and `min_same_top`. |
//! | `bound.near_tie` | Required in format 2, optional in format 1. Another top token is excused where the reference puts it less than this below its own. |
//!
//! The formats differ in the `reference` keys they require, in tensors with
//! heads and in whether `near_tie` is required.
//!
//! A value the two sides may differ in is one the profile gives twice, once
//! for each side. So `reference.model_sha256` and `test.model_sha256` differ
//! only in a profile that was reviewed for different weight files.

use std::fmt;

/// A profile that `accept` can be asked for.
#[derive(Debug)]
pub struct Published {
    pub name: &'static str,
    pub version: u32,
    pub text: &'static str,
}

/// Every published profile. An entry and its file never change, so that an
/// earlier verdict can be repeated. A new bound is a new version.
pub const PUBLISHED: &[Published] = &[
    Published {
        name: "tiny-llama-f32",
        version: 1,
        text: include_str!("../profiles/tiny-llama-f32-1.txt"),
    },
    Published {
        name: "qwen3-0.6b-f32",
        version: 1,
        text: include_str!("../profiles/qwen3-0.6b-f32-1.txt"),
    },
    Published {
        name: "qwen3-0.6b-q8_0",
        version: 1,
        text: include_str!("../profiles/qwen3-0.6b-q8_0-1.txt"),
    },
];

impl Published {
    /// The SHA-256 of the profile's text.
    pub fn sha256(&self) -> String {
        crate::sha256::of(self.text.as_bytes())
    }
}

/// One checked profile.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    pub name: String,
    pub version: u32,
    /// `BUILD_INFO` keys and their exact values, per side.
    pub reference: Vec<(String, String)>,
    pub test: Vec<(String, String)>,
    pub cases: Vec<Case>,
    pub tensors: Vec<Expected>,
    pub bounds: Bounds,
}

/// One run that both sides must have done.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    pub positions: usize,
    /// The SHA-256 of the reference's `SHA256SUMS`, which fixes every file in it.
    pub reference_sha256: String,
}

/// A tensor that must be scored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expected {
    pub name: String,
    pub ggml_type: String,
    /// `ne0`.
    pub width: usize,
    /// `ne1` of a tensor with one row per head. The next dimension is the
    /// number of positions.
    pub heads: Option<usize>,
}

impl Expected {
    /// The shape of a run of `positions`.
    pub fn ne(&self, positions: usize) -> [usize; 4] {
        match self.heads {
            None => [self.width, positions, 1, 1],
            Some(heads) => [self.width, heads, positions, 1],
        }
    }

    /// The number of values per position.
    pub fn values(&self) -> usize {
        self.width * self.heads.unwrap_or(1)
    }
}

/// The bounds of every metric. A value on the bound passes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    /// Per position of each tensor.
    pub nmse: f64,
    /// Per position of each tensor.
    pub max_abs: f64,
    /// Per position of the logits.
    pub max_kld: f64,
    /// Over all positions of the logits.
    pub mean_kld: f64,
    /// Percentage of positions whose top token agrees.
    pub min_same_top: f64,
    /// A position whose top token differs still counts as agreeing when the
    /// reference logit of the other token is less than this below the largest.
    /// `None` excuses nothing. Only format 1 can leave it out.
    pub near_tie: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileError(String);

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "profile: {}", self.0)
    }
}

impl std::error::Error for ProfileError {}

/// The published profile with exactly this name and version.
pub fn find(name: &str, version: &str) -> Result<&'static Published, ProfileError> {
    PUBLISHED
        .iter()
        .find(|p| p.name == name && p.version.to_string() == version)
        .ok_or_else(|| {
            let known: Vec<String> = PUBLISHED
                .iter()
                .map(|p| format!("{} {}", p.name, p.version))
                .collect();
            ProfileError(format!(
                "there is no `{name}` version {version}; the published profiles are: {}",
                known.join(", ")
            ))
        })
}

/// The keys of one side that every profile must fix.
const LLAMA_CPP_KEYS: &[&str] = &["llama_cpp_commit", "llama_args", "model_sha256"];
const TRANSFORMERS_KEYS: &[&str] = &["transformers", "torch", "config_sha256", "model_sha256"];
const TEST_KEYS: &[&str] = &["engine", "architecture", "mode", "model_sha256"];

/// llama.cpp flags whose default changes the numbers and is not recorded in
/// `BUILD_INFO`, so a profile has to name them.
const KV_FLAGS: &[&str] = &["-ctk", "-ctv", "-fa"];

/// The one way `transformers` may have run. Its bf16 path differs from `f32` by
/// about 1e-2 relative, so even a perfect engine would not agree with it.
const TRANSFORMERS_RUN: &[(&str, &str)] = &[
    ("engine", "transformers"),
    ("dtype", "float32"),
    ("attn_implementation", "eager"),
];

impl Profile {
    pub fn parse(text: &str) -> Result<Profile, ProfileError> {
        let fields = Fields::parse(text)?;
        let transformers = match fields.get("format")? {
            "1" => false,
            "2" => true,
            format => {
                return Err(ProfileError(format!(
                    "format `{format}` is not supported, only `1` and `2`"
                )));
            }
        };
        let name = fields.get("profile")?.to_owned();
        let version = fields.get("version")?;
        let version = version.parse().ok().filter(|v| *v > 0).ok_or_else(|| {
            ProfileError(format!(
                "`version` needs a whole number that is at least 1, not `{version}`"
            ))
        })?;

        let reference = if transformers {
            fields.check_transformers()?;
            fields.side("reference.", TRANSFORMERS_KEYS)?
        } else {
            fields.check_kv_flags()?;
            fields.side("reference.", LLAMA_CPP_KEYS)?
        };
        let test = fields.side("test.", TEST_KEYS)?;

        let mut cases = Vec::new();
        for (key, positions, digest) in fields.under("case.") {
            let positions = positions
                .parse()
                .ok()
                .filter(|n: &usize| *n > 0 && n.to_string() == positions)
                .ok_or_else(|| {
                    ProfileError(format!(
                        "`{key}` needs a number of positions that is at least 1"
                    ))
                })?;
            check_digest(key, digest)?;
            cases.push(Case {
                positions,
                reference_sha256: digest.to_owned(),
            });
        }
        if cases.is_empty() {
            return Err(ProfileError("there is no `case.<positions>`".to_owned()));
        }

        // Without logits there would be nothing for three of the bounds.
        fields.get("tensor.logits")?;
        let mut tensors = Vec::new();
        for (key, name, value) in fields.under("tensor.") {
            let (ggml_type, (width, heads)) = value
                .split_once(' ')
                .and_then(|(t, dims)| Some((t, parse_dims(dims, transformers)?)))
                .ok_or_else(|| {
                    ProfileError(format!("`{key}` needs a type and a width, not `{value}`"))
                })?;
            tensors.push(Expected {
                name: name.to_owned(),
                ggml_type: ggml_type.to_owned(),
                width,
                heads,
            });
        }

        let bounds = Bounds {
            nmse: fields.bound("nmse", f64::MAX)?,
            max_abs: fields.bound("max_abs", f64::MAX)?,
            max_kld: fields.bound("max_kld", f64::MAX)?,
            mean_kld: fields.bound("mean_kld", f64::MAX)?,
            min_same_top: fields.bound("min_same_top", 100.0)?,
            near_tie: match (transformers, fields.get("bound.near_tie")) {
                (false, Err(_)) => None,
                _ => Some(fields.bound("near_tie", f64::MAX)?),
            },
        };
        Ok(Profile {
            name,
            version,
            reference,
            test,
            cases,
            tensors,
            bounds,
        })
    }
}

/// `ne0`, or `ne0,ne1` where `heads` allows it.
fn parse_dims(text: &str, heads: bool) -> Option<(usize, Option<usize>)> {
    let positive = |s: &str| s.parse().ok().filter(|n: &usize| *n > 0);
    match text.split_once(',') {
        Some((width, count)) if heads => {
            let (width, count) = (positive(width)?, positive(count)?);
            width.checked_mul(count)?;
            Some((width, Some(count)))
        }
        _ => Some((positive(text)?, None)),
    }
}

fn check_digest(key: &str, value: &str) -> Result<(), ProfileError> {
    if crate::sha256::is_digest(value) {
        return Ok(());
    }
    Err(ProfileError(format!(
        "`{key}` needs 64 lowercase hex digits, not `{value}`"
    )))
}

/// The lines of a profile, in file order.
struct Fields<'a>(Vec<Field<'a>>);

struct Field<'a> {
    line: usize,
    key: &'a str,
    value: &'a str,
}

impl<'a> Fields<'a> {
    fn parse(text: &'a str) -> Result<Self, ProfileError> {
        let mut fields: Vec<Field> = Vec::new();
        for (i, raw) in text.lines().enumerate() {
            let (line, raw) = (i + 1, raw.trim());
            if raw.is_empty() || raw.starts_with('#') {
                continue;
            }
            let at = |e: String| ProfileError(format!("line {line}: {e}"));
            let (key, value) = raw
                .split_once('=')
                .map(|(k, v)| (k.trim(), v.trim()))
                .ok_or_else(|| at(format!("expected `key = value`, got `{raw}`")))?;
            if value.is_empty() {
                return Err(at(format!("`{key}` has no value")));
            }
            if let Some(first) = fields.iter().find(|f| f.key == key) {
                let first = first.line;
                return Err(at(format!("`{key}` is already set on line {first}")));
            }
            if !is_known(key) {
                return Err(ProfileError(format!("unknown key `{key}`")));
            }
            fields.push(Field { line, key, value });
        }
        Ok(Fields(fields))
    }

    fn get(&self, key: &str) -> Result<&'a str, ProfileError> {
        self.0
            .iter()
            .find(|f| f.key == key)
            .map(|f| f.value)
            .ok_or_else(|| ProfileError(format!("`{key}` is missing")))
    }

    /// The whole key, the part after `prefix` and the value of each match.
    fn under(&self, prefix: &str) -> impl Iterator<Item = (&'a str, &'a str, &'a str)> {
        self.0
            .iter()
            .filter_map(move |f| Some((f.key, f.key.strip_prefix(prefix)?, f.value)))
    }

    /// The llama.cpp flags in [`KV_FLAGS`] each have one value.
    fn check_kv_flags(&self) -> Result<(), ProfileError> {
        let args = self.get("reference.llama_args")?;
        for flag in KV_FLAGS {
            let words: Vec<&str> = args.split_whitespace().collect();
            let values: Vec<&str> = (words.iter().zip(1..))
                .filter(|(word, _)| *word == flag)
                .map(|(_, next)| words.get(next).copied().unwrap_or("-"))
                .collect();
            // With `auto` llama.cpp decides, and of two values it takes the last.
            if !matches!(values[..], [value] if value != "auto" && !value.starts_with('-')) {
                return Err(ProfileError(format!(
                    "`reference.llama_args` does not fix {flag} to one value"
                )));
            }
        }
        Ok(())
    }

    /// The reference is an eager `f32` run, with the config it used.
    fn check_transformers(&self) -> Result<(), ProfileError> {
        for (key, want) in TRANSFORMERS_RUN {
            let key = format!("reference.{key}");
            let value = self.get(&key)?;
            if value != *want {
                return Err(ProfileError(format!(
                    "`{key}` must be `{want}` in format 2, not `{value}`"
                )));
            }
        }
        const CONFIG: &str = "reference.config_sha256";
        check_digest(CONFIG, self.get(CONFIG)?)
    }

    fn side(&self, prefix: &str, required: &[&str]) -> Result<Vec<(String, String)>, ProfileError> {
        for key in required {
            self.get(&format!("{prefix}{key}"))?;
        }
        let digest = format!("{prefix}model_sha256");
        check_digest(&digest, self.get(&digest)?)?;
        Ok(self
            .under(prefix)
            .map(|(_, key, value)| (key.to_owned(), value.to_owned()))
            .collect())
    }

    fn bound(&self, metric: &str, max: f64) -> Result<f64, ProfileError> {
        let key = format!("bound.{metric}");
        let value = self.get(&key)?;
        // No comparison with NaN is true, so the range also refuses NaN.
        value
            .parse()
            .ok()
            .filter(|v| (0.0..=max).contains(v))
            .ok_or_else(|| {
                let what = if max == 100.0 {
                    "a percentage from 0 to 100"
                } else {
                    "a finite number that is at least 0"
                };
                ProfileError(format!("`{key}` needs {what}, not `{value}`"))
            })
    }
}

fn is_known(key: &str) -> bool {
    const PLAIN: &[&str] = &["format", "profile", "version"];
    const BOUNDS: &[&str] = &[
        "nmse",
        "max_abs",
        "max_kld",
        "mean_kld",
        "min_same_top",
        "near_tie",
    ];
    match key.split_once('.') {
        None => PLAIN.contains(&key),
        Some(("bound", metric)) => BOUNDS.contains(&metric),
        Some((group, name)) => {
            ["reference", "test", "case", "tensor"].contains(&group) && !name.is_empty()
        }
    }
}
