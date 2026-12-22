//! Parser for `models.toml`: a deliberately tiny TOML subset (`[[model]]`
//! tables holding `key = "string"` and `key = integer` lines, plus `#`
//! comments, whole-line or trailing), so the xtask needs no dependencies.
//! Strings have no escapes.

use std::collections::{BTreeMap, BTreeSet};

pub const MANIFEST: &str = include_str!("../models.toml");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Set {
    Ci,
    All,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    pub name: String,
    pub repo: String,
    pub file: String,
    pub dest: String,
    pub revision: String,
    pub sha256: String,
    pub size: u64,
    pub license: String,
    pub role: String,
    pub set: Set,
}

impl Model {
    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repo, self.revision, self.file
        )
    }
}

/// Models belonging to `set`; `All` includes every model, `Ci` only the CI ones.
pub fn select(models: &[Model], set: Set) -> Vec<&Model> {
    models
        .iter()
        .filter(|m| set == Set::All || m.set == Set::Ci)
        .collect()
}

pub fn parse(text: &str) -> Result<Vec<Model>, String> {
    let mut tables: Vec<(usize, BTreeMap<String, Value>)> = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[model]]" {
            tables.push((line_no, BTreeMap::new()));
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| format!("line {line_no}: expected `key = value`"))?;
        let table = &mut tables
            .last_mut()
            .ok_or_else(|| format!("line {line_no}: key before the first [[model]]"))?
            .1;
        let value = value.trim();
        let value = if let Some(s) = value.strip_prefix('"') {
            Value::Str(
                s.strip_suffix('"')
                    .ok_or_else(|| format!("line {line_no}: unterminated string"))?
                    .to_string(),
            )
        } else {
            Value::Int(
                value
                    .parse()
                    .map_err(|_| format!("line {line_no}: expected a string or integer"))?,
            )
        };
        if table.insert(key.trim().to_string(), value).is_some() {
            return Err(format!("line {line_no}: duplicate key `{}`", key.trim()));
        }
    }
    let models = tables
        .into_iter()
        .map(|(l, t)| build(l, t))
        .collect::<Result<Vec<_>, _>>()?;
    reject_duplicates(&models)?;
    Ok(models)
}

/// Two entries must not share a name, or a file under `models/`. macOS file
/// systems usually ignore case, so names that differ only in case are equal.
fn reject_duplicates(models: &[Model]) -> Result<(), String> {
    let mut names = BTreeSet::new();
    let mut dests = BTreeSet::new();
    for model in models {
        if !names.insert(model.name.to_lowercase()) {
            return Err(format!("{}: `name` is already used", model.name));
        }
        if !dests.insert(model.dest.to_lowercase()) {
            return Err(format!(
                "{}: `dest` is already used by another model",
                model.name
            ));
        }
    }
    Ok(())
}

/// Drops a `# comment` from `line`. Strings have no escapes, so a `#` is
/// inside one exactly when an odd number of quotes come before it.
fn strip_comment(line: &str) -> &str {
    let mut in_string = false;
    for (i, c) in line.char_indices() {
        match c {
            '"' => in_string = !in_string,
            '#' if !in_string => return &line[..i],
            _ => {}
        }
    }
    line
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[derive(Debug)]
enum Value {
    Str(String),
    Int(u64),
}

fn build(line: usize, mut t: BTreeMap<String, Value>) -> Result<Model, String> {
    let mut string = |key: &str| match t.remove(key) {
        Some(Value::Str(s)) => Ok(s),
        Some(Value::Int(_)) => Err(format!(
            "[[model]] at line {line}: `{key}` must be a string"
        )),
        None => Err(format!("[[model]] at line {line}: missing `{key}`")),
    };
    let name = string("name")?;
    let repo = string("repo")?;
    let file = string("file")?;
    let dest = string("dest")?;
    let revision = string("revision")?;
    let sha256 = string("sha256")?;
    let license = string("license")?;
    let role = string("role")?;
    let set = match string("set")?.as_str() {
        "ci" => Set::Ci,
        "all" => Set::All,
        other => return Err(format!("{name}: unknown set `{other}`")),
    };
    let size = match t.remove("size") {
        Some(Value::Int(n)) => n,
        _ => return Err(format!("{name}: `size` must be an integer")),
    };
    if let Some(extra) = t.keys().next() {
        return Err(format!("{name}: unknown key `{extra}`"));
    }
    for (key, value) in [
        ("name", &name),
        ("repo", &repo),
        ("file", &file),
        ("dest", &dest),
    ] {
        if value.trim().is_empty() {
            return Err(format!("[[model]] at line {line}: `{key}` is empty"));
        }
    }
    // The size is also the download limit, and curl reads 0 as no limit.
    if size == 0 {
        return Err(format!("{name}: `size` must be positive"));
    }
    if !is_lower_hex(&sha256, 64) {
        return Err(format!("{name}: `sha256` must be 64 lowercase hex digits"));
    }
    if !is_lower_hex(&revision, 40) {
        return Err(format!(
            "{name}: `revision` must be a commit hash of 40 lowercase hex digits"
        ));
    }
    if dest.contains('/') || dest.contains('\\') || dest.starts_with('.') {
        return Err(format!("{name}: `dest` must be a plain file name"));
    }
    Ok(Model {
        name,
        repo,
        file,
        dest,
        revision,
        sha256,
        size,
        license,
        role,
        set,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_manifest_parses_with_expected_sets() {
        let models = parse(MANIFEST).unwrap();
        assert_eq!(models.len(), 6);
        let ci: Vec<_> = select(&models, Set::Ci)
            .iter()
            .map(|m| m.name.as_str())
            .collect();
        assert_eq!(
            ci,
            [
                "stories260K",
                "stories15M-q8_0",
                "SmolLM2-135M-Instruct-Q8_0",
                "Qwen3-0.6B-Q8_0"
            ]
        );
        assert_eq!(select(&models, Set::All).len(), 6);
        assert!(models[3].url().ends_with(
            "Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf"
        ));
    }

    /// The first model of the committed manifest, with one edit applied.
    fn one(replace: (&str, &str)) -> Result<Vec<Model>, String> {
        let first = MANIFEST.split("[[model]]").nth(1).unwrap();
        let (head, tail) = first
            .split_once(replace.0)
            .unwrap_or_else(|| panic!("`{}` not found", replace.0));
        parse(&format!("[[model]]{head}{}{tail}", replace.1))
    }

    #[test]
    fn rejects_a_malformed_hash() {
        assert!(one(("047bf464", "047bf46")).is_err());
    }

    #[test]
    fn rejects_uppercase_hex() {
        let err = one(("047bf464", "047BF464")).unwrap_err();
        assert!(err.contains("`sha256`"), "{err}");
        let err = one(("99dd1a73", "99DD1A73")).unwrap_err();
        assert!(err.contains("`revision`"), "{err}");
    }

    #[test]
    fn accepts_trailing_comments_outside_strings() {
        let models = one(("size = 1185376", "size = 1185376 # bytes")).unwrap();
        assert_eq!(models[0].size, 1185376);
        let models = one(("set = \"ci\"", "set = \"ci\"  # \"quoted\" note")).unwrap();
        assert_eq!(models[0].set, Set::Ci);
        let models = one(("\nname", " # first\nname")).unwrap();
        assert_eq!(models[0].name, "stories260K");
        // A `#` inside a string is not a comment.
        let models = one(("role = \"GQA", "role = \"#1 GQA")).unwrap();
        assert_eq!(models[0].role, "#1 GQA head-mapping, context overflow");
    }

    #[test]
    fn rejects_unknown_keys_and_missing_keys() {
        assert!(one(("size =", "sizes =")).is_err());
        assert!(one(("set = \"ci\"", "extra = 1\nset = \"ci\"")).is_err());
    }

    #[test]
    fn rejects_a_path_traversing_dest() {
        assert!(one(("dest = \"stories260K.gguf\"", "dest = \"../x\"")).is_err());
    }

    /// The first two models of the committed manifest, with one edit applied
    /// to the second.
    fn two(replace: (&str, &str)) -> Result<Vec<Model>, String> {
        let mut entries = MANIFEST.split("[[model]]").skip(1);
        let first = entries.next().unwrap();
        let (head, tail) = entries.next().unwrap().split_once(replace.0).unwrap();
        parse(&format!(
            "[[model]]{first}[[model]]{head}{}{tail}",
            replace.1
        ))
    }

    #[test]
    fn rejects_a_repeated_name() {
        assert_eq!(two(("", "")).unwrap().len(), 2);
        let err = two(("name = \"stories15M-q8_0\"", "name = \"stories260K\"")).unwrap_err();
        assert!(err.contains("`name` is already used"), "{err}");
    }

    #[test]
    fn rejects_a_repeated_dest_even_in_another_case() {
        // macOS file systems usually ignore case, so the two would be one file.
        for dest in ["stories260K.gguf", "STORIES260k.gguf"] {
            let err = two((
                "dest = \"stories15M-q8_0.gguf\"",
                &format!("dest = \"{dest}\""),
            ))
            .unwrap_err();
            assert!(err.contains("`dest` is already used"), "{err}");
        }
    }

    #[test]
    fn rejects_empty_names() {
        for (key, line) in [
            ("name", "name = \"stories260K\""),
            ("repo", "repo = \"ggml-org/tiny-llamas\""),
            ("file", "file = \"stories260K.gguf\""),
            ("dest", "dest = \"stories260K.gguf\""),
        ] {
            for empty in ["", " "] {
                let err = one((line, &format!("{key} = \"{empty}\""))).unwrap_err();
                assert!(err.contains(&format!("`{key}` is empty")), "{err}");
            }
        }
    }

    #[test]
    fn rejects_a_zero_size() {
        let err = one(("size = 1185376", "size = 0")).unwrap_err();
        assert!(err.contains("`size` must be positive"), "{err}");
    }
}
