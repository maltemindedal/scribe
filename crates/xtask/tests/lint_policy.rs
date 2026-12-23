//! The workspace forbids `unsafe_code` through `[workspace.lints]`, and a
//! member only gets that table when its manifest says
//! `[lints] workspace = true`. A member without the line compiles `unsafe`
//! with no diagnostic, so this test reads every manifest.
//!
//! Cargo cannot override one key of an inherited table. The crates in
//! `UNSAFE_CRATES` therefore carry their own copy, which must equal the
//! workspace tables with `unsafe_code` left out.
//!
//! A crate outside `crates/` takes no workspace lints and is not read here, so
//! the same test also checks where code comes from: a member may depend only
//! on what `ALLOWED` lists for it, and a workspace crate only by its path in
//! `crates/`. Syntax this file does not understand is a failure.
//!
//! `graph.rs` checks the same lists against the graph that Cargo resolves, and
//! `requirements.rs` runs the tests that `requirements.toml` names.

#![allow(
    clippy::expect_used,
    reason = "test code: a failed expect is the test failing"
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

#[path = "lint_policy/graph.rs"]
mod graph;
#[path = "lint_policy/json.rs"]
mod json;
#[path = "lint_policy/requirements.rs"]
mod requirements;

const UNSAFE_CRATES: &[&str] = &["kernels", "mapfile"];

/// The dependencies one crate may have, by kind of table. A target-specific
/// table counts as the plain table of its kind.
struct Allowed {
    krate: &'static str,
    normal: &'static [&'static str],
    dev: &'static [&'static str],
    build: &'static [&'static str],
}

/// Add a new dependency here. `dep/feature` allows `dep` with that feature. A
/// crate without an entry may have no dependencies.
const ALLOWED: &[Allowed] = &[
    Allowed {
        krate: "cli",
        normal: &["bench", "gguf", "model", "tokenizer"],
        dev: &[],
        build: &[],
    },
    Allowed {
        krate: "gguf",
        normal: &["kernels", "mapfile"],
        dev: &["kernels/testing"],
        build: &[],
    },
    Allowed {
        krate: "mapfile",
        normal: &["memmap2"],
        dev: &[],
        build: &[],
    },
    Allowed {
        krate: "model",
        normal: &["gguf", "kernels"],
        dev: &["bench", "kernels/testing"],
        build: &[],
    },
    Allowed {
        krate: "tokenizer",
        normal: &["gguf"],
        dev: &["fancy-regex", "fancy-regex/std", "fancy-regex/unicode"],
        build: &[],
    },
];

/// The names in `ALLOWED` that come from crates.io, each with every package
/// that it brings in, on any platform. Every other name is a workspace crate
/// and needs its `path`.
const THIRD_PARTY: &[(&str, &[&str])] = &[
    // No build compiles `aho-corasick` and `memchr` today. Cargo's graph and
    // Cargo.lock have them because `regex-automata` names them in weak
    // features, such as `memchr?/std`.
    (
        "fancy-regex",
        &[
            "aho-corasick",
            "bit-set",
            "bit-vec",
            "memchr",
            "regex-automata",
            "regex-syntax",
        ],
    ),
    ("memmap2", &["libc"]),
];

const DEPENDENCY_TABLES: &[&str] = &["dependencies", "dev-dependencies", "build-dependencies"];

/// The keys a dependency may set. `package`, `git`, `registry` and
/// `workspace` each change which code the name stands for. `default-features`
/// can only turn features off.
const DEPENDENCY_KEYS: &[&str] = &["version", "path", "features", "default-features"];

/// The tables each file may have; `*` is any one key. The rest is reported,
/// because `[patch]`, `[replace]`, `[workspace.dependencies]`, a root
/// `[package]` and `paths` in the Cargo configuration all bring in code that
/// the member manifests do not show.
const MEMBER_TABLES: &[&str] = &[
    "package",
    "lib",
    "bin",
    "example",
    "test",
    "bench",
    "features",
    "lints",
    "dependencies",
    "dev-dependencies",
    "build-dependencies",
    "target.*.dependencies",
    "target.*.dev-dependencies",
    "target.*.build-dependencies",
];
const ROOT_TABLES: &[&str] = &[
    "workspace.resolver",
    "workspace.members",
    "workspace.exclude",
    "workspace.package",
    "workspace.lints",
    "profile",
];
const CONFIG_TABLES: &[&str] = &["alias"];

/// Lines `[workspace]` must have, and why.
const WORKSPACE_LINES: &[(&str, &str)] = &[
    (
        r#"members = ["crates/*"]"#,
        "This test reads only crates/*, so a member anywhere else is not checked.",
    ),
    (
        r#"exclude = ["research", "fuzz"]"#,
        "An excluded crate in crates/ can take its lints from another workspace.",
    ),
    (
        r#"resolver = "3""#,
        "Resolver 1 turns on dev-dependency features, such as `kernels/testing`, in normal builds.",
    ),
];

/// Section header to its sorted `key = value` lines. Comments and blank
/// lines are dropped, so two tables compare equal when they set the same
/// lints, in any order.
type Sections = BTreeMap<String, Vec<String>>;

fn sections(manifest: &str) -> Sections {
    let mut out = Sections::new();
    let mut current = String::new();
    for line in manifest.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            current = line.to_owned();
            out.entry(current.clone()).or_default();
        } else {
            out.entry(current.clone())
                .or_default()
                .push(line.to_owned());
        }
    }
    for lines in out.values_mut() {
        lines.sort();
    }
    out
}

/// The `[<prefix>.<tool>]` tables of a manifest, keyed by `<tool>`.
fn lint_tables(sections: &Sections, prefix: &str) -> BTreeMap<String, Vec<String>> {
    sections
        .iter()
        .filter_map(|(header, lines)| {
            let tool = header.strip_prefix(prefix)?.strip_suffix(']')?;
            Some((tool.to_owned(), lines.clone()))
        })
        .collect()
}

enum Value {
    /// A `[header]` or the start of an inline table.
    Table,
    Text(String),
    List(Vec<String>),
    /// A number, a boolean or a date, as written.
    Bare(String),
}

/// A value and the full path of its key, so that `[a.b]` with `c = 1`,
/// `[a]` with `b.c = 1` and `[a]` with `b = { c = 1 }` all give `a.b.c`.
type Entry = (Vec<String>, Value);

/// The unread rest of one line of TOML. Every method returns `None` on syntax
/// it does not know.
struct Line<'a>(&'a str);

impl Line<'_> {
    fn eat(&mut self, token: &str) -> bool {
        self.0 = self.0.trim_start();
        let rest = self.0.strip_prefix(token);
        self.0 = rest.unwrap_or(self.0);
        rest.is_some()
    }

    /// A one-line string. An escape is not read, and neither is `"""`: it
    /// gives an empty string and a stray quote.
    fn string(&mut self) -> Option<String> {
        let quote = ["\"", "'"].into_iter().find(|quote| self.eat(quote))?;
        let (text, rest) = self.0.split_once(quote)?;
        self.0 = rest;
        (quote == "'" || !text.contains('\\')).then(|| text.to_owned())
    }

    fn word(&mut self, ends: impl Fn(char) -> bool) -> Option<String> {
        self.0 = self.0.trim_start();
        let (word, rest) = self.0.split_at(self.0.find(ends).unwrap_or(self.0.len()));
        self.0 = rest;
        (!word.is_empty()).then(|| word.to_owned())
    }

    fn key(&mut self) -> Option<Vec<String>> {
        let mut path = Vec::new();
        loop {
            let quoted = self.0.trim_start().starts_with(['"', '\'']);
            path.push(if quoted {
                self.string()?
            } else {
                self.word(|c| !c.is_ascii_alphanumeric() && c != '_' && c != '-')?
            });
            if !self.eat(".") {
                return Some(path);
            }
        }
    }

    /// `key = value`, with `table` as the start of the key's path.
    fn assignment(&mut self, table: &[String], out: &mut Vec<Entry>) -> Option<()> {
        let path = [table, &self.key()?].concat();
        if !self.eat("=") {
            return None;
        }
        if self.eat("{") {
            out.push((path.clone(), Value::Table));
            while !self.eat("}") {
                self.assignment(&path, out)?;
                if !self.eat(",") && !self.0.starts_with('}') {
                    return None;
                }
            }
            return Some(());
        }
        let value = if self.eat("[") {
            let mut items = Vec::new();
            while !self.eat("]") {
                items.push(self.string()?);
                if !self.eat(",") && !self.0.starts_with(']') {
                    return None;
                }
            }
            Value::List(items)
        } else if self.0.starts_with(['"', '\'']) {
            Value::Text(self.string()?)
        } else {
            Value::Bare(self.word(|c| c.is_whitespace() || ",]}#\"'".contains(c))?)
        };
        out.push((path, value));
        Some(())
    }

    fn header(&mut self) -> Option<Vec<String>> {
        let close = if self.eat("[[") { "]]" } else { "]" };
        if close == "]" && !self.eat("[") {
            return None;
        }
        let path = self.key()?;
        self.eat(close).then_some(path)
    }
}

/// Every key of a TOML file, or the first line that cannot be read.
fn entries(toml: &str) -> Result<Vec<Entry>, String> {
    let mut out = Vec::new();
    let mut table = Vec::new();
    for (index, text) in toml.lines().enumerate() {
        let mut line = Line(text.trim());
        if line.0.is_empty() || line.0.starts_with('#') {
            continue;
        }
        let read = if line.0.starts_with('[') {
            line.header().map(|path| {
                table.clone_from(&path);
                out.push((path, Value::Table));
            })
        } else {
            line.assignment(&table, &mut out)
        };
        let rest = line.0.trim_start();
        if read.is_none() || !(rest.is_empty() || rest.starts_with('#')) {
            return Err(format!(
                "cannot read line {}, `{}`. Keep each value on one line, use strings without escapes, and put only strings in arrays.",
                index + 1,
                text.trim()
            ));
        }
    }
    Ok(out)
}

/// One line per key outside `tables`. A table is reported once, without the
/// keys in it.
fn unknown_tables(entries: &[Entry], tables: &[&str]) -> Vec<String> {
    let mut unknown: Vec<&[String]> = Vec::new();
    for (path, value) in entries {
        let known = tables.iter().any(|table| {
            let table: Vec<&str> = table.split('.').collect();
            let same = |(key, want): (&String, &&str)| key == want || *want == "*";
            path.iter().zip(&table).all(same)
                && (path.len() >= table.len() || matches!(value, Value::Table))
        });
        if !known && !unknown.iter().any(|table| path.starts_with(table)) {
            unknown.push(path);
        }
    }
    let line = |path: &&[String]| {
        format!(
            "crates/xtask/tests/lint_policy.rs does not know `{}`, which could bring in code that no check reads. It knows {tables:?}.",
            path.join(".")
        )
    };
    unknown.iter().map(line).collect()
}

fn config_problems(config: &str) -> Vec<String> {
    match entries(config) {
        Ok(entries) => unknown_tables(&entries, CONFIG_TABLES),
        Err(problem) => vec![problem],
    }
}

/// What `ALLOWED` lists for `krate` in the tables called `table`.
fn allowed(krate: &str, table: &str) -> &'static [&'static str] {
    match (ALLOWED.iter().find(|entry| entry.krate == krate), table) {
        (Some(entry), "dependencies") => entry.normal,
        (Some(entry), "dev-dependencies") => entry.dev,
        (Some(entry), "build-dependencies") => entry.build,
        _ => &[],
    }
}

/// The problems of one dependency in one table. `keys` holds what it sets.
fn dependency_problems(
    dep: &str,
    allowed: &[&str],
    keys: &BTreeMap<String, &Value>,
) -> Vec<String> {
    let mut out = Vec::new();
    let listed = allowed
        .iter()
        .any(|entry| entry.split('/').next() == Some(dep));
    if !listed {
        out.push(format!(
            "`{dep}` is not in `ALLOWED` in crates/xtask/tests/lint_policy.rs for this crate and table. Only {UNSAFE_CRATES:?} may hold `unsafe`, so every dependency is listed there."
        ));
    }
    for key in keys.keys() {
        if !DEPENDENCY_KEYS.contains(&key.as_str()) {
            out.push(format!(
                "`{dep}` sets `{key}`. Only {DEPENDENCY_KEYS:?} are allowed, because other keys can change which code the name stands for. Add a key that cannot to `DEPENDENCY_KEYS`."
            ));
        }
    }
    match keys.get("path") {
        Some(Value::Text(path)) if *path == format!("../{dep}") => {}
        Some(_) => out.push(format!(
            "`{dep}`: `path` must be `../{dep}`. A crate outside crates/ takes no workspace lints, and no check reads its manifest."
        )),
        None if listed && !THIRD_PARTY.iter().any(|(name, _)| *name == dep) => out.push(format!(
            "`{dep}` has no `path`. A workspace crate needs `path = \"../{dep}\"`; a crates.io package must be in `THIRD_PARTY`."
        )),
        None => {}
    }
    match keys.get("features") {
        Some(Value::List(features)) => {
            for feature in features.iter().map(|feature| format!("{dep}/{feature}")) {
                if !allowed.contains(&feature.as_str()) {
                    out.push(format!(
                        "the feature `{feature}` is not in `ALLOWED` in crates/xtask/tests/lint_policy.rs for this crate and table."
                    ));
                }
            }
        }
        Some(_) => out.push(format!("`{dep}`: `features` must be an array.")),
        None => {}
    }
    out
}

/// The features in `[features]` that turn on a feature of a dependency, or
/// one of `krate`'s own that `ALLOWED` grants to single tables.
fn feature_problems(krate: &str, entries: &[Entry]) -> Vec<String> {
    let mut out = Vec::new();
    for (path, value) in entries {
        let Value::List(turned_on) = value else {
            continue;
        };
        if path.first().is_none_or(|table| table != "features") {
            continue;
        }
        for feature in turned_on {
            let own = format!("{krate}/{feature}");
            let restricted = ALLOWED
                .iter()
                .flat_map(|entry| [entry.normal, entry.dev, entry.build])
                .any(|list| list.contains(&own.as_str()));
            if restricted || feature.contains('/') {
                out.push(format!(
                    "`{}` turns on `{feature}`, which hides it from `ALLOWED`. Set it in the `features` of the dependency.",
                    path.join(".")
                ));
            }
        }
    }
    out
}

/// The ways one member manifest breaks the dependency policy.
fn member_dependency_problems(krate: &str, manifest: &str) -> Vec<String> {
    let entries = match entries(manifest) {
        Ok(entries) => entries,
        Err(problem) => return vec![problem],
    };
    let mut dependencies: BTreeMap<(&[String], &str), BTreeMap<String, &Value>> = BTreeMap::new();
    for (path, value) in &entries {
        let kind = if path[0] == "target" { 2 } else { 0 };
        let (Some(table), Some(dep)) = (path.get(kind), path.get(kind + 1)) else {
            continue;
        };
        if !DEPENDENCY_TABLES.contains(&table.as_str()) {
            continue;
        }
        let keys = dependencies.entry((&path[..=kind], dep)).or_default();
        let key = path[kind + 2..].join(".");
        if !key.is_empty() {
            keys.insert(key, value);
        }
    }
    let mut out = unknown_tables(&entries, MEMBER_TABLES);
    out.extend(feature_problems(krate, &entries));
    for ((table, dep), keys) in &dependencies {
        let allowed = allowed(krate, &table[table.len() - 1]);
        for problem in dependency_problems(dep, allowed, keys) {
            out.push(format!("[{}] {problem}", table.join(".")));
        }
    }
    out
}

/// One line per manifest that breaks the policy. Each line names the fix.
fn problems(workspace: &str, members: &[(String, String)]) -> Vec<String> {
    let root = match entries(workspace) {
        Ok(entries) => unknown_tables(&entries, ROOT_TABLES),
        Err(problem) => vec![problem],
    };
    let mut out: Vec<String> = root
        .iter()
        .map(|problem| format!("Cargo.toml: {problem}"))
        .collect();
    let workspace = sections(workspace);
    let mut expected = lint_tables(&workspace, "[workspace.lints.");
    let forbid = r#"unsafe_code = "forbid""#;
    let forbids = expected
        .get("rust")
        .is_some_and(|lines| lines.iter().any(|line| line == forbid));
    if !forbids {
        out.push(format!(
            "Cargo.toml: [workspace.lints.rust] must set `{forbid}`"
        ));
    }
    for (required, why) in WORKSPACE_LINES {
        let says = workspace
            .get("[workspace]")
            .is_some_and(|lines| lines.iter().any(|line| line == required));
        if !says {
            out.push(format!(
                "Cargo.toml: [workspace] must say `{required}`. {why}"
            ));
        }
    }
    if let Some(rust) = expected.get_mut("rust") {
        rust.retain(|line| !line.starts_with("unsafe_code"));
    }

    for (name, manifest) in members {
        for problem in member_dependency_problems(name, manifest) {
            out.push(format!("crates/{name}/Cargo.toml: {problem}"));
        }
        let manifest = sections(manifest);
        let inherits = manifest
            .get("[lints]")
            .is_some_and(|lines| lines.as_slice() == ["workspace = true"]);
        let own = lint_tables(&manifest, "[lints.");
        if UNSAFE_CRATES.contains(&name.as_str()) {
            if inherits || own != expected {
                out.push(format!(
                    "crates/{name}/Cargo.toml: this crate is allowed `unsafe`, so it cannot inherit the workspace lints. Its [lints.*] tables must equal the [workspace.lints.*] tables with `unsafe_code` left out. Copy them again from the root Cargo.toml."
                ));
            }
        } else if !inherits || !own.is_empty() {
            out.push(format!(
                "crates/{name}/Cargo.toml: must contain exactly `[lints]` with `workspace = true`. Without it `{forbid}` does not apply to this crate. Only {UNSAFE_CRATES:?} may carry their own lint tables."
            ));
        }
    }
    out
}

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

#[test]
fn every_member_takes_the_workspace_lints_or_is_an_unsafe_crate() {
    let root = repo_root();
    let workspace = fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let mut members = Vec::new();
    for entry in fs::read_dir(root.join("crates")).unwrap() {
        let dir = entry.unwrap().path();
        if let Ok(manifest) = fs::read_to_string(dir.join("Cargo.toml")) {
            let name = dir.file_name().unwrap().to_str().unwrap().to_owned();
            members.push((name, manifest));
        }
    }
    for name in UNSAFE_CRATES {
        assert!(members.iter().any(|(member, _)| member == name), "{name}");
    }
    let found = problems(&workspace, &members);
    assert!(found.is_empty(), "\n{}", found.join("\n"));
}

/// Clippy cannot check this with an `#[expect]`, which itself turns the lint on.
#[test]
fn the_workspace_denies_unreachable() {
    let workspace = fs::read_to_string(repo_root().join("Cargo.toml")).unwrap();
    let lints = &sections(&workspace)["[workspace.lints.clippy]"];
    assert!(lints.iter().any(|line| line == r#"unreachable = "deny""#));
}

/// The Cargo configuration can replace a dependency too.
#[test]
fn the_cargo_configuration_only_defines_aliases() {
    let cargo = repo_root().join(".cargo");
    let config = fs::read_to_string(cargo.join("config.toml")).unwrap();
    assert_eq!(config_problems(&config), [""; 0], ".cargo/config.toml");
    // Cargo prefers the old name when both files exist.
    assert!(!cargo.join("config").exists(), ".cargo/config");
}

const WORKSPACE: &str = r#"
[workspace]
resolver = "3"
members = ["crates/*"]
exclude = ["research", "fuzz"]

# A comment.
[workspace.lints.rust]
unsafe_code = "forbid"
unsafe_op_in_unsafe_fn = "deny"

[workspace.lints.clippy]
all = { level = "warn", priority = -1 }
panic = "deny"
"#;

const INHERITS: &str = "[package]\nname = \"m\"\n\n[lints]\nworkspace = true\n";

const OWN_TABLES: &str = r#"
[package]
name = "m"

[lints.rust]
unsafe_op_in_unsafe_fn = "deny"

[lints.clippy]
panic = "deny"
all = { level = "warn", priority = -1 }
"#;

const GGUF_DEPENDENCIES: &str = r#"
[dependencies]
kernels = { version = "0.1.0", path = "../kernels" }
mapfile = { version = "0.1.0", path = "../mapfile" }

[dev-dependencies]
kernels = { version = "0.1.0", path = "../kernels", features = ["testing"] }
"#;

/// `text` with its one `from` replaced by `to`.
fn swap(text: &str, from: &str, to: &str) -> String {
    let (before, after) = text.split_once(from).expect("the fixture contains `from`");
    format!("{before}{to}{after}")
}

fn check(workspace: &str, name: &str, manifest: &str) -> Vec<String> {
    problems(workspace, &[(name.to_owned(), manifest.to_owned())])
}

#[test]
fn the_policy_accepts_an_inheriting_member_and_a_matching_unsafe_crate() {
    assert_eq!(check(WORKSPACE, "sampler", INHERITS), [""; 0]);
    assert_eq!(check(WORKSPACE, "kernels", OWN_TABLES), [""; 0]);
}

#[test]
fn a_member_without_the_lints_table_is_reported() {
    let found = check(WORKSPACE, "sampler", "[package]\nname = \"m\"\n");
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(
        found[0].starts_with("crates/sampler/Cargo.toml"),
        "{found:?}"
    );
}

#[test]
fn a_member_outside_the_unsafe_crates_with_its_own_tables_is_reported() {
    let found = check(WORKSPACE, "sampler", OWN_TABLES);
    assert_eq!(found.len(), 1, "{found:?}");
}

#[test]
fn an_unsafe_crate_whose_tables_drift_is_reported() {
    for drifted in [
        swap(OWN_TABLES, "panic = \"deny\"\n", ""),
        swap(OWN_TABLES, "\"deny\"\n\n", "\"allow\"\n\n"),
        format!("{OWN_TABLES}todo = \"allow\"\n"),
        format!("{OWN_TABLES}\n[lints.rustdoc]\nall = \"allow\"\n"),
        swap(OWN_TABLES, "[lints.clippy]", "[lints.clippy2]"),
    ] {
        let found = check(WORKSPACE, "mapfile", &drifted);
        assert_eq!(found.len(), 1, "{drifted}\n{found:?}");
    }
}

#[test]
fn a_workspace_that_stops_forbidding_unsafe_is_reported() {
    let relaxed = swap(WORKSPACE, "\"forbid\"", "\"deny\"");
    let found = check(&relaxed, "sampler", INHERITS);
    assert_eq!(found.len(), 1, "{found:?}");
}

#[test]
fn a_workspace_that_selects_other_members_or_another_resolver_is_reported() {
    for (from, to) in [
        ("[\"crates/*\"]", "[\"crates/*\", \"tools/x\"]"),
        ("\"fuzz\"]", "\"fuzz\", \"crates/bench\"]"),
        ("resolver = \"3\"", "resolver = \"1\""),
        ("resolver = \"3\"\n", ""),
    ] {
        let found = check(&swap(WORKSPACE, from, to), "sampler", INHERITS);
        assert_eq!(found.len(), 1, "{to}\n{found:?}");
        assert!(
            found[0].starts_with("Cargo.toml: [workspace] must say"),
            "{found:?}"
        );
    }
}

/// Every case must give exactly one problem, which names the manifest and
/// contains `rule`.
fn reports(name: &str, cases: &[&str], rule: &str) {
    let base = if UNSAFE_CRATES.contains(&name) {
        OWN_TABLES
    } else {
        INHERITS
    };
    for case in cases {
        let found = check(WORKSPACE, name, &format!("{base}\n{case}"));
        assert_eq!(found.len(), 1, "{case}\n{found:?}");
        assert!(
            found[0].starts_with(&format!("crates/{name}/Cargo.toml")) && found[0].contains(rule),
            "{case}\n{found:?}"
        );
    }
}

#[test]
fn listed_dependencies_pass_in_every_spelling() {
    for (name, base, case) in [
        ("gguf", INHERITS, GGUF_DEPENDENCIES),
        (
            "gguf",
            INHERITS,
            "[dependencies.kernels]\r\npath = '../kernels' # Why.\r\n",
        ),
        (
            "gguf",
            INHERITS,
            "[ dependencies ] # Why.\nkernels.path = \"../kernels\"\n",
        ),
        (
            "gguf",
            INHERITS,
            "[target.'cfg(unix)'.dependencies]\nkernels = { path = \"../kernels\" }\n",
        ),
        (
            "model",
            INHERITS,
            "[dev-dependencies]\nbench = { path = \"../bench\" }\n",
        ),
        (
            "mapfile",
            OWN_TABLES,
            "[dependencies]\nmemmap2 = \"0.9.11\"\n",
        ),
        ("kernels", OWN_TABLES, "[features]\ntesting = []\n"),
    ] {
        let found = check(WORKSPACE, name, &format!("{base}\n{case}"));
        assert_eq!(found, [""; 0], "{case}");
    }
}

#[test]
fn a_path_outside_crates_is_reported() {
    reports(
        "gguf",
        &[
            "[dependencies]\nkernels = { path = \"../../research/kernels\" }\n",
            "[dependencies]\nkernels.path = \"../../research/kernels\"\n",
            "[dependencies.kernels]\npath = \"../../research/kernels\"\n",
            "[target.'cfg(unix)'.dev-dependencies]\nkernels = { path = \"../../research/kernels\" }\n",
            // Inside crates/, but not a member whose manifest is read here.
            "[dependencies]\nkernels = { path = \"../kernels/inner\" }\n",
            "[dependencies]\nkernels = { path = \"/crates/kernels\" }\n",
            "[dependencies]\nkernels = { path = 1 }\n",
        ],
        "`path` must be `../kernels`",
    );
}

#[test]
fn an_unlisted_dependency_is_reported() {
    reports(
        "sampler",
        &[
            "[dependencies]\nkernels = { path = \"../kernels\" }\n",
            "[dependencies]\nlibc = \"0.2\"\n",
            "[dependencies]\nlibc.version = \"0.2\"\n",
            "[dependencies.libc]\nversion = \"0.2\"\n",
            "[dependencies.libc]\n",
            "[dependencies]\n\"libc\" = \"0.2\"\n",
            "[\"dependencies\"]\nlibc = \"0.2\"\n",
            "[dev-dependencies]\nlibc = \"0.2\"\n",
            "[build-dependencies]\nlibc = \"0.2\"\n",
        ],
        "not in `ALLOWED`",
    );
    // Before the first header, every key is a top-level one.
    for case in [
        "dependencies.libc.version = \"0.2\"\n",
        "dependencies = { libc = \"0.2\" }\n",
    ] {
        let found = check(WORKSPACE, "sampler", &format!("{case}{INHERITS}"));
        assert_eq!(found.len(), 1, "{case}\n{found:?}");
        assert!(found[0].contains("not in `ALLOWED`"), "{found:?}");
    }
}

#[test]
fn a_target_specific_dependency_obeys_the_same_list() {
    reports(
        "sampler",
        &[
            "[target.'cfg(unix)'.dependencies]\nlibc = \"0.2\"\n",
            "[target.\"cfg(unix)\".dev-dependencies]\nlibc = \"0.2\"\n",
            "[target.x86_64-unknown-linux-gnu.build-dependencies.libc]\nversion = \"0.2\"\n",
            "[target]\n'cfg(unix)'.dependencies.libc = \"0.2\"\n",
            "[target.'cfg(unix)']\ndependencies = { libc = \"0.2\" }\n",
        ],
        "not in `ALLOWED`",
    );
    reports(
        "sampler",
        &["[target.'cfg(unix)'.dev_dependencies]\nlibc = \"0.2\"\n"],
        "does not know",
    );
}

#[test]
fn a_dependency_listed_for_one_kind_of_table_is_reported_in_another() {
    reports(
        "model",
        &[
            "[dependencies]\nbench = { path = \"../bench\" }\n",
            "[build-dependencies]\nbench = { path = \"../bench\" }\n",
        ],
        "not in `ALLOWED`",
    );
}

#[test]
fn a_renamed_package_is_reported() {
    reports(
        "gguf",
        &[
            "[dependencies]\nkernels = { package = \"qk\", path = \"../kernels\" }\n",
            "[dependencies]\nkernels = { \"package\" = \"qk\", path = \"../kernels\" }\n",
            "[dependencies.kernels]\npath = \"../kernels\"\npackage = \"qk\"\n",
        ],
        "sets `package`",
    );
}

#[test]
fn a_dependency_from_another_source_is_reported() {
    reports(
        "mapfile",
        &[
            "[dependencies]\nmemmap2 = { git = \"https://example.com/memmap2\" }\n",
            "[dependencies]\nmemmap2 = { version = \"0.9\", registry = \"other\" }\n",
            "[dependencies]\nmemmap2.workspace = true\n",
        ],
        "sets `",
    );
    // A name listed as a workspace crate, but fetched from crates.io.
    reports(
        "gguf",
        &[
            "[dependencies]\nkernels = \"0.1.0\"\n",
            "[dependencies]\nkernels = { version = \"0.1.0\" }\n",
            // The path in one table says nothing about the other table.
            "[dependencies]\nkernels = { path = \"../kernels\" }\n[target.'cfg(unix)'.dependencies]\nkernels = \"0.1.0\"\n",
        ],
        "has no `path`",
    );
}

#[test]
fn the_testing_feature_is_reported_outside_the_dev_dependencies_of_gguf_and_model() {
    let testing = "kernels = { path = \"../kernels\", features = [\"testing\"] }\n";
    let rule = "`kernels/testing` is not in `ALLOWED`";
    for table in ["[dependencies]", "[target.'cfg(unix)'.dependencies]"] {
        reports("gguf", &[&format!("{table}\n{testing}")], rule);
        reports("model", &[&format!("{table}\n{testing}")], rule);
    }
    reports(
        "gguf",
        &["[dependencies]\nkernels = { path = \"../kernels\", features = \"testing\" }\n"],
        "`features` must be an array",
    );
    // A `[features]` table can turn it on too, in `kernels` or from outside.
    reports(
        "gguf",
        &[
            "[features]\ndefault = [\"kernels/testing\"]\n",
            "[features]\nx = [\"y\", 'kernels?/testing']\n",
        ],
        "turns on",
    );
    reports(
        "kernels",
        &["[features]\ndefault = [\"testing\"]\ntesting = []\n"],
        "turns on",
    );
}

#[test]
fn a_manifest_line_this_test_cannot_read_is_reported() {
    reports(
        "sampler",
        &[
            "[features]\nx = [\n]\n",
            "[package.metadata]\nx = \"\"\"\n[package]\n\"\"\"\n",
            "[package.metadata]\nx = '''\n[package]\n'''\n",
            "[\"d\\u0065pendencies\"]\nlibc = \"0.2\"\n",
            "[dependencies\nlibc = \"0.2\"\n",
            "[dependencies] libc = \"0.2\"\n",
            "[package.metadata]\nx = [{ y = 1 }]\n",
            "[package.metadata]\nx = \"a\" y\n",
            "[package.metadata]\nx =\n",
            "[package.metadata]\nx\n",
            "[package.metadata]\nx \"a\"\n",
            "[package.metadata]\nx = [\"a\" \"b\"]\n",
            "[package.metadata]\nx = { y = \"a\" z = \"b\" }\n",
        ],
        "cannot read",
    );
    // One such line must not switch the checks of the other files off.
    let unreadable = "[patch.crates-io]\nx = [\n]\n";
    let found = check(&format!("{WORKSPACE}\n{unreadable}"), "sampler", INHERITS);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].starts_with("Cargo.toml: cannot read"), "{found:?}");
    let found = config_problems(unreadable);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].starts_with("cannot read"), "{found:?}");
}

#[test]
fn a_table_that_adds_or_replaces_dependencies_is_reported() {
    let evil = "memmap2 = { path = \"research/memmap2\" }\n";
    for table in [
        "[workspace.dependencies]",
        "[patch.crates-io]",
        "[replace]",
        "[package]",
        "[dependencies]",
    ] {
        let root = format!("{WORKSPACE}\n{table}\n{evil}");
        let found = check(&root, "sampler", INHERITS);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].starts_with("Cargo.toml: "), "{found:?}");
        assert!(found[0].contains("does not know"), "{found:?}");
    }
    let member = ["[patch.crates-io]", "[replace]", "[workspace]"];
    for table in member {
        reports("sampler", &[&format!("{table}\n{evil}")], "does not know");
    }
    for table in ["[patch.crates-io]", "[source.crates-io]"] {
        assert_eq!(config_problems(&format!("{table}\n{evil}")).len(), 1);
    }
    assert_eq!(config_problems("paths = [\"research/x\"]\n").len(), 1);
    assert_eq!(config_problems("[alias]\nx = \"run\"\n"), [""; 0]);
}

/// One function per ban in `clippy.toml` on `vec![x; n]`, `Vec::reserve`,
/// `Vec::reserve_exact` and `String::with_capacity`. Without the ban, its
/// `#[expect]` is unfulfilled and `cargo clippy --all-targets -- -D warnings`
/// fails. That covers a misspelled path too, for which clippy only prints a
/// warning and exits 0.
#[expect(dead_code, reason = "only clippy reads these")]
mod rejected_by_clippy {
    #[expect(clippy::disallowed_methods, reason = "must be rejected")]
    fn vec_from_elem(n: usize) -> Vec<u8> {
        vec![0; n]
    }

    #[expect(clippy::disallowed_methods, reason = "must be rejected")]
    fn vec_reserve(bytes: &mut Vec<u8>, n: usize) {
        bytes.reserve(n);
    }

    #[expect(clippy::disallowed_methods, reason = "must be rejected")]
    fn vec_reserve_exact(bytes: &mut Vec<u8>, n: usize) {
        bytes.reserve_exact(n);
    }

    #[expect(clippy::disallowed_methods, reason = "must be rejected")]
    fn string_with_capacity(n: usize) -> String {
        String::with_capacity(n)
    }
}
