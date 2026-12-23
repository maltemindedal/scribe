//! The registry of critical rules in `crates/xtask/requirements.toml`. A rule
//! counts as verified only when Cargo has just run its two tests and both
//! passed. Finding their names in the source would not show that they run.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::graph::cargo;
use super::{Value, entries};

const KEYS: &[&str] = &["id", "issue", "owner", "status", "test", "negative"];

#[derive(Debug, PartialEq)]
struct Requirement {
    id: String,
    /// The test that accepts and the test that rejects. `None` when planned.
    tests: Option<[String; 2]>,
}

/// The requirements of a registry, or everything that is wrong with it.
/// `crates` holds the owners it may name.
fn read(registry: &str, crates: &BTreeSet<String>) -> Result<Vec<Requirement>, Vec<String>> {
    let entries = entries(registry).map_err(|problem| vec![problem])?;
    let mut problems = Vec::new();
    let mut tables: Vec<Vec<(String, &Value)>> = Vec::new();
    let mut outside = BTreeSet::new();
    for (path, value) in &entries {
        match (path.as_slice(), value, tables.last_mut()) {
            ([table], Value::Table, _) if table == "requirement" => tables.push(Vec::new()),
            ([table, key @ ..], _, Some(last)) if table == "requirement" => {
                last.push((key.join("."), value));
            }
            _ => {
                outside.insert(&path[0]);
            }
        }
    }
    for key in outside {
        problems.push(format!("`{key}` is outside `[[requirement]]`"));
    }
    // `entries` gives the same for both spellings.
    let joined = |line: &str| line.split_whitespace().collect::<String>();
    if registry
        .lines()
        .any(|line| joined(line).starts_with("[requirement"))
    {
        problems.push("write `[[requirement]]` with two brackets".into());
    }
    let mut ids = BTreeSet::new();
    let mut out = Vec::new();
    for (index, table) in tables.iter().enumerate() {
        match requirement(table, crates) {
            Ok(requirement) => {
                if !ids.insert(requirement.id.clone()) {
                    problems.push(format!("`{}`: this id is used twice", requirement.id));
                }
                out.push(requirement);
            }
            Err(problem) => {
                let id = text(table, "id").map(|id| format!("`{id}`"));
                let label = id.unwrap_or_else(|| format!("requirement {}", index + 1));
                problems.push(format!("{label}: {problem}"));
            }
        }
    }
    if problems.is_empty() {
        Ok(out)
    } else {
        Err(problems)
    }
}

fn text<'a>(table: &[(String, &'a Value)], key: &str) -> Option<&'a str> {
    match table.iter().find(|(name, _)| name == key)?.1 {
        Value::Text(text) => Some(text),
        _ => None,
    }
}

fn requirement(
    table: &[(String, &Value)],
    crates: &BTreeSet<String>,
) -> Result<Requirement, String> {
    let mut keys = BTreeSet::new();
    for (key, _) in table {
        if !KEYS.contains(&key.as_str()) {
            return Err(format!("the key `{key}` is unknown. The keys are {KEYS:?}"));
        }
        if !keys.insert(key) {
            return Err(format!("`{key}` is set twice"));
        }
    }
    let need = |key: &str| text(table, key).ok_or_else(|| format!("has no `{key}`"));
    let id = need("id")?;
    let word = |word: &str| {
        !word.is_empty()
            && word
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    };
    if !id.split('-').all(word) {
        return Err("the id must be lowercase words with hyphens".into());
    }
    let issue = table.iter().find(|(key, _)| key == "issue");
    let is_number = |n: &str| n.parse::<u32>().is_ok_and(|n| n > 0);
    if !matches!(issue, Some((_, Value::Bare(n))) if is_number(n)) {
        return Err("`issue` is not an issue number".into());
    }
    let owner = need("owner")?;
    if !crates.contains(owner) {
        return Err(format!("the owner `{owner}` is not a crate"));
    }
    let tests = match need("status")? {
        "implemented" => {
            let tests = [need("test")?, need("negative")?];
            for test in tests {
                if target(test).is_none() {
                    return Err(format!(
                        "`{test}` is not `<crate>/<lib or file in tests/>/<name>`"
                    ));
                }
            }
            if tests[0] == tests[1] {
                return Err("`test` and `negative` name the same test".into());
            }
            Some(tests.map(str::to_owned))
        }
        "planned" => {
            if let Some(key) = ["test", "negative"]
                .iter()
                .find(|key| keys.iter().any(|k| k == *key))
            {
                return Err(format!("is planned, so it cannot name a `{key}`"));
            }
            None
        }
        other => {
            return Err(format!(
                "the status `{other}` is not implemented or planned"
            ));
        }
    };
    Ok(Requirement {
        id: id.to_owned(),
        tests,
    })
}

/// The crate and the test target of a test, and its name.
fn target(test: &str) -> Option<((&str, &str), &str)> {
    let mut parts = test.splitn(3, '/');
    let (krate, target, name) = (parts.next()?, parts.next()?, parts.next()?);
    let complete = ![krate, target, name].contains(&"");
    complete.then_some(((krate, target), name))
}

/// The names of the tests that passed, from the output of the test harness.
/// It repeats what a failed test printed, so a failed run proves nothing.
fn passed(succeeded: bool, output: &str) -> BTreeSet<&str> {
    output
        .lines()
        .filter(|_| succeeded)
        .filter_map(|line| line.strip_prefix("test ")?.strip_suffix(" ... ok"))
        .collect()
}

/// One line per named test that did not run and pass.
fn unverified(root: &Path, requirements: &[Requirement]) -> Vec<String> {
    let named = || {
        requirements
            .iter()
            .flat_map(|r| r.tests.iter().flatten().map(|test| (r.id.as_str(), test)))
    };
    let mut targets: BTreeMap<(&str, &str), BTreeSet<&str>> = BTreeMap::new();
    for (_, test) in named() {
        if let Some((target, name)) = target(test) {
            targets.entry(target).or_default().insert(name);
        }
    }
    // One process for each target, so that a test of the same name in another
    // crate or file does not count.
    let mut runs = BTreeMap::new();
    for ((krate, file), names) in targets {
        // Quiet output has dots in place of the names.
        let mut args = vec!["--config", "term.quiet=false", "test", "--locked"];
        args.extend(["-p", krate]);
        match file {
            "lib" => args.push("--lib"),
            _ => args.extend(["--test", file]),
        }
        args.extend(["--", "--exact"]);
        args.extend(names);
        let run = match cargo(root, &args) {
            Ok(output) => (
                output.status.success(),
                String::from_utf8_lossy(&output.stdout).into_owned(),
                String::from_utf8_lossy(&output.stderr).into_owned(),
            ),
            Err(problem) => (false, String::new(), problem),
        };
        runs.insert((krate, file), run);
    }
    let mut out = Vec::new();
    let mut explained = BTreeSet::new();
    for (id, test) in named() {
        let run = target(test).and_then(|(target, name)| Some((runs.get(&target)?, name)));
        if run.is_some_and(|((ok, stdout, _), name)| passed(*ok, stdout).contains(name)) {
            continue;
        }
        // The output of a run is the same for each of its tests.
        let first = explained.insert(target(test).map(|(target, _)| target));
        let why = match run.filter(|_| first) {
            // Without this line the tests were not built, and Cargo says why.
            Some(((_, stdout, stderr), _)) if !stdout.contains("\nrunning ") => stderr,
            Some(((false, stdout, _), _)) => stdout,
            _ => "",
        };
        out.push(format!("`{id}`: `{test}` did not run and pass.{why}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn crates() -> BTreeSet<String> {
        fs::read_dir(crate::repo_root().join("crates"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect()
    }

    #[test]
    fn every_implemented_requirement_has_two_passing_tests() {
        let root = crate::repo_root();
        let registry = fs::read_to_string(root.join("crates/xtask/requirements.toml")).unwrap();
        let requirements = read(&registry, &crates()).unwrap_or_else(|e| panic!("{e:#?}"));
        assert!(requirements.iter().any(|r| r.tests.is_some()));
        let found = unverified(&root, &requirements);
        assert!(found.is_empty(), "\n{}", found.join("\n"));
        for requirement in &requirements {
            let verified = requirement.tests.is_some();
            let status = if verified {
                "tested"
            } else {
                "planned, NOT verified"
            };
            println!("{}: {status}", requirement.id);
        }
    }

    const GOOD: &str = r#"
[[requirement]]
id = "a-rule"
issue = 7
owner = "gguf"
status = "implemented"
test = "gguf/strictness/valid_file_parses"
negative = "gguf/strictness/bad_magic"

[[requirement]]
id = "later"
issue = 8
owner = "kernels"
status = "planned"
"#;

    #[test]
    fn a_planned_requirement_has_no_tests() {
        let tests = [
            "gguf/strictness/valid_file_parses".to_owned(),
            "gguf/strictness/bad_magic".to_owned(),
        ];
        let requirement = |id: &str, tests| Requirement {
            id: id.into(),
            tests,
        };
        assert_eq!(
            read(GOOD, &crates()),
            Ok(vec![
                requirement("a-rule", Some(tests)),
                requirement("later", None)
            ])
        );
    }

    #[test]
    fn a_registry_with_one_mistake_is_reported() {
        for (from, to, why) in [
            ("\"later\"", "\"a-rule\"", "`a-rule`: this id is used twice"),
            (
                "\"kernels\"",
                "\"somebody\"",
                "`later`: the owner `somebody` is not a crate",
            ),
            (
                "negative = \"gguf/strictness/bad_magic\"\n",
                "",
                "`a-rule`: has no `negative`",
            ),
            (
                "test = \"gguf/strictness/valid_file_parses\"\n",
                "",
                "`a-rule`: has no `test`",
            ),
            (
                "strictness/bad_magic",
                "bad_magic",
                "`gguf/bad_magic` is not `<crate>/<lib or file in tests/>/<name>`",
            ),
            ("strictness/bad_magic", "strictness/", "is not `<crate>/"),
            (
                "strictness/bad_magic",
                "strictness/valid_file_parses",
                "`a-rule`: `test` and `negative` name the same test",
            ),
            (
                "\n[[requirement]]\nid = \"a-rule\"",
                "id = \"a-rule\"\n[[requirement]]\nid = \"a-rule\"",
                "`id` is outside `[[requirement]]`",
            ),
            (
                "[[requirement]]\nid = \"later\"",
                "[ requirement ]\nid = \"later\"",
                "write `[[requirement]]` with two brackets",
            ),
            (
                "\"planned\"\n",
                "\"planned\"\ntest = \"a/b/c\"\n",
                "`later`: is planned, so it cannot name a `test`",
            ),
            (
                "\"planned\"\n",
                "\"planned\"\nnegative = \"a/b/c\"\n",
                "`later`: is planned, so it cannot name a `negative`",
            ),
            (
                "\"planned\"",
                "\"done\"",
                "`later`: the status `done` is not implemented or planned",
            ),
            (
                "issue = 8",
                "issue = 0",
                "`later`: `issue` is not an issue number",
            ),
            (
                "issue = 8",
                "issue = \"8\"",
                "`later`: `issue` is not an issue number",
            ),
            ("issue = 8\n", "", "`later`: `issue` is not an issue number"),
            (
                "\"later\"",
                "\"Later \"",
                "`Later `: the id must be lowercase words with hyphens",
            ),
            ("id = \"later\"\n", "", "requirement 2: has no `id`"),
            (
                "issue = 8",
                "issue = 8\nissue = 9",
                "`later`: `issue` is set twice",
            ),
            (
                "issue = 8",
                "issue = 8\nnote = \"x\"",
                "`later`: the key `note` is unknown",
            ),
            (
                "[[requirement]]\nid = \"later\"",
                "[[other]]\nid = \"later\"",
                "`other` is outside `[[requirement]]`",
            ),
            ("issue = 8", "issue = [\n8]", "cannot read line"),
        ] {
            let found = read(&crate::swap(GOOD, from, to), &crates()).unwrap_err();
            assert_eq!(found.len(), 1, "{to}\n{found:#?}");
            assert!(found[0].contains(why), "{to}\n{found:#?}");
        }
    }

    /// Runs Cargo, so that it shows what the check does with real tests.
    #[test]
    fn a_test_that_does_not_run_is_reported() {
        let ignored = "gguf/conformance/card_matches_committed_goldens";
        let elsewhere = "gguf/conformance/bad_magic";
        let missing = "gguf/strictness/valid_file";
        let no_target = "gguf/strict/valid_file_parses";
        let good = "gguf/strictness/bad_magic";
        let requirement = |id: &str, test: &str| Requirement {
            id: id.into(),
            tests: Some([test.into(), good.into()]),
        };
        let found = unverified(
            &crate::repo_root(),
            &[
                requirement("good", good),
                requirement("ignored", ignored),
                requirement("elsewhere", elsewhere),
                requirement("missing", missing),
                requirement("no-target", no_target),
            ],
        );
        let line = |id: &str, test: &str| format!("`{id}`: `{test}` did not run and pass.");
        assert_eq!(
            found[..3],
            [
                line("ignored", ignored),
                line("elsewhere", elsewhere),
                line("missing", missing)
            ]
        );
        assert_eq!(found.len(), 4, "{found:#?}");
        assert!(
            found[3]
                .starts_with("`no-target`: `gguf/strict/valid_file_parses` did not run and pass."),
            "{found:#?}"
        );
        assert!(
            found[3].contains("no test target named `strict`"),
            "{found:#?}"
        );
    }

    #[test]
    fn only_an_ok_line_counts_as_a_pass() {
        let output =
            "\nrunning 3 tests\ntest a::b ... ok\ntest c ... FAILED\ntest d ... ignored, why\n";
        assert_eq!(passed(true, output), BTreeSet::from(["a::b"]));
        // The harness repeats what a failed test printed, which can be anything.
        assert_eq!(passed(false, output), BTreeSet::new());
    }
}
