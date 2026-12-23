//! The dependency graph as Cargo resolves it. The manifests show the direct
//! dependencies of each member. The graph also has what those bring in, under
//! the real package names.
//!
//! The graph is not filtered by platform, so it holds the edges of x86-64
//! Linux, arm64 macOS and every other target. `--all-features` adds optional
//! dependencies.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::{Command, Output};

use super::json::{self, Json};
use super::{THIRD_PARTY, allowed};

/// The members that only developers run. No other member may ship them.
const DEVELOPER_TOOLS: &[&str] = &["bench", "xtask"];

/// Edges to a developer tool that a review accepted. `scribe dump-logits` takes
/// the dump writer and its evidence files from `bench`, so that it writes the
/// format that `compare` reads.
const REVIEWED: &[(&str, &str)] = &[("cli", "bench")];

/// The crates.io packages that `engine` may reach. A list of what is allowed
/// also stops an HTTP or JSON package whose name nobody thought of.
const ENGINE_THIRD_PARTY: &[&str] = &["memmap2", "libc"];

const CRATES_IO: &str = "registry+https://github.com/rust-lang/crates.io-index";

/// The tables of a manifest that ship with a crate.
const SHIPPED: &[&str] = &["dependencies", "build-dependencies"];

/// The value of `key`, which must be there.
fn field<'a>(json: &'a Json, key: &str) -> Result<&'a Json, String> {
    match json {
        Json::Object(fields) => fields.get(key),
        _ => None,
    }
    .ok_or_else(|| format!("cargo metadata has no `{key}`"))
}

fn text(json: &Json, key: &str) -> Result<String, String> {
    match field(json, key)? {
        Json::Text(text) => Ok(text.clone()),
        other => Err(format!("cargo metadata: `{key}` is {other:?}")),
    }
}

fn list<'a>(json: &'a Json, key: &str) -> Result<&'a [Json], String> {
    match field(json, key)? {
        Json::List(items) => Ok(items),
        other => Err(format!("cargo metadata: `{key}` is {other:?}")),
    }
}

struct Package {
    name: String,
    crates_io: bool,
    manifest: String,
    /// Name, path and table of what the manifest declares.
    declares: Vec<(String, Option<String>, &'static str)>,
}

/// The table that Cargo's `kind` of a dependency stands for.
fn table(json: &Json) -> Result<&'static str, String> {
    match field(json, "kind")? {
        Json::Null => Ok("dependencies"),
        Json::Text(kind) if kind == "dev" => Ok("dev-dependencies"),
        Json::Text(kind) if kind == "build" => Ok("build-dependencies"),
        other => Err(format!("cargo metadata: unknown kind {other:?}")),
    }
}

/// A package id and the kind of table that names it.
type Edge = (String, &'static str);

pub struct Graph {
    root: String,
    packages: BTreeMap<String, Package>,
    members: BTreeSet<String>,
    edges: BTreeMap<String, BTreeSet<Edge>>,
}

impl Graph {
    /// Reads the output of [`metadata`]. A field that Cargo added is ignored,
    /// as its documentation asks. A missing or different one is an error.
    pub fn read(metadata: &str) -> Result<Self, String> {
        let json = json::parse(metadata)?;
        let version = field(&json, "version")?;
        if *version != Json::Number("1".into()) {
            return Err(format!("cargo metadata: `version` is {version:?}, not 1"));
        }
        let mut out = Self {
            root: text(&json, "workspace_root")?,
            packages: BTreeMap::new(),
            members: BTreeSet::new(),
            edges: BTreeMap::new(),
        };
        for package in list(&json, "packages")? {
            let crates_io = match field(package, "source")? {
                Json::Null => false,
                _ => text(package, "source")? == CRATES_IO,
            };
            let mut declares = Vec::new();
            for dep in list(package, "dependencies")? {
                // Cargo leaves `path` out for a dependency without one.
                let path = match field(dep, "path") {
                    Ok(_) => Some(text(dep, "path")?),
                    Err(_) => None,
                };
                declares.push((text(dep, "name")?, path, table(dep)?));
            }
            let read = Package {
                declares,
                name: text(package, "name")?,
                crates_io,
                manifest: text(package, "manifest_path")?,
            };
            out.packages.insert(text(package, "id")?, read);
        }
        for member in list(&json, "workspace_members")? {
            let Json::Text(id) = member else {
                return Err(format!("cargo metadata: the member {member:?}"));
            };
            out.members.insert(out.known(id)?);
        }
        if out.members.is_empty() {
            return Err("cargo metadata has no members".into());
        }
        for node in list(field(&json, "resolve")?, "nodes")? {
            let id = out.known(&text(node, "id")?)?;
            let mut edges = BTreeSet::new();
            for dep in list(node, "deps")? {
                let to = out.known(&text(dep, "pkg")?)?;
                let kinds = list(dep, "dep_kinds")?;
                if kinds.is_empty() {
                    return Err(format!("cargo metadata has no `dep_kinds` for {to}"));
                }
                for kind in kinds {
                    edges.insert((to.clone(), table(kind)?));
                }
            }
            out.edges.insert(id, edges);
        }
        if out.edges.len() != out.packages.len() {
            return Err(format!(
                "cargo metadata has {} packages, but `resolve` does not have {} nodes",
                out.packages.len(),
                out.packages.len()
            ));
        }
        out.add_edges_without_a_library()?;
        Ok(out)
    }

    /// Cargo leaves an edge out of `resolve` when the package has no library.
    /// Each dependency that a member declares must be an edge here too. Those
    /// of another package can be inactive, so they are not looked at.
    fn add_edges_without_a_library(&mut self) -> Result<(), String> {
        let mut missing = Vec::new();
        for id in &self.members {
            for (name, path, table) in &self.packages[id].declares {
                let is_it = |to: &String| {
                    let package = &self.packages[to];
                    let manifest = path.as_ref().map(|path| format!("{path}/Cargo.toml"));
                    package.name == *name && manifest.is_none_or(|m| m == package.manifest)
                };
                let mut edges = self.edges[id].iter();
                if edges.any(|(to, kind)| kind == table && is_it(to)) {
                    continue;
                }
                let to =
                    self.packages.keys().find(|to| is_it(to)).ok_or_else(|| {
                        format!("cargo metadata has no package for `{name}` of {id}")
                    })?;
                missing.push((id.clone(), (to.clone(), *table)));
            }
        }
        for (id, edge) in missing {
            self.edges.entry(id).or_default().insert(edge);
        }
        Ok(())
    }

    fn known(&self, id: &str) -> Result<String, String> {
        if !self.packages.contains_key(id) {
            return Err(format!("cargo metadata: unknown package `{id}`"));
        }
        Ok(id.to_owned())
    }

    fn name(&self, id: &str) -> &str {
        &self.packages[id].name
    }

    fn member(&self, name: &str) -> Option<&String> {
        self.members.iter().find(|id| self.name(id) == name)
    }

    /// Every package that `id` uses, directly or through another one. `dev`
    /// adds its own dev-dependencies. Those of another package are not built.
    fn reach(&self, id: &str, dev: bool) -> BTreeSet<&String> {
        let mut seen = BTreeSet::new();
        let mut todo = vec![(id, dev)];
        while let Some((id, dev)) = todo.pop() {
            for (to, table) in &self.edges[id] {
                if (dev || SHIPPED.contains(table)) && seen.insert(to) {
                    todo.push((to, false));
                }
            }
        }
        seen
    }
}

/// Every way the graph breaks `ALLOWED`, `THIRD_PARTY` or a boundary.
pub fn problems(graph: &Graph) -> Vec<String> {
    let mut out = Vec::new();
    for id in &graph.members {
        let krate = graph.name(id);
        let manifest = &graph.packages[id].manifest;
        if *manifest != format!("{}/crates/{krate}/Cargo.toml", graph.root) {
            out.push(format!(
                "`{krate}` is a member at {manifest}. Only crates/{krate}/ is checked for its lints."
            ));
        }
        let mut foreign = BTreeSet::new();
        for (to, table) in &graph.edges[id] {
            let dep = graph.name(to);
            let listed = allowed(krate, table)
                .iter()
                .any(|entry| entry.split('/').next() == Some(dep));
            if !listed {
                out.push(format!(
                    "crates/{krate}: [{table}] `{dep}` is not in `ALLOWED` in crates/xtask/tests/lint_policy.rs for this crate and table."
                ));
            }
            let third_party = THIRD_PARTY.iter().any(|(name, _)| *name == dep);
            let known = if third_party {
                graph.packages[to].crates_io
            } else {
                graph.members.contains(to)
            };
            if !known {
                foreign.insert(dep);
            }
        }
        for dep in foreign {
            out.push(format!(
                "crates/{krate}: `{dep}` is neither a member in crates/ nor in `THIRD_PARTY` from crates.io."
            ));
        }
    }
    for (id, package) in &graph.packages {
        let listed = THIRD_PARTY.iter().find(|(name, _)| *name == package.name);
        let Some((name, brings_in)) = listed else {
            continue;
        };
        for to in graph.reach(id, false) {
            let dep = graph.name(to);
            if !brings_in.contains(&dep) || !graph.packages[to].crates_io {
                out.push(format!(
                    "`{name}` brings in `{dep}`, which `THIRD_PARTY` in crates/xtask/tests/lint_policy.rs does not list for it."
                ));
            }
        }
    }
    out.extend(boundary_problems(graph));
    out
}

/// The rules between crates that `ALLOWED` must not be able to change. They
/// also see what a crate reaches through another one.
fn boundary_problems(graph: &Graph) -> Vec<String> {
    let mut out = Vec::new();
    for id in &graph.members {
        let krate = graph.name(id);
        let mut crossed = |to: &str, why: &str| {
            out.push(format!("`{krate}` reaches `{to}`. {why}"));
        };
        for to in graph.reach(id, true) {
            let dep = graph.name(to);
            let member = graph.members.contains(to);
            match krate {
                "mapfile" if member => crossed(
                    dep,
                    "It holds `unsafe` and must not see parsed types (ADR 0004).",
                ),
                "kernels" if ["gguf", "model"].contains(&dep) => {
                    crossed(dep, "Kernels know nothing about files and models.");
                }
                "engine" if dep == "server" || !member && !ENGINE_THIRD_PARTY.contains(&dep) => {
                    crossed(
                        dep,
                        "The engine has no HTTP and no JSON. A package that brings neither goes into `ENGINE_THIRD_PARTY`.",
                    );
                }
                _ => {}
            }
        }
        for to in graph.reach(id, false) {
            let dep = graph.name(to);
            if DEVELOPER_TOOLS.contains(&dep)
                && !DEVELOPER_TOOLS.contains(&krate)
                && !REVIEWED.contains(&(krate, dep))
            {
                crossed(dep, "Developer tools stay out of the runtime.");
            }
        }
        let json = |(to, _): &Edge| graph.name(to) == "serde_json";
        if krate != "server" && graph.edges[id].iter().any(json) {
            out.push(format!(
                "`{krate}` depends on `serde_json`. Only `server` may."
            ));
        }
    }
    out
}

/// Runs the Cargo that runs this test. A checkout that has its dependencies
/// needs no network for it.
pub fn cargo(root: &Path, args: &[&str]) -> Result<Output, String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    Command::new(cargo)
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("cannot run cargo: {e}"))
}

fn metadata(root: &Path) -> Result<String, String> {
    let args = "metadata --locked --all-features --format-version 1";
    let output = cargo(root, &args.split(' ').collect::<Vec<_>>())?;
    if !output.status.success() {
        return Err(format!(
            "`cargo {args}` failed. Run `cargo fetch --locked` first.\n{}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    String::from_utf8(output.stdout).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn the_resolved_workspace_keeps_the_boundaries() {
        let text = metadata(&crate::repo_root()).unwrap();
        let graph = Graph::read(&text).unwrap();
        // `memmap2` proves that the graph has more than the members.
        assert!(graph.packages.values().any(|p| p.name == "memmap2"));
        for name in crate::UNSAFE_CRATES {
            assert!(graph.member(name).is_some(), "{name}");
        }
        for (from, to) in REVIEWED {
            let from = graph.member(from).unwrap();
            let used = graph.edges[from]
                .iter()
                .any(|(id, _)| graph.name(id) == *to);
            assert!(used, "remove the unused exception for `{to}`");
        }
        let found = problems(&graph);
        assert!(found.is_empty(), "\n{}", found.join("\n"));
    }

    /// A workspace on disk that Cargo itself resolves, removed on drop.
    struct Workspace(PathBuf);

    impl Workspace {
        /// `members` holds each crate and its dependency tables.
        fn new(name: &str, members: &[(&str, &str)]) -> Self {
            let root = std::env::temp_dir().join(format!("policy-{name}-{}", std::process::id()));
            let out = Self(root);
            out.package("research/extra", "extra", "");
            out.package(
                "research/qk",
                "qk",
                "[dependencies]\nextra = { path = \"../extra\", optional = true }\n",
            );
            for (member, tables) in members {
                out.package(&format!("crates/{member}"), member, tables);
            }
            fs::write(
                out.0.join("Cargo.toml"),
                "[workspace]\nresolver = \"3\"\nmembers = [\"crates/*\"]\nexclude = [\"research\"]\n",
            )
            .unwrap();
            let locked = cargo(&out.0, &["generate-lockfile", "--offline"]).unwrap();
            assert!(locked.status.success(), "{locked:?}");
            out
        }

        fn package(&self, dir: &str, name: &str, tables: &str) {
            let dir = self.0.join(dir);
            fs::create_dir_all(dir.join("src")).unwrap();
            // `xtask` has no library here either. Cargo leaves an edge to such a
            // package out of `resolve`.
            let source = match name {
                "xtask" => ("src/main.rs", "fn main() {}"),
                _ => ("src/lib.rs", ""),
            };
            fs::write(dir.join(source.0), source.1).unwrap();
            // A build dependency needs a build script.
            fs::write(dir.join("build.rs"), "fn main() {}").unwrap();
            let package = "version = \"0.1.0\"\nedition = \"2024\"\n";
            let manifest = format!("[package]\nname = \"{name}\"\n{package}{tables}");
            fs::write(dir.join("Cargo.toml"), manifest).unwrap();
        }

        fn problems(&self) -> Vec<String> {
            problems(&Graph::read(&metadata(&self.0).unwrap()).unwrap())
        }
    }

    impl Drop for Workspace {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn listed_edges_and_an_allowed_test_edge_pass() {
        let workspace = Workspace::new(
            "allowed",
            &[
                ("bench", ""),
                ("kernels", "[features]\ntesting = []\n"),
                ("mapfile", ""),
                (
                    "gguf",
                    "[dependencies]\nkernels = { path = \"../kernels\" }\nmapfile = { path = \"../mapfile\" }\n[dev-dependencies]\nkernels = { path = \"../kernels\", features = [\"testing\"] }\n",
                ),
                (
                    "model",
                    "[dependencies]\ngguf = { path = \"../gguf\" }\n[dev-dependencies]\nbench = { path = \"../bench\" }\n",
                ),
            ],
        );
        assert_eq!(workspace.problems(), [""; 0]);
    }

    /// Each member breaks the list in one way.
    #[test]
    fn unlisted_edges_are_reported_however_they_are_written() {
        let workspace = Workspace::new(
            "unlisted",
            &[
                ("kernels", ""),
                (
                    "gguf",
                    "[dependencies]\nqk = { path = \"../../research/qk\" }\n",
                ),
                ("sampler", "[dependencies]\ngguf = { path = \"../gguf\" }\n"),
                (
                    "tokenizer",
                    "[dependencies]\ngguf = { package = \"kernels\", path = \"../kernels\" }\n",
                ),
                (
                    "bench",
                    "[dependencies]\nkernels = { path = \"../kernels\", optional = true }\n",
                ),
                (
                    "server",
                    "[target.'cfg(all(target_os = \"linux\", target_arch = \"x86_64\"))'.dependencies]\nkernels = { path = \"../kernels\" }\n[target.aarch64-apple-darwin.dependencies]\nsampler = { path = \"../sampler\" }\n",
                ),
                (
                    "model",
                    "[build-dependencies]\nkernels = { path = \"../kernels\" }\n",
                ),
                (
                    "cli",
                    "[dev-dependencies]\nmodel = { path = \"../model\" }\n",
                ),
            ],
        );
        let unlisted = |krate: &str, table: &str, dep: &str| {
            format!(
                "crates/{krate}: [{table}] `{dep}` is not in `ALLOWED` in crates/xtask/tests/lint_policy.rs for this crate and table."
            )
        };
        assert_eq!(
            workspace.problems(),
            [
                unlisted("bench", "dependencies", "kernels"),
                unlisted("cli", "dev-dependencies", "model"),
                unlisted("gguf", "dependencies", "qk"),
                "crates/gguf: `qk` is neither a member in crates/ nor in `THIRD_PARTY` from crates.io.".into(),
                unlisted("model", "build-dependencies", "kernels"),
                unlisted("sampler", "dependencies", "gguf"),
                unlisted("server", "dependencies", "kernels"),
                unlisted("server", "dependencies", "sampler"),
                unlisted("tokenizer", "dependencies", "kernels"),
            ]
        );
    }

    /// From, to, and the `kind` that Cargo writes.
    type Edges<'a> = &'a [(&'a str, &'a str, &'a str)];

    /// Cargo's output for packages that cannot be made offline. Each package
    /// is a name and a source; no source means a member.
    fn output(packages: &[(&str, &str)], edges: Edges) -> String {
        let list = |items: Vec<String>| items.join(",");
        let package = |(name, source): &(&str, &str)| {
            let source = match *source {
                "" => "null".to_owned(),
                source => format!("\"{source}\""),
            };
            format!(
                r#"{{"id":"{name}","name":"{name}","source":{source},"manifest_path":"/w/crates/{name}/Cargo.toml","dependencies":[]}}"#
            )
        };
        let node = |(name, _): &(&str, &str)| {
            let deps = edges.iter().filter(|(from, _, _)| from == name).map(|(_, to, kind)| {
                format!(r#"{{"name":"x","pkg":"{to}","dep_kinds":[{{"kind":{kind},"target":null}}]}}"#)
            });
            format!(r#"{{"id":"{name}","deps":[{}]}}"#, list(deps.collect()))
        };
        let members = packages.iter().filter(|(_, source)| source.is_empty());
        format!(
            r#"{{"version":1,"workspace_root":"/w","packages":[{}],"workspace_members":[{}],"resolve":{{"nodes":[{}]}}}}"#,
            list(packages.iter().map(package).collect()),
            list(members.map(|(name, _)| format!("\"{name}\"")).collect()),
            list(packages.iter().map(node).collect()),
        )
    }

    fn read(packages: &[(&str, &str)], edges: Edges) -> Graph {
        Graph::read(&output(packages, edges)).unwrap()
    }

    #[test]
    fn a_crates_io_package_may_bring_in_only_what_is_listed() {
        let packages = [
            ("mapfile", ""),
            ("memmap2", CRATES_IO),
            ("libc", CRATES_IO),
            ("other", CRATES_IO),
        ];
        let listed = [("mapfile", "memmap2", "null"), ("memmap2", "libc", "null")];
        assert_eq!(problems(&read(&packages, &listed)), [""; 0]);
        let more = [listed[0], listed[1], ("libc", "other", "\"build\"")];
        assert_eq!(
            problems(&read(&packages, &more)),
            [
                "`memmap2` brings in `other`, which `THIRD_PARTY` in crates/xtask/tests/lint_policy.rs does not list for it."
            ]
        );
    }

    /// Only `--all-features` puts such a package in the graph.
    #[test]
    fn a_package_behind_a_feature_of_another_package_is_seen() {
        let qk = "[features]\nmore = [\"qk/extra\"]\n[dependencies]\nqk = { path = \"../../research/qk\" }\n";
        let workspace = Workspace::new("feature", &[("sampler", qk)]);
        let graph = Graph::read(&metadata(&workspace.0).unwrap()).unwrap();
        let reached = graph.reach(graph.member("sampler").unwrap(), false);
        let names: Vec<_> = reached.iter().map(|id| graph.name(id)).collect();
        assert_eq!(names, ["extra", "qk"]);
    }

    #[test]
    fn an_edge_to_a_package_without_a_library_is_seen() {
        let workspace = Workspace::new(
            "no-library",
            &[
                (
                    "sampler",
                    "[dependencies]\nxtask = { path = \"../xtask\" }\n",
                ),
                ("xtask", ""),
            ],
        );
        let found = workspace.problems();
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(
            found[0].starts_with("crates/sampler: [dependencies] `xtask` is not in"),
            "{found:?}"
        );
        assert!(
            found[1].starts_with("`sampler` reaches `xtask`"),
            "{found:?}"
        );
    }

    #[test]
    fn a_package_that_comes_from_elsewhere_through_another_is_reported() {
        let graph = read(
            &[
                ("mapfile", ""),
                ("memmap2", CRATES_IO),
                ("libc", "git+https://example.com/libc"),
            ],
            &[("mapfile", "memmap2", "null"), ("memmap2", "libc", "null")],
        );
        let found = problems(&graph);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].starts_with("`memmap2` brings in `libc`"),
            "{found:?}"
        );
    }

    #[test]
    fn a_listed_name_from_another_source_is_reported() {
        for source in [
            "git+https://example.com/memmap2",
            "registry+https://example.com/index",
        ] {
            let graph = read(
                &[("mapfile", ""), ("memmap2", source)],
                &[("mapfile", "memmap2", "null")],
            );
            let found = problems(&graph);
            assert_eq!(found.len(), 1, "{found:?}");
            assert!(found[0].contains("`memmap2` is neither"), "{found:?}");
        }
        // A workspace crate's name on crates.io is another crate.
        let graph = Graph::read(&output(
            &[("gguf", ""), ("kernels", CRATES_IO)],
            &[("gguf", "kernels", "null")],
        ))
        .unwrap();
        let found = problems(&graph);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("`kernels` is neither"), "{found:?}");
    }

    #[test]
    fn a_member_outside_crates_is_reported() {
        let text = output(&[("sampler", "")], &[]);
        let (before, after) = text.split_once("/w/crates/sampler/").unwrap();
        let moved = format!("{before}/w/tools/sampler/{after}");
        let found = problems(&Graph::read(&moved).unwrap());
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].starts_with("`sampler` is a member at /w/tools/sampler/"),
            "{found:?}"
        );
    }

    /// The boundaries hold even for an edge that someone added to `ALLOWED`.
    #[test]
    fn a_crossed_boundary_is_reported_whatever_the_list_says() {
        let packages = [
            ("bench", ""),
            ("cli", ""),
            ("engine", ""),
            ("gguf", ""),
            ("kernels", ""),
            ("mapfile", ""),
            ("model", ""),
            ("sampler", ""),
            ("server", ""),
            ("xtask", ""),
            ("memmap2", CRATES_IO),
            ("libc", CRATES_IO),
            ("tiny_http", CRATES_IO),
            ("serde_json", CRATES_IO),
        ];
        let mapping = [("mapfile", "memmap2", "null"), ("memmap2", "libc", "null")];
        let crossed =
            |edges: Edges| boundary_problems(&read(&packages, &[&mapping, edges].concat()));
        for edges in [
            &[][..],
            &[("cli", "bench", "null")],
            &[("model", "bench", "\"dev\"")],
            &[("engine", "gguf", "null"), ("gguf", "mapfile", "null")],
            &[
                ("server", "engine", "null"),
                ("server", "serde_json", "null"),
            ],
        ] {
            assert_eq!(crossed(edges), [""; 0], "{edges:?}");
        }
        let cases: &[(Edges, &str)] = &[
            (
                &[("mapfile", "sampler", "\"dev\"")],
                "`mapfile` reaches `sampler`",
            ),
            (
                &[("kernels", "gguf", "\"dev\"")],
                "`kernels` reaches `gguf`",
            ),
            (
                &[("kernels", "model", "\"build\"")],
                "`kernels` reaches `model`",
            ),
            (
                &[
                    ("kernels", "sampler", "\"dev\""),
                    ("sampler", "gguf", "null"),
                ],
                "`kernels` reaches `gguf`",
            ),
            (&[("engine", "server", "null")], "`engine` reaches `server`"),
            (
                &[("engine", "tiny_http", "null")],
                "`engine` reaches `tiny_http`",
            ),
            (
                &[
                    ("engine", "sampler", "null"),
                    ("sampler", "tiny_http", "null"),
                ],
                "`engine` reaches `tiny_http`",
            ),
            (
                &[("xtask", "serde_json", "\"dev\"")],
                "`xtask` depends on `serde_json`",
            ),
            (&[("sampler", "bench", "null")], "`sampler` reaches `bench`"),
            (&[("cli", "xtask", "null")], "`cli` reaches `xtask`"),
            // The exception is for the edge of `cli`, not for what else it uses.
            (
                &[("cli", "bench", "null"), ("bench", "xtask", "null")],
                "`cli` reaches `xtask`",
            ),
        ];
        for (edges, rule) in cases {
            let found = crossed(edges);
            assert_eq!(found.len(), 1, "{edges:?}\n{found:?}");
            assert!(found[0].starts_with(rule), "{edges:?}\n{found:?}");
        }
    }

    #[test]
    fn output_this_reader_does_not_understand_is_an_error() {
        let good = output(
            &[("gguf", ""), ("kernels", "")],
            &[("gguf", "kernels", "null")],
        );
        assert!(Graph::read(&good).is_ok());
        for (from, to, why) in [
            ("\"version\":1", "\"version\":2", "`version`"),
            ("\"resolve\":{", "\"resolved\":{", "no `resolve`"),
            ("\"nodes\"", "\"node\"", "no `nodes`"),
            (
                "\"pkg\":\"kernels\"",
                "\"pkg\":\"k\"",
                "unknown package `k`",
            ),
            ("\"kind\":null", "\"kind\":\"artifact\"", "unknown kind"),
            ("[{\"kind\":null,\"target\":null}]", "[]", "no `dep_kinds`"),
            (
                "\"workspace_members\":[\"gguf\"",
                "\"workspace_members\":[\"g\"",
                "unknown package `g`",
            ),
            (
                "{\"id\":\"kernels\",\"deps\":[]}",
                "{\"id\":\"gguf\",\"deps\":[]}",
                "2 nodes",
            ),
            ("\"source\":null", "\"source\":1", "`source`"),
            (
                "\"dependencies\":[]",
                "\"dependencies\":[{\"name\":\"z\",\"kind\":null}]",
                "no package for `z`",
            ),
            (
                "\"workspace_members\":[\"gguf\",\"kernels\"]",
                "\"workspace_members\":[]",
                "no members",
            ),
        ] {
            let bad = crate::swap(&good, from, to);
            let error = Graph::read(&bad).err().unwrap_or_default();
            assert!(error.contains(why), "{from} -> {to}: {error:?}");
        }
    }
}
