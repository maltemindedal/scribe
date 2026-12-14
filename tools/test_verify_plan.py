"""Exercise the advisory planner in disposable repositories."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PLAN = Path(__file__).resolve().with_name("verify_plan.py")


class PlanTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        self.git("init", "-q")
        self.write("README.md")
        self.git("add", ".")
        self.commit()

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
            cwd=self.root, env=self.env,
        )

    def commit(self):
        self.git("commit", "-qm", "fixture")

    def write(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n")
        return path

    def plan(self, base="HEAD", success=True):
        result = subprocess.run(
            [sys.executable, "-I", PLAN, base], cwd=self.root,
            env=self.env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode == 0, success, result)
        return result.stdout

    def test_clean_docs_and_invalid_refs(self):
        self.assertIn("No changes", self.plan())
        self.write("docs/new.md")
        self.assertIn("cargo xtask docs-check", self.plan())
        self.assertNotIn("cargo test ", self.plan())
        for base in ["missing", "--help", "", "HEAD..HEAD"]:
            self.assertNotIn("Suggested checks", self.plan(base, success=False))

    def test_ambiguous_ref(self):
        self.git("branch", "base")
        self.git("tag", "base")
        self.git("config", "core.warnAmbiguousRefs", "false")
        self.plan("base", success=False)
        self.assertIn("No changes", self.plan("refs/heads/base"))

    def test_clean_filter_is_not_run(self):
        self.git("config", "filter.test.clean", "touch marker && cat")
        self.git("config", "filter.test.required", "true")
        self.write(".gitattributes").write_text("*.md filter=test\n")
        (self.root / "README.md").write_text("updated\n")
        output = self.plan()
        self.assertFalse((self.root / "marker").exists())
        self.assertIn("unstaged 'README.md'", output)

    def test_missing_tree_is_not_fetched(self):
        self.write("crates/cli/src/main.rs")
        self.git("add", ".")
        self.commit()
        self.git("config", "uploadpack.allowFilter", "true")
        clone = self.root / "thin"
        self.git("clone", "-q", "--no-local", "--filter=tree:0", ".", clone)
        self.root = clone
        packs = clone / ".git/objects/pack"
        before = set(packs.iterdir())
        self.plan("HEAD~1", success=False)
        self.assertEqual(set(packs.iterdir()), before)

    def test_layers_and_rename_are_independent(self):
        old = self.write("crates/kernels/src/old.rs")
        deleted = self.write("crates/bench/tests/gone.rs")
        self.git("add", ".")
        self.commit()
        base = self.git("rev-parse", "HEAD").decode().strip()
        new = self.root / "crates/cli/src/new.rs"
        new.parent.mkdir(parents=True)
        self.git("mv", old, new)
        self.commit()
        self.write("crates/engine/src/lib.rs")
        self.git("add", ".")
        deleted.unlink()
        self.write("crates/sampler/src/a b\nc.rs")
        index = self.root / ".git/index"
        before = index.read_bytes()
        output = self.plan(base)
        self.assertEqual(index.read_bytes(), before)
        self.assertEqual({p.name for p in self.root.iterdir()}, {".git", "README.md", "crates"})
        self.assertIn("untracked 'crates/sampler/src/a b\\nc.rs'", output)
        self.assertIn("cargo test -p bench -p cli -p engine -p gguf -p kernels -p sampler", output)
        for command in ["verify.sh cli", "verify.sh model-test", "verify.sh reference",
                        "cargo test -p bench -- --ignored"]:
            self.assertIn(command, output)

    def test_shared_inputs_widen_even_when_reverted_in_worktree(self):
        for name in ["Cargo.lock", "crates/cli/Cargo.toml", "crates/xtask/models.toml",
                     ".cargo/config.toml", "unknown", "crates/new/src/lib.rs"]:
            with self.subTest(name=name):
                path = self.write(name)
                self.git("add", name)
                path.unlink()
                output = self.plan()
                self.assertIn("cargo test --workspace", output)
                self.assertIn("verify.sh conformance", output)
                self.assertIn("verify.sh cli", output)
                self.git("restore", "--staged", name)

    def test_fixtures(self):
        for name in ["tools/gguf_dump.py", "crates/gguf/tests/golden/a.json",
                     "fuzz/corpus/parse/minimal"]:
            path = self.write(name)
            output = self.plan()
            self.assertIn("cargo test -p gguf", output)
            self.assertIn("verify.sh model-test", output)
            path.unlink()

    def test_package_selection_covers_cargo_dependents(self):
        metadata = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--frozen", "--format-version", "1"],
            cwd=PLAN.parents[1],
        ))
        for package in metadata["packages"]:
            name = package["name"]
            path = self.write(f"crates/{name}/src/lib.rs")
            output = self.plan()
            self.assertIn(f"-p {name}", output)
            for other in metadata["packages"]:
                if any(dep["name"] == name for dep in other["dependencies"]):
                    self.assertIn(f"-p {other['name']}", output)
            path.unlink()


if __name__ == "__main__":
    unittest.main(verbosity=2)
