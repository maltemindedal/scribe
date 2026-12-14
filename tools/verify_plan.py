#!/usr/bin/env -S python3 -I
"""Suggest Scribe checks from the repository root. Only Git runs during planning."""

import os
import subprocess
import sys


# Keep planning independent of Cargo, toolchain installation and build scripts.
# test_verify_plan.py compares these edges with Cargo metadata.
PACKAGES = set("bench cli engine gguf kernels mapfile model sampler server tokenizer xtask".split())
CONSUMERS = {"kernels": {"gguf"}, "mapfile": {"gguf"}}
VERIFY = ".agents/skills/verify-scribe/scripts/verify.sh"


def git(*args):
    result = subprocess.run(
        ["git", "--no-optional-locks", "--no-lazy-fetch", "-c", "core.fsmonitor=false",
         "-c", "core.warnAmbiguousRefs=true", *args], capture_output=True,
    )
    if result.stderr:
        sys.stderr.buffer.write(result.stderr)
    result.check_returncode()
    # Ambiguous shorthand can resolve to the wrong commit with exit status 0.
    if args[0] == "rev-parse" and result.stderr:
        raise ValueError("use an unambiguous, fully qualified ref")
    return result.stdout


def changes(base):
    if git("rev-parse", "--show-prefix") != b"\n":
        raise ValueError("run from the repository root")
    ref = git("rev-parse", "--verify", "--end-of-options", base + "^{commit}").strip()
    head = git("rev-parse", "--verify", "HEAD").strip()
    ancestor = git("merge-base", ref, head).strip()
    print(f"Merge base {ancestor.decode()}  HEAD {head.decode()}")
    # Separate comparisons keep changes visible even when the next layer undoes
    # them. Disabling rename detection includes both the old and new paths.
    flags = ("-z", "--name-only", "--no-renames", "--no-ext-diff",
             "--no-textconv", "--ignore-submodules=none")
    # Even a name-only diff can run filters selected by .gitattributes.
    # Override only these Git invocations, without reading any filter values.
    overrides = []
    for key in git("config", "--null", "--name-only", "--list").split(b"\0"):
        if key.startswith(b"filter.") and key.endswith((b".clean", b".process", b".required")):
            value = b"false" if key.endswith(b".required") else b""
            overrides.extend(["-c", key + b"=" + value])
    paths = set()
    for layer, args in [
        ("branch", ("diff", *flags, ancestor, head, "--")),
        ("staged", ("diff", *flags, "--cached", head, "--")),
        ("unstaged", ("diff", *flags, "--")),
        ("untracked", ("ls-files", "-z", "--others", "--exclude-standard")),
    ]:
        for raw in git(*overrides, *args).split(b"\0"):
            if raw:
                path = os.fsdecode(raw)
                print(f"  {layer} {path!a}")
                paths.add(path)
    return paths


def plan(paths):
    packages = set()
    broad = False
    for path in sorted(paths):
        parts = path.split("/")
        if (len(parts) >= 4 and parts[0] == "crates" and parts[1] in PACKAGES
                and parts[2] in ("src", "tests") and path.endswith(".rs")):
            packages.add(parts[1])
        elif path.startswith("crates/gguf/tests/golden/") or path in (
            "tools/gguf_dump.py", "tools/requirements-gguf.txt", "fuzz/corpus/parse/minimal"
        ):
            packages.add("gguf")
        elif path == "crates/xtask/models.toml":
            print("Model pins feed xtask, GGUF tests and reference dumps")
            broad = True
        elif path.startswith("tools/llama.cpp/"):
            packages.add("bench")
        elif path.endswith(".md") and (path.startswith("docs/") or "/" not in path):
            continue  # docs-check below
        else:
            print(f"Shared or unknown input {path!a} -> workspace and fixture checks")
            broad = True

    if not paths:
        print("No changes found. No focused selection.")
    print("Suggested checks (debug by default)")
    print("  export RUSTFLAGS='-D warnings'")
    print("  cargo xtask docs-check")
    if broad:
        packages = PACKAGES
        print("  cargo test --workspace")
        print("  python3 -I tools/test_verify_plan.py")
    elif packages:
        pending = list(packages)
        while pending:
            source = pending.pop()
            for consumer in CONSUMERS.get(source, set()) - packages:
                print(f"  Include {consumer} because it uses {source}")
                packages.add(consumer)
                pending.append(consumer)
        print("  cargo test " + " ".join("-p " + p for p in sorted(packages)))

    if packages & {"cli", "server"}:
        print(f"  {VERIFY} cli")
        print(f"  {VERIFY} server  # stub, SKIP is unverified")
    if packages & {"gguf", "xtask", "bench"}:
        print("Real fixtures (ignored by default, fetch the CI set first)")
        print(f"  SCRIBE_VERIFY_SET=ci {VERIFY} models")
        if packages & {"gguf", "xtask"}:
            print(f"  {VERIFY} model-test  # debug, mutation profile and eager RSS control")
            print(f"  {VERIFY} conformance  # gguf==0.19.0")
        if "bench" in packages:
            print("In a separate worktree with its own CI models (see verification guide)")
            print(f"  {VERIFY} reference  # build llama.cpp and compare dumps")
            print("  cargo test -p bench -- --ignored")
    if any(p.startswith("fuzz/") for p in paths):
        print("Outside the workspace (see model guide for prerequisites): bash fuzz/run.sh")
    print("Check callers and excluded tools, fuzz and research separately.")
    print("Before PR: keep fmt, Clippy, workspace and CI model tests, verify.sh all")
    print("and independent review. See docs/guides/verification.md for commands.")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1] or sys.argv[1].startswith("-"):
        sys.exit("usage: python3 -I tools/verify_plan.py <base-ref>")
    print("Advisory only. No checks run. Review commands before running them.")
    try:
        plan(changes(sys.argv[1]))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Cannot plan: {error}\nCheck the base and Git history. Keep full gates.")
