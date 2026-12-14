#!/usr/bin/env bash
# Drive Scribe the way a contributor or API client does and keep the evidence.
set -uo pipefail

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
umask 077
if [ -n "${SCRIBE_VERIFY_ARTIFACTS:-}" ]; then
  ART="$SCRIBE_VERIFY_ARTIFACTS"
  mkdir -p "$ART" || exit 1
elif [ -n "${SCRIBE_VERIFY_RUN:-}" ]; then
  ART="/tmp/scribe-verify/$SCRIBE_VERIFY_RUN"
  mkdir -p "$ART" || exit 1
else
  mkdir -p /tmp/scribe-verify || exit 1
  ART="$(mktemp -d /tmp/scribe-verify/run.XXXXXXXX)" || exit 1
fi
ART="$(cd "$ART" && pwd -P)" || exit 1
cd "$ROOT" || exit 1

# Cargo runs tests from each crate, while xtask runs from the workspace root.
# Keep both on the same files that the model preflight inspected.
case "${SCRIBE_MODELS:-}" in
  "") unset SCRIBE_MODELS ;;
  /*) ;;
  *) export SCRIBE_MODELS="$ROOT/$SCRIBE_MODELS" ;;
esac

# run <name> <cmd...>: records command, stdout, stderr and exit code under $ART/<name>.*
run() {
  local name="$1"; shift
  printf '%q ' "$@" > "$ART/$name.cmd"; echo >> "$ART/$name.cmd"
  local rc=0
  "$@" > "$ART/$name.stdout" 2> "$ART/$name.stderr" || rc=$?
  echo "$rc" > "$ART/$name.exit"
  echo "[$name] exit=$rc  ($ART/$name.*)"
  return "$rc"
}

expect() {
  local desc="$1" file="$2" pattern="$3"
  if grep -qE -- "$pattern" "$file"; then echo "  PASS $desc"; else echo "  FAIL $desc (no /$pattern/ in $file)"; FAILED=1; fi
}

FAILED=0
SKIPPED=0

doctor() {
  echo "artifacts: $ART"
  echo "repo: $ROOT @ $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"
  echo "arch: $(uname -m)"
  command -v cargo >/dev/null || { echo "  FAIL cargo not on PATH"; return 1; }
  local rv; rv="$(rustc --version)"; echo "rustc: $rv"
  local ver="${rv#rustc }"; ver="${ver%% *}"; local maj="${ver%%.*}" min; min="${ver#*.}"; min="${min%%.*}"
  (( maj > 1 || (maj == 1 && min >= 99) )) && echo "  PASS toolchain >= 1.99 (pinned in rust-toolchain.toml)" || { echo "  FAIL toolchain $ver is older than 1.99"; return 1; }
  command -v curl >/dev/null && echo "  PASS curl present ($(curl --version | head -1 | cut -d' ' -f2), needs >= 7.71 for models fetch)" || echo "  WARN curl missing: models fetch will fail"
  echo "models dir: ${SCRIBE_MODELS:-$ROOT/models} ($(ls "${SCRIBE_MODELS:-$ROOT/models}" 2>/dev/null | grep -c . ) files)"
}

build() { run build cargo build --workspace; }

test_ws() {
  run test cargo test --workspace --no-fail-fast || FAILED=1
  grep -E "^test result:" "$ART/test.stdout" > "$ART/test.summary"
  local total bad; total="$(wc -l < "$ART/test.summary")"; bad="$(grep -vc "^test result: ok" "$ART/test.summary")"
  if [ "$total" -gt 0 ] && [ "$bad" -eq 0 ] && [ "$(cat "$ART/test.exit")" = 0 ]; then echo "  PASS all $total test result lines are ok"; else echo "  FAIL $bad of $total test result lines are not ok (exit $(cat "$ART/test.exit"))"; FAILED=1; fi
  echo "  $(awk '{p+=$4; i+=$8} END {print p" passed, "i" ignored across "NR" binaries"}' "$ART/test.summary")"
}

cli() {
  build || { FAILED=1; return; }
  local bin="${CARGO_TARGET_DIR:-$ROOT/target}/debug/scribe" ver name
  ver="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
  printf 'scribe %s\n' "$ver" > "$ART/version.expected"
  run cli-version "$bin" --version
  run cli-V "$bin" -V
  run cli-extra "$bin" --version extra
  run cli-help "$bin" --help
  run cli-h "$bin" -h
  run cli-noargs "$bin"
  for name in cli-version cli-V cli-extra cli-help cli-h cli-noargs; do
    expect "$name exits 0" "$ART/$name.exit" "^0$"
    if [ -s "$ART/$name.stderr" ]; then echo "  FAIL $name wrote stderr"; FAILED=1; fi
  done
  for name in cli-version cli-V cli-extra; do
    diff -u "$ART/version.expected" "$ART/$name.stdout" || FAILED=1
  done
  expect "--help prints usage" "$ART/cli-help.stdout" "^Usage: scribe <COMMAND>$"
  expect "--help lists help" "$ART/cli-help.stdout" '^[[:space:]]+-h, --help[[:space:]]+Print help$'
  expect "--help lists version" "$ART/cli-help.stdout" '^[[:space:]]+-V, --version[[:space:]]+Print version$'
  for name in cli-h cli-noargs; do
    diff -u "$ART/cli-help.stdout" "$ART/$name.stdout" || FAILED=1
  done
  run cli-unknown "$bin" foo
  expect "unknown command exits 1" "$ART/cli-unknown.exit" "^1$"
  if [ -s "$ART/cli-unknown.stdout" ]; then echo "  FAIL unknown command wrote stdout"; FAILED=1; fi
  { printf "error: unknown command 'foo'\n\n"; cat "$ART/cli-help.stdout"; echo; } > "$ART/unknown.expected"
  diff -u "$ART/unknown.expected" "$ART/cli-unknown.stderr" || FAILED=1

  run cli-card cargo test -p gguf --test conformance -- --exact gguf_card_cli || FAILED=1
  expect "gguf-card fixture passes" "$ART/cli-card.stdout" '^test gguf_card_cli \.\.\. ok$'
}

source .agents/skills/verify-scribe/scripts/models.sh || exit 1

fixture() {
  run artifacts bash .agents/skills/verify-scribe/scripts/test-artifacts.sh || FAILED=1
  # Keep the subshell outside an if/|| list so its errexit checks stay active.
  model_fixture
  if [ "$?" != 0 ]; then FAILED=1; fi
}

pr() {
  doctor || { FAILED=1; return; }
  export RUSTFLAGS="-D warnings"
  unset CARGO_ENCODED_RUSTFLAGS
  run fmt cargo fmt --all --check || FAILED=1
  run clippy cargo clippy --workspace --all-targets -- -D warnings || FAILED=1
  test_ws
  cli
  fixture
  [ "$FAILED" = 0 ] || return
  SCRIBE_VERIFY_SET=ci models pr || { FAILED=1; return; }
  model_test
}

model_test() {
  unset SCRIBE_EAGER_READ
  run model-test cargo test --workspace -- --ignored --show-output \
    --skip llama_cpp_logits_have_zero_kld_with_themselves_and_not_with_a_perturbed_copy \
    --skip seeded_header_mutations_do_not_panic --exact || FAILED=1
  run model-test-mutation cargo test -p gguf --test conformance --profile mutation -- --ignored --show-output --exact seeded_header_mutations_do_not_panic || FAILED=1
  local test
  for test in parses_qwen3_0_6b_q8_0 tensor_bytes_over_every_qwen3_tensor_is_a_lookup \
    open_qwen3_does_not_resident_the_file card_matches_committed_goldens \
    stories260k_every_header_prefix_is_an_error; do
    expect "$test passes" "$ART/model-test.stdout" "^test $test \.\.\. ok$"
  done
  expect "mutation test passes" "$ART/model-test-mutation.stdout" '^test seeded_header_mutations_do_not_panic \.\.\. ok$'
  expect "resident-set report is present" "$ART/model-test.stdout" "^rss vmrss_before_kib=[0-9]+ vmrss_after_open_kib=[0-9]+ "
  grep '^rss ' "$ART/model-test.stdout" > "$ART/model-test.rss" || true
  # Opening with MAP_POPULATE must fail the same assertion. The exit code is the proof.
  run model-test-eager env SCRIBE_EAGER_READ=1 cargo test -p gguf --test resident -- --ignored --nocapture --exact open_qwen3_does_not_resident_the_file || true
  if [ "$(cat "$ART/model-test-eager.exit")" != 0 ] && grep -q "open grew VmRSS" "$ART/model-test-eager.stdout" "$ART/model-test-eager.stderr"; then
    echo "  PASS eager populate of the model file fails the resident-set check"
  else
    echo "  FAIL eager populate of the model file was accepted (exit $(cat "$ART/model-test-eager.exit"))"
    FAILED=1
  fi
}

reference() {
  local models="${SCRIBE_MODELS:-$ROOT/models}"
  for t in cmake c++ git; do
    command -v "$t" >/dev/null || { echo "  SKIP reference: $t not installed (tools/llama.cpp/build.sh needs git, cmake and a C++17 compiler)"; SKIPPED=1; return; }
  done
  for m in stories15M-q8_0 Qwen3-0.6B-Q8_0; do
    [ -f "$models/$m.gguf" ] || { echo "  SKIP reference: $models/$m.gguf missing (run verify.sh models)"; SKIPPED=1; return; }
  done
  run reference-run bash tools/llama.cpp/run.sh || FAILED=1
  expect "run.sh dumped stories15M-q8_0 (17 tokens)" "$ART/reference-run.stdout" "^dumped stories15M-q8_0 len=17: "
  expect "run.sh dumped Qwen3-0.6B-Q8_0 (17 tokens)" "$ART/reference-run.stdout" "^dumped Qwen3-0.6B-Q8_0 len=17: "
  local m d k
  for m in stories15M-q8_0 Qwen3-0.6B-Q8_0; do
    # llama-perplexity against its own base: the mean is float noise around 0, not exactly 0. It prints
    # with 6 decimals; three runs measured 0.000000 (stories15M) and 0.000001 +/- 0.000001 (Qwen3), max
    # 5.3e-5 per token. 1e-5 is 10x the measured mean and still far below real drift (repacking: ~4e-3).
    k="$(sed -n "s/^llama-perplexity self-KLD for $m: Mean *KLD: *\([-0-9.e]*\).*/\1/p" "$ART/reference-run.stdout")"
    if [ -n "$k" ] && awk -v k="$k" 'BEGIN { exit !(k <= 1e-5 && k >= -1e-5) }'; then
      echo "  PASS $m llama-perplexity self KLD $k is ~0"
    else
      echo "  FAIL $m llama-perplexity self KLD '$k' is not within 1e-5 of 0"; FAILED=1
    fi
    d="$models/reference/llama.cpp/$m/17"
    expect "$m dump ran with --no-repack" "$d/BUILD_INFO" "^llama_args=.* -nr"
    expect "$m dump records llama.cpp's system_info" "$d/BUILD_INFO" "^system_info: "
    expect "$m dump records the llama.cpp commit" "$d/BUILD_INFO" "^llama_cpp_commit=$(sed -n 's/^commit=//p' tools/llama.cpp/PIN)$"
    expect "$m dump records the build flags" "$d/BUILD_INFO" "^cmake_flags=.*-DGGML_METAL=OFF"
    run "reference-self-$m" cargo run -q --release -p bench --bin compare -- "$d" "$d" --max-kld 0 --min-same-top 100
    expect "$m logits vs themselves: mean KLD 0" "$ART/reference-self-$m.stdout" "^check mean_kld <= 0e0: PASS$"
    expect "$m self compare exits 0" "$ART/reference-self-$m.exit" "^0$"
    run "reference-perturb-$m" cargo run -q --release -p bench --bin compare -- "$d" - --perturb 1e-3 --max-kld 0
    expect "$m logits vs a 1e-3 perturbed copy: KLD above 0, so the check fails" "$ART/reference-perturb-$m.stdout" "^check mean_kld <= 0e0: FAIL$"
    expect "$m perturbed compare exits 1" "$ART/reference-perturb-$m.exit" "^1$"
  done
  # Determinism: a second multi-threaded run must reproduce the Qwen3 dump bit for bit.
  d="$models/reference/llama.cpp/Qwen3-0.6B-Q8_0/17"
  cp "$d/SHA256SUMS" "$ART/reference-first.sha256"
  run reference-rerun env LENGTHS=17 bash tools/llama.cpp/run.sh Qwen3-0.6B-Q8_0 || FAILED=1
  if cmp -s "$ART/reference-first.sha256" "$d/SHA256SUMS"; then
    echo "  PASS Qwen3-0.6B-Q8_0 rerun reproduces SHA256SUMS ($(sed -n 's/^threads=//p' "$d/BUILD_INFO") threads)"
  else
    echo "  FAIL Qwen3-0.6B-Q8_0 rerun gave different tensors; see $ART/reference-first.sha256"; FAILED=1
  fi
}

conformance() {
  if ! python3 -c 'import importlib.metadata as m, sys
try:
    sys.exit(0 if m.version("gguf") == "0.19.0" else 1)
except m.PackageNotFoundError:
    sys.exit(1)' >/dev/null 2>&1; then
    echo "  SKIP conformance: python3 cannot import gguf at version 0.19.0"
    echo "skipped: python3 cannot import gguf==0.19.0" > "$ART/conformance.skip"
    SKIPPED=1
    return
  fi
  local models="${SCRIBE_MODELS:-$ROOT/models}"
  local dest stem tmp golden
  for dest in stories260K.gguf stories15M-q8_0.gguf SmolLM2-135M-Instruct-Q8_0.gguf Qwen3-0.6B-Q8_0.gguf; do
    stem="${dest%.gguf}"
    golden="$ROOT/crates/gguf/tests/golden/${stem}.json"
    if [ ! -f "$models/$dest" ]; then
      echo "  FAIL $models/$dest missing"
      FAILED=1
      return
    fi
    tmp="$(mktemp "$ART/conformance-${stem}.XXXXXX")"
    if ! run "conformance-$stem" python3 tools/gguf_dump.py "$models/$dest" --out "$tmp"; then
      FAILED=1
      continue
    fi
    if cmp -s "$tmp" "$golden"; then
      echo "  PASS $stem matches crates/gguf/tests/golden/${stem}.json"
    else
      echo "  FAIL $stem differs from crates/gguf/tests/golden/${stem}.json"
      FAILED=1
    fi
  done
}

server() {
  if grep -qE '"serve"' crates/cli/src/main.rs || grep -vE '^[[:space:]]*(//|#!\[|$)' crates/server/src/lib.rs >/dev/null; then
    echo "  FAIL server code exists now: replace this stub with a real launch/drive (see features/openai-server.md)"; FAILED=1
  else
    echo "  SKIP server: not implemented yet (issue #36). crates/server is an empty crate and 'scribe' has no serve command."
    echo "skipped: #36 not implemented" > "$ART/server.skip"; SKIPPED=1
  fi
}

cleanup() {
  # No services are started. Preserve the command for existing callers.
  echo "cleanup done; evidence kept in $ART"
}

usage() {
  local labels=() label
  while IFS= read -r label; do
    labels+=("$label")
  done < <(sed -n '/^case "\${1:-}"/,/^esac$/s/^[[:space:]]*\([a-z][^)]*\)).*/\1/p' "$0")
  local IFS='|'
  printf 'verify.sh <%s>\n' "${labels[*]}"
}

case "${1:-}" in
  doctor) doctor || FAILED=1 ;;
  build) build || FAILED=1 ;;
  test) test_ws ;;
  cli) cli ;;
  model-fixture) fixture ;;
  models) models || FAILED=1 ;;
  model-test) model_test ;;
  conformance) conformance ;;
  server) server ;;
  reference) reference ;;
  cleanup) cleanup ;;
  pr) pr ;;
  all) if doctor; then test_ws; cli; fixture; server; else FAILED=1; echo "  doctor failed: not driving this checkout"; fi; cleanup ;;
  *) usage; exit 2 ;;
esac
if [ "$FAILED" != 0 ]; then echo "RESULT: FAIL ($1)"; elif [ "$SKIPPED" != 0 ]; then echo "RESULT: PASS with SKIP ($1): skipped features are unverified"; else echo "RESULT: PASS ($1)"; fi
exit "$FAILED"
