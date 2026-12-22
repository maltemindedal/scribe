# Sourced by verify.sh. Uses its run helper and evidence directory.
# Read the dest, size and set fields of the flat [[model]] tables in models.toml.
# Emit pins in manifest order so a missing, repeated or misnamed result fails.
model_pins() {
  awk -F '[[:space:]]*=[[:space:]]*' -v wanted="$2" '
    function emit() {
      if (!entry) return
      if (!dest || !size || !group) { bad=1; return }
      if (wanted == "all" || group == wanted) print size, dest
    }
    { sub(/^[[:space:]]+/, "") }
    /^\[\[model\]\]/ { emit(); entry=1; dest=size=group=""; next }
    $1 == "dest" { split($2, a, "\""); dest=a[2] }
    $1 == "size" { size=$2+0 }
    $1 == "set"  { split($2, a, "\""); group=a[2] }
    END { emit(); exit bad }
  ' "$1"
}

check_fetch() {
  local name="$1" dir="$2" pins="$3" mode="$4" size dest
  # The first fetch may have a mix of downloads and hits. Every subsequent
  # fetch must report a hit for each pin.
  while read -r size dest; do
    if [ ! -f "$dir/$dest" ] || ! [ "$(wc -c < "$dir/$dest")" -eq "$size" ]; then
      echo "  FAIL $name: expected $dir/$dest ($size bytes)" >&2; return 1
    fi
    echo "checking $dest ($size bytes)"
    if [ "$mode" = cold ] || { [ "$mode" = mixed ] && grep -Fxq "fetched  $dest" "$ART/$name.stdout"; }; then
      echo "fetched  $dest"
    else
      echo "ok       $dest (already present)"
    fi
  done < "$pins" > "$ART/$name.expected"
  diff -u "$ART/$name.expected" "$ART/$name.stdout" || return 1
  if grep -q '^FAILED' "$ART/$name.stderr"; then echo "  FAIL $name: model verification failed"; return 1; fi
}

models() {
  local set="${SCRIBE_VERIFY_SET:-ci}" dir="${SCRIBE_MODELS:-$ROOT/models}" pins="$ART/models.pins"
  if ! model_pins crates/xtask/models.toml "$set" > "$pins" || [ ! -s "$pins" ]; then
    echo "  FAIL cannot read model pins for set $set"; return 1
  fi
  if [ "$set" = ci ] && [ "$(wc -l < "$pins")" -ne 4 ]; then
    echo "  FAIL expected four CI model pins"; return 1
  fi
  if [ "${1:-}" = pr ]; then
    local size dest
    while read -r size dest; do
      if [ ! -f "$dir/$dest" ]; then
        echo "  FAIL missing $dir/$dest (run verify.sh models to fetch the CI set)"; return 1
      fi
    done < "$pins"
  fi
  run models-fetch cargo run --locked -q -p xtask -- models fetch --set "$set" || return 1
  check_fetch models-fetch "$dir" "$pins" mixed || return 1
  ls -l "$dir" > "$ART/models-ls.txt" 2>&1 || return 1
  run models-warm cargo run --locked -q -p xtask -- models fetch --set "$set" || return 1
  check_fetch models-warm "$dir" "$pins" warm || return 1
  echo "  PASS $set model names, sizes and reuse"
}

# Compile a private copy because xtask embeds models.toml. Only the download
# transport is fake. Never change the checkout's manifest, model files or PATH.
model_fixture() (
  set -eE
  trap 'echo "  FAIL model fixture at $BASH_COMMAND" >&2' ERR
  local tmp cache first second target pins entry kept owner waiter rc=0
  tmp="$(mktemp -d "$ART/fixture.XXXXXX")"
  tmp="$(cd "$tmp" && pwd -P)"
  # When a check fails, let the background fetches below finish on their own.
  trap "touch $(printf '%q' "$tmp")/curl.release-{abc,kept}.bin" EXIT
  cache="$tmp/shared cache"
  first="$tmp/first"
  second="$tmp/second"
  pins="$tmp/pins"
  cp -R crates/xtask/src "$tmp/"
  cat > "$tmp/models.toml" <<'EOF'
[[model]]
name = "fixture"
repo = "fixture/test"
file = "abc.bin"
dest = "abc.bin"
revision = "0000000000000000000000000000000000000000"
sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
size = 3
license = "MIT"
role = "test"
set = "ci"

[[model]]
name = "kept"
repo = "fixture/test"
file = "kept.bin"
dest = "kept.bin"
revision = "0000000000000000000000000000000000000000"
sha256 = "cb8379ac2098aa165029e3938a51da0bcecfc008fd6795f401178647f96c5b34"
size = 3
license = "MIT"
role = "stays valid in the cache while fetches of abc.bin fail"
set = "ci"
EOF
  run fixture-build env CARGO_MANIFEST_DIR="$tmp" rustc --edition 2024 "$tmp/src/main.rs" -o "$tmp/xtask"
  model_pins "$tmp/models.toml" ci > "$pins"
  printf 'abc' > "$tmp/good"
  printf 'abd' > "$tmp/bad"
  cat > "$tmp/curl" <<'EOF'
#!/bin/sh
for url; do :; done
echo "${url##*/}" >> "$0.calls"
case "${FAKE_CURL:-} $url" in
  endless*) while :; do echo aaaaaaa; done ;;
  stall*) printf a; exec /bin/sleep 300 ;;
  hold*) # Send one byte, then wait for the test, for at most two minutes.
    trap '' PIPE
    case "$url" in *kept.bin) set d ef ;; *) set a bc ;; esac
    printf "$1"
    n=0
    until [ -e "$0.release-${url##*/}" ] || [ "$n" = 2400 ]; do n=$((n+1)); /bin/sleep 0.05; done
    printf "$2"
    : > "$0.done" ;;
  *kept.bin) printf def ;;
  *) printf abc ;;
esac
EOF
  chmod +x "$tmp/curl"
  # Restrict the child PATH so it cannot fall back to the system curl.
  fetch() {
    run "fixture-$1" env PATH="$tmp" SCRIBE_MODELS="$2" "$tmp/${XTASK:-xtask}" models fetch --set ci --cache-dir "$cache"
  }
  fetch first "$first"
  check_fetch fixture-first "$first" "$pins" cold
  fetch warm "$first"
  check_fetch fixture-warm "$first" "$pins" warm
  fetch second "$second"
  check_fetch fixture-second "$second" "$pins" warm
  target="$(readlink "$first/abc.bin")"
  [[ "$target" == "$cache"/*/abc.bin ]] || exit 1
  [ "$(readlink "$second/abc.bin")" = "$target" ]
  [ -f "$target" ]
  [ ! -L "$target" ]
  [[ "$(ls -ld "$target")" == -r--------* ]]
  cmp "$tmp/good" "$target"

  # Replace a scratch link with a corrupt local file. Writing through the
  # link would instead modify the cache used by the other directory.
  unlink "$first/abc.bin"
  cp "$tmp/bad" "$first/abc.bin"
  fetch corrupt "$first" || rc=$?
  [ "$rc" = 1 ]
  grep -Fq "checksum mismatch for $first/abc.bin" "$ART/fixture-corrupt.stderr"
  cmp "$tmp/bad" "$first/abc.bin"
  cmp "$tmp/good" "$second/abc.bin"
  unlink "$first/abc.bin"
  fetch repair "$first"
  check_fetch fixture-repair "$first" "$pins" warm
  [ "$(readlink "$first/abc.bin")" = "$target" ]
  [ "$(cat "$tmp/curl.calls")" = $'abc.bin\nkept.bin' ]

  # A link to a cache that is gone fails. Removing that one link repairs it.
  unlink "$first/abc.bin"
  ln -s "$tmp/old cache/abc.bin" "$first/abc.bin"
  rc=0
  fetch stale-link "$first" || rc=$?
  [ "$rc" = 1 ]
  grep -Fq "delete it and re-run" "$ART/fixture-stale-link.stderr"
  unlink "$first/abc.bin"
  fetch relink "$first"
  check_fetch fixture-relink "$first" "$pins" warm
  [ "$(readlink "$second/abc.bin")" = "$target" ]
  echo "  PASS isolated model fetch, warm reuse, checksum rejection and repair"

  # From here on abc.bin is missing from the cache and kept.bin is valid.
  # Each failure must leave only kept.bin, and the next fetch must succeed.
  entry="$(dirname "$target")"
  kept="$(ls -li "$entry/kept.bin")"
  kept_only() { [ "$(ls -A "$entry")" = kept.bin ]; [ "$(ls -li "$entry/kept.bin")" = "$kept" ]; }
  recover() {
    fetch "$1" "$first"
    check_fetch "fixture-$1" "$first" "$pins" mixed
    grep -Fxq 'fetched  abc.bin' "$ART/fixture-$1.stdout"
    cmp "$tmp/good" "$target"
    unlink "$target"
    kept_only
  }
  wait_for() {
    local n=0
    until "$@"; do
      n=$((n+1))
      if [ "$n" = 1200 ]; then echo "  FAIL waited 60 s for: $*" >&2; return 1; fi
      sleep 0.05
    done
  }
  # A fetch whose download sends one byte and waits for curl.release-<file>.
  start_owner() {
    rm -f "$tmp"/curl.release-* "$tmp/curl.done"
    : > "$tmp/curl.calls"
    env PATH="$tmp" FAKE_CURL=hold SCRIBE_MODELS="$first" "$tmp/xtask" models fetch --set ci --cache-dir "$cache" \
      > "$ART/fixture-$1.stdout" 2> "$ART/fixture-$1.stderr" &
    owner=$!
    wait_for test -s "$entry/.abc.bin.part"
  }
  start_waiter() {
    : > "$ART/fixture-$1.stderr"
    fetch "$1" "$second" &
    waiter=$!
    wait_for grep -Fq "waiting for another fetch to release $entry" "$ART/fixture-$1.stderr"
    [ ! -e "$target" ]
  }
  # Short limits only where reaching them is the expected result, so that a
  # slow machine cannot fail a fetch that has to succeed.
  sed -e 's/stall: Duration::from_secs(120)/stall: Duration::from_millis(200)/' \
    -e 's/backoff: Duration::from_secs(1)/backoff: Duration::from_millis(1)/' \
    -e 's/^\(const LOCK_WAIT: Duration = \).*/\1Duration::from_millis(200);/' \
    crates/xtask/src/fetch.rs > "$tmp/src/fetch.rs"
  # Each edit must match, or the cases below would run for minutes.
  grep -Fq 'stall: Duration::from_millis(200)' "$tmp/src/fetch.rs"
  grep -Fq 'backoff: Duration::from_millis(1)' "$tmp/src/fetch.rs"
  grep -Fxq 'const LOCK_WAIT: Duration = Duration::from_millis(200);' "$tmp/src/fetch.rs"
  run fixture-build env CARGO_MANIFEST_DIR="$tmp" rustc --edition 2024 "$tmp/src/main.rs" -o "$tmp/xtask-short"
  unlink "$target"
  kept_only

  : > "$tmp/curl.calls"
  rc=0
  FAKE_CURL=endless fetch oversized "$first" || rc=$?
  [ "$rc" = 1 ]
  grep -Fq 'the response is larger than the pinned 3 bytes' "$ART/fixture-oversized.stderr"
  [ "$(cat "$tmp/curl.calls")" = abc.bin ]
  kept_only
  recover oversized-next

  rc=0
  XTASK=xtask-short FAKE_CURL=stall fetch stalled "$first" || rc=$?
  [ "$rc" = 1 ]
  grep -Fq 'curl sent no data for 200ms after 4 attempts' "$ART/fixture-stalled.stderr"
  kept_only
  recover stalled-next

  # A killed fetch cannot clean up. The waiter gets its lock and starts over,
  # and the surviving curl cannot change what the waiter publishes.
  start_owner killed
  start_waiter takeover
  kill -9 "$owner"
  { wait "$owner" || true; } 2> /dev/null
  wait "$waiter"
  check_fetch fixture-takeover "$second" "$pins" mixed
  grep -Fxq 'fetched  abc.bin' "$ART/fixture-takeover.stdout"
  touch "$tmp/curl.release-abc.bin"
  wait_for test -e "$tmp/curl.done"
  cmp "$tmp/good" "$target"
  unlink "$target"
  kept_only

  # A slow owner keeps its lock. One waiter gives up, the other reuses the file.
  start_owner slow
  rc=0
  XTASK=xtask-short fetch impatient "$second" || rc=$?
  [ "$rc" = 1 ]
  grep -Fq "another fetch kept $entry locked while this one waited 200ms" "$ART/fixture-impatient.stderr"
  grep -Fq 'then run the command again' "$ART/fixture-impatient.stderr"
  start_waiter patient
  touch "$tmp/curl.release-abc.bin"
  wait "$owner"
  wait "$waiter"
  check_fetch fixture-slow "$first" "$pins" mixed
  grep -Fxq 'fetched  abc.bin' "$ART/fixture-slow.stdout"
  check_fetch fixture-patient "$second" "$pins" warm
  cmp "$tmp/good" "$target"
  [ "$(cat "$tmp/curl.calls")" = abc.bin ]

  # An owner with two missing files keeps the lock almost without a gap. The
  # waiter must take the first file while the second is still on its way.
  # Either process may download the second one, so both wait for the test.
  unlink "$target"
  unlink "$entry/kept.bin"
  start_owner busy
  FAKE_CURL=hold start_waiter early
  touch "$tmp/curl.release-abc.bin"
  wait_for grep -Fxq 'ok       abc.bin (already present)' "$ART/fixture-early.stdout"
  wait_for test -s "$entry/.kept.bin.part"
  [ ! -e "$entry/kept.bin" ]
  touch "$tmp/curl.release-kept.bin"
  wait "$owner"
  wait "$waiter"
  check_fetch fixture-busy "$first" "$pins" mixed
  check_fetch fixture-early "$second" "$pins" mixed
  [ "$(cat "$tmp/curl.calls")" = $'abc.bin\nkept.bin' ]
  echo "  PASS oversized, stalled, killed and concurrent fetches publish nothing partial and recover"
)
