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
  set -e
  trap 'echo "  FAIL model fixture at $BASH_COMMAND" >&2' ERR
  local tmp cache first second target pins
  tmp="$(mktemp -d "$ART/fixture.XXXXXX")"
  tmp="$(cd "$tmp" && pwd -P)"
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
EOF
  run fixture-build env CARGO_MANIFEST_DIR="$tmp" rustc --edition 2024 "$tmp/src/main.rs" -o "$tmp/xtask"
  model_pins "$tmp/models.toml" ci > "$pins"
  printf 'abc' > "$tmp/good"
  printf 'abd' > "$tmp/bad"
  cat > "$tmp/curl" <<'EOF'
#!/bin/sh
echo call >> "$0.calls"
printf abc
EOF
  chmod +x "$tmp/curl"
  # Restrict the child PATH so it cannot fall back to the system curl.
  fetch() {
    run "fixture-$1" env PATH="$tmp" SCRIBE_MODELS="$2" "$tmp/xtask" models fetch --set ci --cache-dir "$cache"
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
  local rc=0
  fetch corrupt "$first" || rc=$?
  [ "$rc" = 1 ]
  grep -Fq "checksum mismatch for $first/abc.bin" "$ART/fixture-corrupt.stderr"
  cmp "$tmp/bad" "$first/abc.bin"
  cmp "$tmp/good" "$second/abc.bin"
  unlink "$first/abc.bin"
  fetch repair "$first"
  check_fetch fixture-repair "$first" "$pins" warm
  [ "$(readlink "$first/abc.bin")" = "$target" ]
  [ "$(cat "$tmp/curl.calls")" = call ]
  echo "  PASS isolated model fetch, warm reuse, checksum rejection and repair"
)
