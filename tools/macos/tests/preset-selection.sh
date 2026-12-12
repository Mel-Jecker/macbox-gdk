#!/bin/sh
# Verify the RAM bands used by macbox.sh's automatic preset selection.
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-preset.XXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
mkdir -p "$tmp/bin"
cat > "$tmp/bin/sysctl" <<'EOF'
#!/bin/sh
case "$*" in
    *brand_string*) printf '%s\n' "${MACBOX_TEST_CHIP:-Apple M4 Max}"; exit 0 ;;
esac
case "${MACBOX_TEST_MEM_GIB:-}" in
    bad-output) printf '%s\n' invalid ;;
    ''|*[!0-9]*) exit 1 ;;
    *) printf '%s\n' "$((MACBOX_TEST_MEM_GIB * 1073741824))" ;;
esac
EOF
chmod +x "$tmp/bin/sysctl"
: > "$tmp/title.exe"

run_for() {
    MACBOX_TEST_MEM_GIB="$1" PATH="$tmp/bin:$PATH" \
        sh "$root/macbox.sh" --dry-run "$tmp/title.exe"
}

assert_preset() {
    gib=$1
    expected=$2
    output=$(run_for "$gib")
    printf '%s\n' "$output" | grep -F "auto preset '$expected'" >/dev/null || {
        echo "${gib} GiB selected the wrong preset (wanted ${expected})" >&2
        printf '%s\n' "$output" >&2
        exit 1
    }
}

assert_preset 16 low-ram
assert_preset 24 balanced
assert_preset 0 balanced
assert_preset bad-output balanced
assert_preset 32 balanced
assert_preset 36 balanced
assert_preset 37 high
assert_preset 48 high
assert_preset 49 quality
assert_preset 64 quality

# A base-tier chip stays on Series S whatever its RAM.
export MACBOX_TEST_CHIP='Apple M4'
assert_preset 36 balanced
assert_preset 64 high
unset MACBOX_TEST_CHIP

# The automatic policy must not override an explicit user choice.
explicit=$(MACBOX_TEST_MEM_GIB=36 PATH="$tmp/bin:$PATH" \
    sh "$root/macbox.sh" --dry-run --preset quality "$tmp/title.exe")
printf '%s\n' "$explicit" | grep -F "using preset 'quality'" >/dev/null

echo 'preset-selection: ok'
