#!/bin/sh
# Verify the bridge's reporting-window predicate without Metal or title assets.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-sample-once-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
{
    printf '%s\n' '#include <assert.h>' '#include <string.h>' 'typedef unsigned long long u64;'
    sed -n '/^static int stats_capture_complete(/,/^}/p' "$root/metal-bridge.sh"
    cat <<'C'
int main(void)
{
    assert(!stats_capture_complete(NULL, 40.0, 20));
    assert(!stats_capture_complete("", 40.0, 20));
    assert(!stats_capture_complete("0", 40.0, 20));
    assert(!stats_capture_complete("1", 34.99, 20));
    assert(!stats_capture_complete("1", 40.0, 14));
    assert(stats_capture_complete("1", 35.0, 15));
    assert(stats_capture_complete("1", 40.0, 20));
    return 0;
}
C
} | "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -x c - -o "$tmp/check"
"$tmp/check"
echo "metal-sample-once: ok"
