#!/bin/sh
# A timed profile must not terminate an unrelated process returned by pgrep.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-profile-process.XXXXXX")
other=
cleanup() {
    [ -z "$other" ] || { kill "$other" 2>/dev/null || true; wait "$other" 2>/dev/null || true; }
    rm -rf "$tmp"
}
trap cleanup EXIT HUP INT TERM
mkdir -p "$tmp/project/tools/macos" "$tmp/bin"
cp "$root/tools/macos/profile-harness.sh" "$root/tools/macos/run-log.sh" "$tmp/project/tools/macos/"
cat > "$tmp/project/macbox.sh" <<'EOF'
#!/bin/sh
printf '%s\n' "$$" > "$MACBOX_TEST_RUN_PIDFILE"
if [ "${MACBOX_TEST_IGNORE_TERM:-0}" = 1 ]; then
    exec python3 -c 'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'
fi
exec sleep 30
EOF
cat > "$tmp/bin/pgrep" <<'EOF'
#!/bin/sh
printf '%s\n' "$MACBOX_TEST_OTHER_PID"
EOF
chmod +x "$tmp/project/macbox.sh" "$tmp/bin/pgrep"
sleep 30 &
other=$!
export MACBOX_TEST_OTHER_PID="$other" MACBOX_TEST_RUN_PIDFILE="$tmp/started.pid" PATH="$tmp/bin:$PATH"
sh "$tmp/project/tools/macos/profile-harness.sh" --duration 1 --out "$tmp/profile" > "$tmp/test.log" 2>&1
[ -f "$tmp/profile/report.md" ]
if ! kill -0 "$other" 2>/dev/null; then
    echo 'timed profile terminated an unrelated process' >&2
    exit 1
fi
started=$(cat "$tmp/started.pid")
if kill -0 "$started" 2>/dev/null; then
    echo 'timed profile did not terminate its own launcher' >&2
    kill "$started" 2>/dev/null || true
    exit 1
fi
# A hung child that ignores TERM is stopped with KILL, without touching the
# unrelated process even when pgrep reports it.
export MACBOX_TEST_IGNORE_TERM=1
sh "$tmp/project/tools/macos/profile-harness.sh" --duration 1 --out "$tmp/profile-hung" > "$tmp/test-hung.log" 2>&1
started=$(cat "$tmp/started.pid")
if kill -0 "$started" 2>/dev/null; then
    echo 'timed profile did not kill a launcher ignoring TERM' >&2
    kill -KILL "$started" 2>/dev/null || true
    exit 1
fi
if ! kill -0 "$other" 2>/dev/null; then
    echo 'hung-profile cleanup terminated an unrelated process' >&2
    exit 1
fi
echo 'profile-process-isolation: ok'
