#!/bin/sh
# Exercise the real runner and summary with a synthetic launcher.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-play-bench-test.XXXXXX")
tmp=$(CDPATH= cd -- "$tmp" && pwd -P)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
fail() { echo "play-bench test: $*" >&2; exit 1; }
mkdir -p "$tmp/project/tools/macos"
cp "$root/tools/macos/play-bench.sh" "$tmp/project/tools/macos/"
if [ -f "$root/tools/macos/bench-summary.sh" ]; then
    cp "$root/tools/macos/bench-summary.sh" "$root/tools/macos/run-log.sh" "$tmp/project/tools/macos/"
fi
check_summary() {
    if [ -f "$tmp/project/tools/macos/bench-summary.sh" ]; then
        grep -Fq 'fps: mean=42.00, median=42.00' "$1"
    else
        grep -Fxq "measurement log: $2" "$1"
    fi
}
cat > "$tmp/project/macbox.sh" <<'FAKE'
#!/bin/sh
exec python3 - "$@" <<'PYEOF'
import os
from pathlib import Path
import subprocess
import sys
import time

assert sys.argv[1:] == ["run", "--mute", "/synthetic/title with spaces.exe", "--", "argument with spaces"]
assert "MACBOX_KEYS" not in os.environ
keys = Path(os.environ["MACBOX_KEYS_FILE"])
assert keys.read_text() == ""
state = Path(os.environ["PLAY_BENCH_TEST_STATE"])
with (state / "pids").open("a") as stream:
    print(os.getpid(), file=stream)
attempt = len((state / "pids").read_text().splitlines())

flood_test = os.environ.get("PLAY_BENCH_TEST_FLOOD")
if flood_test:
    print("booted", flush=True)
    while not keys.read_text():
        time.sleep(0.01)
    for _ in range(16):
        sys.stdout.buffer.write(b"x" * 65536)
    sys.stdout.buffer.write(b"MacBox: unhandled exception")
    sys.stdout.buffer.flush()
    while flood_test == "unterminated":
        sys.stdout.buffer.write(b"x" * 65536)
        sys.stdout.buffer.flush()
        time.sleep(0.01)
    print(flush=True)
    while True:
        print("INFO metal frame summary fps=42.00 frame_ms=24 gpu_ms=12", flush=True)
        time.sleep(0.025)

if os.environ.get("PLAY_BENCH_TEST_NEVER_READY"):
    print("INFO metal frame summary fps=90.00", flush=True)
    time.sleep(10)
stuck_test = os.environ.get("PLAY_BENCH_TEST_STUCK")
if attempt == 1 and not stuck_test:
    sys.exit(17)
if stuck_test:
    window_owner = subprocess.Popen(["sleep", "30"])
    (state / "window-pid").write_text(str(window_owner.pid))
print("booted", flush=True)
if attempt == 2:
    print("MacBox: unhandled exception", flush=True)
    time.sleep(10)

def frame(fps):
    print(f"INFO metal frame summary fps={fps}.00 frame_ms=24 gpu_ms=12", flush=True)

if stuck_test:
    previous = ""
    updates = 0
    while True:
        schedule = keys.read_text()
        if schedule and schedule != previous:
            (state / f"stuck-keys-{updates}").write_text(schedule)
            previous = schedule
            updates += 1
        frame(42)
        time.sleep(0.025)

def await_schedule(predicate):
    until = time.monotonic() + 5
    while time.monotonic() < until:
        value = keys.read_text()
        if value and predicate(value):
            return value
        frame(90)
        time.sleep(0.025)
    sys.exit("schedule did not arrive")

menu = await_schedule(lambda value: ":Esc:" in value)
assert menu.splitlines() == ["0.000000000:Esc:0.150000000", "0.300000000:Esc:0.150000000"]
scenario = await_schedule(lambda value: ":W:" in value)
(state / f"scenario-{attempt}").write_text(scenario)
assert ":Esc:" not in scenario

if attempt == 3:
    time.sleep(10)
else:
    until = time.monotonic() + 0.25
    while time.monotonic() < until:
        frame(80)
        time.sleep(0.025)
    while True:
        frame(42)
        time.sleep(0.025)
PYEOF
FAKE
chmod +x "$tmp/project/macbox.sh"
printf '0:W:0.1,0.1:L\n' > "$tmp/scenario.txt"
export PLAY_BENCH_TEST_STATE="$tmp" MACBOX_LOG=info MACBOX_KEYS='0:Esc'
bench="$tmp/project/tools/macos/play-bench.sh"
sh "$bench" --scenario "$tmp/scenario.txt" --loop --seed 42 \
    --ready-line booted --ready-timeout 2 --menu-key Esc --menu-presses 2 \
    --menu-gap 0.3 --warmup 0.55 --duration 3 --freeze-timeout 0.9 --retries 3 \
    --out "$tmp/logs" -- --mute '/synthetic/title with spaces.exe' -- 'argument with spaces' \
    > "$tmp/summary" 2> "$tmp/status" || { cat "$tmp/status" >&2; fail "benchmark failed"; }

grep -Fq 'launcher exited early (status 17)' "$tmp/status"
grep -Fq 'crash reported in launch log' "$tmp/status"
grep -Fq 'no metal frame summary for 0.9s' "$tmp/status"
check_summary "$tmp/summary" "$tmp/logs/attempt-4.measure.log"
cmp "$tmp/scenario-3" "$tmp/scenario-4"
[ "$(grep -c ':L:0.200000000$' "$tmp/scenario-4")" -ge 2 ] || fail "scenario did not loop"
grep -Eq '^[0-9.]+:[WASD]:(0\.[5-9]|1\.)' "$tmp/scenario-4"
grep -Eq '^[0-9.]+:[IJKL]:(0\.[5-9]|1\.)' "$tmp/scenario-4"
grep -Fq 'fps=80.00' "$tmp/logs/attempt-4.log"
if grep -Eq 'fps=(80|90)\.00' "$tmp/logs/attempt-4.measure.log"; then
    fail "measurement included warm-up or menu frames"
fi
while read -r pid; do
    if kill -0 "$pid" 2>/dev/null; then
        fail "launcher still running"
    fi
done < "$tmp/pids"

if PLAY_BENCH_TEST_NEVER_READY=1 sh "$bench" --scenario "$tmp/scenario.txt" \
    --ready-line booted --ready-timeout 0.5 --freeze-timeout 0.2 --retries 0 --out "$tmp/timeout" \
    -- --mute '/synthetic/title with spaces.exe' -- 'argument with spaces' \
    > "$tmp/timeout-summary" 2> "$tmp/timeout-status"; then
    fail "readiness timeout reported success"
fi
grep -Fq 'readiness timeout' "$tmp/timeout-status"
[ -f "$tmp/timeout/attempt-1.log" ] && [ ! -e "$tmp/timeout/attempt-2.log" ] ||
    fail "readiness timeout exceeded retry budget"

for flood in unterminated terminated; do
    mkdir "$tmp/$flood-state"
    if PLAY_BENCH_TEST_FLOOD="$flood" PLAY_BENCH_TEST_STATE="$tmp/$flood-state" \
        sh "$bench" --scenario "$tmp/scenario.txt" --ready-line booted --ready-timeout 2 \
        --menu-presses 0 --warmup 0 --duration 1.5 --freeze-timeout 0.9 --retries 0 \
        --out "$tmp/$flood" -- --mute '/synthetic/title with spaces.exe' -- 'argument with spaces' \
        > "$tmp/$flood-summary" 2> "$tmp/$flood-status"; then
        [ "$flood" = terminated ] || fail "unterminated log bypassed the watchdog"
        check_summary "$tmp/$flood-summary" "$tmp/$flood/attempt-1.measure.log"
    else
        [ "$flood" = unterminated ] || { cat "$tmp/$flood-status" >&2; fail "oversized record prevented parsing the next frame"; }
        grep -Fq 'no metal frame summary for 0.9s' "$tmp/$flood-status"
    fi
    python3 - "$tmp/$flood" <<'PYEOF'
from pathlib import Path
import sys

run = Path(sys.argv[1])
assert (run / "attempt-1.log").read_bytes().startswith(
    b"booted\n" + b"x" * (1024 * 1024) + b"MacBox: unhandled exception"
)
assert b"x" * 64 not in (run / "attempt-1.measure.log").read_bytes()
PYEOF
    if kill -0 "$(cat "$tmp/$flood-state/pids")" 2>/dev/null; then
        fail "flooding launcher still running"
    fi
done

[ ! -e "$tmp/logs/tmp" ] && [ ! -e "$tmp/logs/attempt-4.stuck.csv" ] ||
    fail "window sampling was enabled by default"

if sh "$bench" --scenario "$tmp/scenario.txt" --stuck-recover --out "$tmp/project/output" \
    -- /synthetic/title.exe > "$tmp/inside-out" 2> "$tmp/inside-err"; then
    fail "accepted a window capture directory inside the source tree"
fi
grep -Fq 'window captures must be stored outside the source tree' "$tmp/inside-err"
[ ! -e "$tmp/project/output" ] || fail "created an output directory inside the source tree"

mkdir "$tmp/bin"
cat "$root/tools/macos/window-probe.swift" > "$tmp/window-selection.swift"
cat >> "$tmp/window-selection.swift" <<'SWIFT'

let args = CommandLine.arguments
let launchPID = pid_t(args[1])!
let child = pid_t(args[2])!
let unrelated = pid_t(args[3])!
let owners = launchProcessTree(launchPID)
guard owners.contains(child), !owners.contains(unrelated) else { fail("unexpected process tree") }

func window(_ id: CGWindowID, _ pid: pid_t, _ size: Int,
            onScreen: Bool = true, layer: Int = 0) -> [String: Any] {
    [
        kCGWindowNumber as String: id,
        kCGWindowOwnerPID as String: pid,
        kCGWindowOwnerName as String: args[4].uppercased(),
        kCGWindowIsOnscreen as String: onScreen,
        kCGWindowLayer as String: layer,
        kCGWindowBounds as String: CGRect(x: 0, y: 0, width: size, height: size).dictionaryRepresentation
    ]
}

var windows = [
    window(100, unrelated, 900),
    window(101, child, 800, onScreen: false),
    window(102, child, 700, layer: 1)
]
if args[5] != "missing" {
    windows += [window(122, child, 300), window(123, child, 500)]
}
guard let selected = largestWindow(in: windows, owners: owners, matching: args[4]) else {
    fail("no matching window")
}
print(selected)
SWIFT
swiftc -D WINDOW_PROBE_TEST -module-cache-path "$tmp/swift-cache" \
    "$tmp/window-selection.swift" -o "$tmp/bin/window-selection"
export PLAY_BENCH_TEST_UNRELATED=$$
cat > "$tmp/bin/screencapture" <<'FAKE'
#!/bin/sh
set -eu
[ "$PLAY_BENCH_TEST_STUCK" != missing ] || touch "$PLAY_BENCH_TEST_STATE/unexpected-capture"
[ "$#" = 5 ] && [ "$1 $2 $3 $4" = '-x -o -l 123' ] || exit 1
[ "$PLAY_BENCH_TEST_STUCK" != denied ] || exit 1
printf 'synthetic capture\n' > "$5"
FAKE
cat > "$tmp/bin/window-probe" <<'FAKE'
#!/bin/sh
set -eu
case "$1" in
    find)
        [ "$2" = "$(cat "$PLAY_BENCH_TEST_STATE/pids")" ] || exit 1
        [ "$3" = "${PLAY_BENCH_TEST_OWNER:-wine}" ] || exit 1
        exec window-selection "$2" "$(cat "$PLAY_BENCH_TEST_STATE/window-pid")" \
            "$PLAY_BENCH_TEST_UNRELATED" "$3" "$PLAY_BENCH_TEST_STUCK"
        ;;
    diff)
        [ "$2" != "$3" ] && [ -s "$2" ] && [ -s "$3" ] || exit 1
        checks="$PLAY_BENCH_TEST_STATE/checks"
        echo diff >> "$checks"
        case "$(wc -l < "$checks" | tr -d ' ')" in
            1) echo 0.5 ;;
            2) echo 8 ;;
            3|4) echo 1.25 ;;
            *) echo 0.75 ;;
        esac
        ;;
    *) exit 1 ;;
esac
FAKE
chmod +x "$tmp/bin/screencapture" "$tmp/bin/window-probe"
printf '0:W:30\n' > "$tmp/driving.txt"
mkdir "$tmp/stuck-state"
PATH="$tmp/bin:$PATH" PLAY_BENCH_TEST_STUCK=1 PLAY_BENCH_TEST_OWNER='test wine' \
    PLAY_BENCH_TEST_STATE="$tmp/stuck-state" \
    sh "$bench" --scenario "$tmp/driving.txt" --menu-presses 0 --warmup 0.5 --duration 5.5 \
    --retries 0 --stuck-recover --stuck-interval 0.2 --window-owner 'test wine' \
    --out "$tmp/stuck" -- --mute '/synthetic/title with spaces.exe' -- 'argument with spaces' \
    > "$tmp/stuck-summary" 2> "$tmp/stuck-status" || { cat "$tmp/stuck-status" >&2; fail "recovery run failed"; }

grep -Eq 'stuck recovery 1 at [0-9.]+s \(diff 1\.25\)' "$tmp/stuck-status"
grep -Eq 'stuck recovery 2 at [0-9.]+s \(diff 0\.75\)' "$tmp/stuck-status"
grep -Fq 'stuck recovery: 2 recoveries, mean diff 2.083 (6 checks)' "$tmp/stuck-summary"
cut -d, -f2 "$tmp/stuck/attempt-1.stuck.csv" > "$tmp/diffs"
printf 'mean_luma_diff\n0.500000\n8.000000\n1.250000\n1.250000\n0.750000\n0.750000\n' | cmp - "$tmp/diffs"
for keys in "$tmp/stuck-state/stuck-keys-1" "$tmp/stuck-state/stuck-keys-2"; do
    grep -Fxq '0.000000000:S:1.500000000' "$keys"
    grep -Eq '^2\.900000000:W:[0-9.]+$' "$keys"
done
grep -Fxq '1.700000000:A:1.000000000' "$tmp/stuck-state/stuck-keys-1"
grep -Fxq '1.700000000:D:1.000000000' "$tmp/stuck-state/stuck-keys-2"
[ "$(find "$tmp/stuck/tmp" -type f | wc -l | tr -d ' ')" = 2 ] || fail "expected two retained captures"

for unavailable in denied missing; do
    mkdir "$tmp/$unavailable-state"
    PATH="$tmp/bin:$PATH" PLAY_BENCH_TEST_STUCK="$unavailable" PLAY_BENCH_TEST_STATE="$tmp/$unavailable-state" \
        sh "$bench" --scenario "$tmp/driving.txt" --menu-presses 0 --warmup 0 --duration 0.8 \
        --retries 0 --stuck-recover --stuck-interval 0.15 \
        --out "$tmp/$unavailable" -- --mute '/synthetic/title with spaces.exe' -- 'argument with spaces' \
        > "$tmp/$unavailable-summary" 2> "$tmp/$unavailable-status" ||
        { cat "$tmp/$unavailable-status" >&2; fail "capture failure aborted the run"; }
    [ "$(grep -c 'warning: no window capture possible' "$tmp/$unavailable-status")" = 1 ] ||
        fail "expected one capture warning"
    grep -Fq 'stuck recovery: 0 recoveries, mean diff n/a (0 checks)' "$tmp/$unavailable-summary"
    [ ! -e "$tmp/$unavailable-state/unexpected-capture" ] || fail "captured a window outside the launch"
    [ ! -e "$tmp/$unavailable-state/stuck-keys-1" ] || fail "injected recovery input without a sample"
done

echo 'play-bench: ok'
