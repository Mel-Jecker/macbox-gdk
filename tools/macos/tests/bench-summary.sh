#!/bin/sh
# Exercise the CLI with authored log windows, including unprefixed bridge records.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-bench-summary.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
bench="$root/tools/macos/bench-summary.sh"

{
    printf '\033[2m2026-01-01T00:00:05.000000Z\033[0m INFO metal frame summary fps=10.00 frame_ms=100.0 verify_frames=50 p99_ms=150.0 max_ms=200.0 over_100ms=4 gpu_ms=80.0 gpu_errors=3\n'
    cat <<'EOF'
macbox_metal: fg pacing (5.0s): shown real=50 interp=0 paced=0 dropped real=2 interp=0 paced=0 glass_ms(mean=100.0 1%low=5.0fps)
macbox_metal: fg flow pass: gpu mean 8.00 ms, max 9.00 ms over 120 passes
2026-01-01T00:00:05.5Z INFO shader translated cached=false
2026-01-01T00:00:06Z INFO shader translated cached=false
2026-01-01T00:00:07Z INFO shader translated cached=true
2026-01-01T00:00:08Z WARN shader does not translate; its pipelines' draws are dropped cached=false
2026-01-01T00:00:10Z INFO metal frame summary fps=20.00 frame_ms=50.0 verify_frames=100 p99_ms=60.0 max_ms=100.0 over_100ms=0 gpu_ms=30.0 gpu_errors=3
macbox_metal: fg pacing (5.0s): shown real=30 interp=60 paced=50 dropped real=1 interp=1 paced=0 glass_ms(mean=40.0 1%low=20.0fps)
macbox_metal: fg flow pass: gpu mean 3.00 ms, max 5.00 ms over 120 passes
2026-01-01T00:00:12Z INFO shader translated cached=false
2026-01-01T00:00:16Z INFO metal frame summary fps=40.00 frame_ms=25.0 verify_frames=240 p99_ms=30.0 max_ms=50.0 over_100ms=0 gpu_ms=10.0 gpu_errors=4
macbox_metal: fg pacing (6.0s): shown real=10 interp=200 paced=200 dropped real=0 interp=1 paced=2 glass_ms(mean=15.0 1%low=35.0fps)
macbox_metal: fg flow pass: gpu mean 1.50 ms, max 2.00 ms over 120 passes
EOF
} > "$tmp/run.log"

sh "$bench" --json "$tmp/run.log" > "$tmp/full.json"
sh "$bench" --json --since 5 "$tmp/run.log" > "$tmp/trimmed.json"
sh "$bench" --json --since 2026-01-01T00:00:06.0Z "$tmp/run.log" > "$tmp/by-time.json"
cmp "$tmp/trimmed.json" "$tmp/by-time.json"
sh "$bench" "$tmp/run.log" | grep -q '^run_seconds: 16\.00$'
if sh "$bench" --since 15 "$tmp/run.log" > /dev/null 2>&1; then
    echo 'bench-summary: accepted a cutoff beyond the log' >&2
    exit 1
fi
printf '%s\n' 'INFO metal frame summary fps=0.00 frame_ms=300000.0 verify_frames=1 gpu_errors=0' > "$tmp/frames-only.log"
sh "$bench" --json "$tmp/frames-only.log" > "$tmp/frames-only.json"

python3 - "$tmp" <<'PY'
import json
import math
from pathlib import Path
import sys

directory = Path(sys.argv[1])
full = json.loads((directory / "full.json").read_text())
assert full["frame_windows"] == 3 and full["run_seconds"] == 16
assert math.isclose(full["fps"]["mean"], 70 / 3) and full["fps"]["median"] == 20
assert math.isclose(full["fps"]["1%_low"], 1000 / 80)
assert math.isclose(full["fps"]["0.1%_low"], 3000 / (195 + 96 + 48))
assert full["frame_ms"] == {"mean": 175 / 3, "max": 200}
assert full["gpu_ms"] == {"mean": 40, "max": 80}
assert full["over_100ms"] == 4 and full["gpu_errors"] == 4 and full["shader_cache_misses"] == 4
assert full["fg_pacing"]["shown_real"] == 90 and full["fg_pacing"]["shown_interp"] == 260
assert full["fg_pacing"]["shown_paced"] == 250 and full["fg_pacing"]["dropped"] == 7
assert math.isclose(full["fg_pacing"]["glass_mean_ms"], 155 / 3)
assert full["fg_pacing"]["glass_1%_low_fps"] == 20
assert full["fg_flow_pass"] == {"passes": 360, "gpu_mean_ms": 12.5 / 3, "gpu_max_ms": 9}

trimmed = json.loads((directory / "trimmed.json").read_text())
assert trimmed["frame_windows"] == 1 and trimmed["run_seconds"] == 6
assert trimmed["fps"]["mean"] == 40 and trimmed["gpu_errors"] == 1
assert trimmed["shader_cache_misses"] == 3
assert trimmed["fg_pacing"]["dropped"] == 3
assert trimmed["fg_flow_pass"] == {"passes": 120, "gpu_mean_ms": 1.5, "gpu_max_ms": 2}

frames_only = json.loads((directory / "frames-only.json").read_text())
assert frames_only["run_seconds"] == 300 and frames_only["fps"]["mean"] == 0
assert frames_only["fps"]["0.1%_low"] is None and frames_only["gpu_errors"] == 0
assert "fg_pacing" not in frames_only and "fg_flow_pass" not in frames_only
PY
echo 'bench-summary: ok'
