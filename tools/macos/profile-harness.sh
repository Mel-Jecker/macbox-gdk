#!/bin/sh
# MacBox GDK full-stack profiling harness (GPU, CPU, RAM, swap/compression, IO).
# Launches ./macbox.sh with full hardware Metal & runtime telemetry enabled,
# periodically samples macOS footprint/vm_stat/iostat/sample into an external
# directory (default /tmp/macbox-profile-<timestamp>), and generates report.md.
#
# Usage:
#   tools/macos/profile-harness.sh [--duration <sec>] [--out <dir>] [--stats <2|3>] -- <macbox.sh args...>
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/../.." >/dev/null && pwd)"

. "$ROOT/tools/macos/run-log.sh"

analyze_profile() {
run_log_python "$1" <<'PYEOF'
import os
import statistics
import sys
from collections import defaultdict


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def fmt(val, digits=2):
    return f"{val:.{digits}f}"


def parse_run_log(path):
    data = {
        "frame_summaries": [],
        "gpu_ms": [],
        "stats_frame": [],
        "res_churn": [],
        "gpu_hot_comp": defaultdict(list),
        "gpu_hot_rend": defaultdict(list),
        # profile id (as gpu_hot prints it) -> shader hashes logged by gdk-gpu
        "profile_shaders": defaultdict(set),
        "cpu_breakdowns": [],
        "mem_breakdowns": [],
        "long_frames": [],
        "errors": [],
    }
    if not os.path.exists(path):
        return data

    with open(path, "r", errors="replace") as f:
        for line in log_lines(f):
            if "metal frame summary" in line:
                kv = number_fields(line)
                if "fps" in kv:
                    data["frame_summaries"].append((kv, line))
                # gpu_errors= is only ever on the frame summary line.
                if kv.get("gpu_errors", 0) > 0:
                    data["errors"].append(line)
            elif "macbox_metal: gpu_ms/frame" in line:
                rec = {}
                for key, pat in [
                    ("cb", r"cb=([0-9.]+)"),
                    ("mfx", r"mfx=([0-9.]+)"),
                    ("comp_title", r"comp\(title=([0-9.]+)"),
                    ("comp_clamp", r"clamp=([0-9.]+)"),
                    ("comp_mix", r"mix=([0-9.]+)"),
                    ("comp_aux", r"aux=([0-9.]+)"),
                    ("rend_vtx", r"rend\(vtx=([0-9.]+)"),
                    ("rend_frag", r"frag=([0-9.]+)"),
                    ("rend_depth", r"depth=([0-9.]+)"),
                    ("rend_color", r"color=([0-9.]+)"),
                    ("blit_sdepth", r"blit\(sdepth=([0-9.]+)"),
                    ("blit_other", r"other=([0-9.]+)"),
                    ("enc_sum", r"enc_sum=([0-9.]+)"),
                ]:
                    m = re.search(pat, line)
                    if m:
                        rec[key] = float(m.group(1))
                if rec:
                    data["gpu_ms"].append(rec)
            elif "macbox_metal: color_ms/frame" in line and data["gpu_ms"]:
                for key, value in number_fields(line).items():
                    data["gpu_ms"][-1]["color_" + key] = value
            elif "macbox_metal: stats/frame" in line:
                rec = {}
                for key, pat in [
                    ("cbs", r"cbs=([0-9.]+)"),
                    ("enc_c", r"enc\(c=([0-9.]+)"),
                    ("enc_r", r"enc\(c=[0-9.]+ r=([0-9.]+)"),
                    ("enc_b", r"enc\(c=[0-9.]+ r=[0-9.]+ b=([0-9.]+)"),
                    ("disp", r"disp=([0-9.]+)"),
                    ("draw", r"draw=([0-9.]+)"),
                    ("mesh", r"mesh=([0-9.]+)"),
                    ("ind_cb", r"ind\(c=([0-9.]+)/"),
                    ("ind_cc", r"ind\(c=[0-9.]+/([0-9.]+)/"),
                    ("bar_c", r"bar\(c=([0-9.]+)\+"),
                    ("bar_imp", r"bar\(c=[0-9.]+\+([0-9.]+)/"),
                    ("bar_narrow", r"/n=([0-9.]+)/"),
                    ("bar_res", r"/r=([0-9.]+)/"),
                    ("bar_skip", r"/s=([0-9.]+) "),
                    ("bar_r", r"/s=[0-9.]+ r=([0-9.]+)\)"),
                    ("sdepth", r"sdepth=([0-9.]+)"),
                    ("clruav", r"clruav=([0-9.]+)"),
                    ("rpipe", r"rpipe=([0-9.]+)"),
                    ("rmerge", r"rmerge=([0-9.]+)"),
                    ("cfold", r"cfold=([0-9.]+)"),
                    ("res_commits", r"res_commit=([0-9.]+)\("),
                    ("res_commit_ms", r"res_commit=[0-9.]+\(([0-9.]+)ms\)"),
                    ("enc_cpu_ms", r"enc_cpu=([0-9.]+)ms"),
                    ("gpu_gap_ms", r"gpu_gap=([0-9.]+)ms"),
                    ("gpu_gap_max", r"max:([0-9.]+)ms\)"),
                    ("hud_min", r"hud\(min=([0-9.-]+)"),
                    ("hud_avg", r"avg=([0-9.-]+)"),
                    ("hud_dips10", r"<10=([0-9]+)"),
                    ("tlab_kib", r"tlab=([0-9.]+)KiB"),
                    ("res_allocs", r"res=([0-9]+)\("),
                    ("res_gib", r"res=[0-9]+\(([0-9.]+)GiB"),
                    ("dev_gib", r"dev=([0-9.]+)GiB"),
                ]:
                    m = re.search(pat, line)
                    if m:
                        rec[key] = float(m.group(1))
                if rec:
                    data["stats_frame"].append(rec)
            elif "macbox_metal: residency churn" in line:
                data["res_churn"].append(line)
            elif "compute pipeline profile id" in line:
                # gdk-gpu logs `profile_id=<8 hex> shader=<hash>` for every compute pipeline it
                # builds at MACBOX_METAL_STATS>=2: the same id the bridge prints in gpu_hot.
                m = re.search(r"profile_id=([0-9a-f]{8})\b.*?shader=([^\s,]+)", line)
                if m:
                    data["profile_shaders"][m.group(1)].add(m.group(2))
            elif "macbox_metal: gpu_hot/frame" in line:
                # The bridge prints `gpu_hot/frame (uniq_c=.. sum_c=..ms drop=..): comp=[..]` with
                # `<hash>(<tx>x<ty>x<tz>,<dxil>B):<ms>ms(<encs>e/<disps>d)` per pipeline, or
                # `multi:<ms>ms(<encs>e/<disps>d)` for encoders that ran several.
                mc = re.search(r"comp=\[(.*?)\]", line)
                if mc:
                    for tok in mc.group(1).split():
                        m = re.match(r"([^:(]+)(?:\(([^)]*)\))?:([0-9.]+)ms\(([0-9.]+)e/[0-9.]+d\)", tok)
                        if m:
                            data["gpu_hot_comp"][m.group(1)].append((float(m.group(3)), float(m.group(4)), m.group(2) or ""))
                mr = re.search(r"rend=\[(.*?)\]", line)
                if mr:
                    for tok in mr.group(1).split():
                        m = re.match(r"([^:]+):([0-9.]+)ms\(([0-9.]+)\)", tok)
                        if m:
                            data["gpu_hot_rend"][m.group(1)].append((float(m.group(2)), float(m.group(3))))
            elif "metal cpu breakdown" in line:
                data["cpu_breakdowns"].append(line)
            elif "metal memory breakdown" in line:
                data["mem_breakdowns"].append(line)
            elif "long frame" in line:
                data["long_frames"].append(line)
            elif re.search(r"\bcommand buffer(?: \d+(?: \([^\n]*\))?)? failed\b", line) or "Insufficient Memory" in line:
                data["errors"].append(line)
    return data


def parse_footprint(path):
    snaps = []
    if not os.path.exists(path):
        return snaps
    cur = None
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("=== T="):
                if cur:
                    snaps.append(cur)
                m = re.search(r"T=(\d+)s", line)
                cur = {"t": int(m.group(1)) if m else 0, "total": "", "cats": {}}
            elif cur is not None:
                mt = re.search(r"Footprint:\s+([0-9.]+\s*[A-Za-z]+)", line)
                if mt:
                    cur["total"] = mt.group(1)
                mc = re.match(r"\s*([0-9.]+)\s*(B|KB|MB|GB)\s+[0-9.]+\s*(?:B|KB|MB|GB)\s+[0-9.]+\s*(?:B|KB|MB|GB)\s+(\d+)\s+(.+?)\s*$", line)
                if mc:
                    val = float(mc.group(1))
                    unit = mc.group(2)
                    mb = val * {"B": 1 / 1048576, "KB": 1 / 1024, "MB": 1, "GB": 1024}[unit]
                    cur["cats"][mc.group(4)] = (mb, int(mc.group(3)))
    if cur:
        snaps.append(cur)
    return snaps


def parse_vmstat(path):
    snaps = []
    if not os.path.exists(path):
        return snaps
    cur = None
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("=== T="):
                if cur:
                    snaps.append(cur)
                m = re.search(r"T=(\d+)s", line)
                cur = {"t": int(m.group(1)) if m else 0, "vm": {}, "cpu": None, "rss_mb": None}
            elif cur is not None:
                mv = re.match(r'^"?([^":]+)"?:\s+(\d+)\.', line.strip())
                if mv:
                    cur["vm"][mv.group(1)] = int(mv.group(2))
                mp = re.match(r"\s*\d+\s+([0-9.]+)\s+[0-9.]+\s+(\d+)\s+\d+\s+", line)
                if mp:
                    cur["cpu"] = float(mp.group(1))
                    cur["rss_mb"] = int(mp.group(2)) / 1024.0
    if cur:
        snaps.append(cur)
    return snaps


def steady_slice(items):
    if len(items) <= 3:
        return items
    # Skip initial warmup/loading windows (first 35%)
    return items[len(items) // 3 :]


def main():
    if len(sys.argv) < 2:
        print("Usage: profile-analyze.py <profile-dir>", file=sys.stderr)
        sys.exit(1)
    out = sys.argv[1]
    run = parse_run_log(os.path.join(out, "run.log"))
    fps_snaps = parse_footprint(os.path.join(out, "footprint.log"))
    vm_snaps = parse_vmstat(os.path.join(out, "vmstat.log"))

    lines = ["# MacBox Full-Stack Profile Report", ""]
    meta_path = os.path.join(out, "meta.txt")
    if os.path.exists(meta_path):
        lines.append("## Host & Run Configuration")
        lines.append("```")
        lines.append(open(meta_path).read().strip())
        lines.append("```")
        lines.append("")

    # Frame summaries (steady-state)
    f_all = [kv for kv, _ in run["frame_summaries"]]
    f_ss = steady_slice(f_all)
    lines.append(f"## 1. Frame Rate & Pacing (steady-state {len(f_ss)}/{len(f_all)} reporting windows)")
    if f_ss:
        lines.append(f"- **FPS (native present):** avg `{fmt(mean([x['fps'] for x in f_ss]))}` | min `{fmt(min(x['fps'] for x in f_ss))}` | max `{fmt(max(x['fps'] for x in f_ss))}` (mean of window rates)")
        lines.append(f"- **Frame ms:** avg `{fmt(mean([x.get('frame_ms',0) for x in f_ss]),1)}` | p50 `{fmt(mean([x.get('p50_ms',0) for x in f_ss]),1)}` | p95 `{fmt(mean([x.get('p95_ms',0) for x in f_ss]),1)}` | p99 `{fmt(mean([x.get('p99_ms',0) for x in f_ss]),1)}` | max `{fmt(max(x.get('max_ms',0) for x in f_ss),1)}`")
        lines.append(f"- **Stalls >100ms:** total `{int(sum(x.get('over_100ms',0) for x in f_ss))}`")
        lines.append(f"- **GPU ms (reported):** `{fmt(mean([x.get('gpu_ms',0) for x in f_ss]),1)}` | **Upload ms:** `{fmt(mean([x.get('upload_ms',0) for x in f_ss]),2)}` | **Present CPU ms:** `{fmt(mean([x.get('present_ms',0) for x in f_ss]),2)}`")
    else:
        lines.append("- No `metal frame summary` lines captured.")
    lines.append("")

    # GPU pass breakdown
    g_ss = steady_slice(run["gpu_ms"])
    lines.append(f"## 2. Apple Silicon Hardware GPU Pass Breakdown (steady-state {len(g_ss)} windows)")
    if g_ss:
        enc_sum = mean([x.get("enc_sum", 0) for x in g_ss])
        cb_ms = mean([x.get("cb", 0) for x in g_ss])
        mfx_ms = mean([x.get("mfx", 0) for x in g_ss])
        lines.append(f"- **Total CB wall:** `{fmt(cb_ms)} ms` | **MetalFX:** `{fmt(mfx_ms)} ms` | **Encoder sum:** `{fmt(enc_sum)} ms`")
        buckets = [
            ("Compute (title)", "comp_title"),
            ("Compute (clamp)", "comp_clamp"),
            ("Compute (mix)", "comp_mix"),
            ("Compute (aux)", "comp_aux"),
            ("Render (color)", "rend_color"),
            ("Render (depth)", "rend_depth"),
            ("Render (vtx)", "rend_vtx"),
            ("Render (frag)", "rend_frag"),
            ("Blit (sync_depth)", "blit_sdepth"),
            ("Blit (other)", "blit_other"),
        ]
        lines.append("| Pass Bucket | Avg ms/frame | % of enc_sum |")
        lines.append("|---|---:|---:|")
        for label, key in buckets:
            v = mean([x.get(key, 0) for x in g_ss])
            pct = (v / enc_sum * 100.0) if enc_sum > 0 else 0.0
            lines.append(f"| {label} | {fmt(v)} | {fmt(pct, 1)}% |")
        classes = ("indirect", "mesh", "direct", "other")
        tagged = [x for x in g_ss if all("color_" + c in x for c in classes)]
        if tagged:
            lines.append("")
            lines.append("Color encoder time by draw type in ms/frame. Mixed passes count once under the first applicable type.")
            lines.append(" | ".join(f"{c} `{fmt(mean([x['color_' + c] for x in tagged]))}`" for c in classes))
    else:
        lines.append("- No `gpu_ms/frame` lines captured.")
    lines.append("")

    # Hot compute shaders
    lines.append("## 3. Top Hot Compute Pipelines (aggregated across run)")
    if run["gpu_hot_comp"]:
        ranked = sorted(
            run["gpu_hot_comp"].items(),
            key=lambda kv: mean([v[0] for v in kv[1]]),
            reverse=True,
        )[:15]
        lines.append("| Pipeline | Shader | Avg ms/frame | Max ms/frame | Avg encs/frame | Meta |")
        lines.append("|---|---|---:|---:|---:|---|")
        for name, vals in ranked:
            shaders = sorted(run["profile_shaders"].get(name, ()))
            # Several shaders can share an id only by FNV collision or an identical container prefix.
            shader = ", ".join(f"`{h}`" for h in shaders) if shaders else "-"
            lines.append(f"| `{name}` | {shader} | {fmt(mean([v[0] for v in vals]))} | {fmt(max(v[0] for v in vals))} | {fmt(mean([v[1] for v in vals]), 1)} | {vals[-1][2]} |")
    else:
        lines.append("- No `gpu_hot/frame` compute entries captured.")
    lines.append("")

    # Bridge submission & barrier stats
    s_ss = steady_slice(run["stats_frame"])
    lines.append(f"## 4. GPU Submission, Encoders, Barriers & CPU Encode ({len(s_ss)} windows)")
    if s_ss:
        def sm(k): return mean([x.get(k, 0) for x in s_ss])
        lines.append(f"- **HUD FPS (incl. FG):** avg `{fmt(sm('hud_avg'), 1)}` | min `{fmt(min(x.get('hud_min', 0) for x in s_ss), 1)}` | dips<10 `{int(sum(x.get('hud_dips10', 0) for x in s_ss))}`")
        lines.append(f"- **Command buffers/frame:** `{fmt(sm('cbs'), 1)}` | **Encoders:** compute `{fmt(sm('enc_c'), 1)}`, render `{fmt(sm('enc_r'), 1)}`, blit `{fmt(sm('enc_b'), 1)}`")
        lines.append(f"- **Calls/frame:** dispatches `{fmt(sm('disp'), 1)}`, draws `{fmt(sm('draw'), 1)}`, mesh `{fmt(sm('mesh'), 1)}`, ind_c `{fmt(sm('ind_cb'), 1)}/{fmt(sm('ind_cc'), 1)}`")
        lines.append(f"- **Barriers/frame:** compute `{fmt(sm('bar_c'), 1)}` (imp `{fmt(sm('bar_imp'), 1)}`, narrow `{fmt(sm('bar_narrow'), 1)}`, res `{fmt(sm('bar_res'), 1)}`, skip `{fmt(sm('bar_skip'), 1)}`), render `{fmt(sm('bar_r'), 1)}`")
        lines.append(f"- **Aux/frame:** sync_depth `{fmt(sm('sdepth'), 1)}`, clear_uav `{fmt(sm('clruav'), 1)}`, rpipe `{fmt(sm('rpipe'), 1)}`, rmerge `{fmt(sm('rmerge'), 1)}`, color clears folded `{fmt(sm('cfold'), 1)}`")
        lines.append(f"- **Encode CPU:** `{fmt(sm('enc_cpu_ms'))} ms` | **GPU Gap:** `{fmt(sm('gpu_gap_ms'))} ms` (max `{fmt(max(x.get('gpu_gap_max', 0) for x in s_ss))} ms`) | **Residency commits:** `{fmt(sm('res_commits'))}` (`{fmt(sm('res_commit_ms'))} ms`)")
        lines.append(f"- **Metal Residency (last window):** `{int(s_ss[-1].get('res_allocs', 0))}` allocs, `{fmt(s_ss[-1].get('res_gib', 0))} GiB` resident, device `{fmt(s_ss[-1].get('dev_gib', 0))} GiB`")
    lines.append("")

    # Latest CPU & memory breakdown lines verbatim
    if run["cpu_breakdowns"]:
        lines.append("## 5. Latest CPU & Residency Breakdown Lines")
        lines.append("```")
        for l in run["cpu_breakdowns"][-3:]:
            lines.append(l)
        for l in run["mem_breakdowns"][-2:]:
            lines.append(l)
        for l in run["res_churn"][-2:]:
            lines.append(l)
        lines.append("```")
        lines.append("")

    # Memory footprint timeline
    lines.append("## 6. macOS Footprint & Swap / Compression Timeline")
    if fps_snaps:
        lines.append("| Time | Total | IOAccel (MB / reg) | Unmapped GPU (MB) | WINE_RESERVE (MB) | Untagged (MB / reg) |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        for sn in fps_snaps:
            ioa = sn["cats"].get("IOAccelerator (graphics)", (0, 0))
            unm = sn["cats"].get("Owned physical footprint (unmapped) (graphics)", (0, 0))
            wr = sn["cats"].get("WINE_RESERVE", (0, 0))
            unt = sn["cats"].get("Untagged", (0, 0))
            lines.append(f"| {sn['t']}s | {sn['total']} | {ioa[0]:.0f} / {ioa[1]} | {unm[0]:.0f} | {wr[0]:.0f} | {unt[0]:.0f} / {unt[1]} |")
    if len(vm_snaps) >= 2:
        first_vm, last_vm = vm_snaps[0]["vm"], vm_snaps[-1]["vm"]
        lines.append("")
        lines.append("### macOS VM / Compression / Swap Delta (start -> end, 16 KiB pages)")
        for k in ["Pages occupied by compressor", "Pages stored in compressor", "Compressions", "Decompressions", "Pageins", "Pageouts", "Swapins", "Swapouts"]:
            if k in first_vm and k in last_vm:
                d = last_vm[k] - first_vm[k]
                mb = last_vm[k] * 16 / 1024.0
                lines.append(f"- **{k}:** `{first_vm[k]}` -> `{last_vm[k]}` (delta `{d:+d}`, current `{mb:.0f} MiB`)")
    lines.append("")

    if run["errors"]:
        lines.append(f"## 7. GPU / Memory Errors ({len(run['errors'])})")
        lines.append("```")
        lines.extend(run["errors"][:15])
        lines.append("```")

    report = "\n".join(lines) + "\n"
    report_path = os.path.join(out, "report.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Wrote {report_path}")
    print(report)


if __name__ == "__main__":
    main()

PYEOF
}

if [ "${1:-}" = "--analyze" ] && [ -n "${2:-}" ]; then
    analyze_profile "$2"
    exit 0
fi

DURATION=0
OUT=""
STATS_LEVEL=3

while [ $# -gt 0 ]; do
    case "$1" in
        --duration)
            DURATION="$2"; shift 2 ;;
        --duration=*)
            DURATION="${1#*=}"; shift ;;
        --out)
            OUT="$2"; shift 2 ;;
        --out=*)
            OUT="${1#*=}"; shift ;;
        --stats)
            STATS_LEVEL="$2"; shift 2 ;;
        --stats=*)
            STATS_LEVEL="${1#*=}"; shift ;;
        --)
            shift; break ;;
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0 ;;
        *)
            break ;;
    esac
done

if [ -z "$OUT" ]; then
    OUT="/tmp/macbox-profile-$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$OUT"

export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:/opt/homebrew/bin:$PATH"
export MACBOX_METAL_STATS="$STATS_LEVEL"
export MACBOX_PHYSICAL_MAP_STATS="${MACBOX_PHYSICAL_MAP_STATS:-1}"
export MACBOX_METAL_FRAME_TRACE="${MACBOX_METAL_FRAME_TRACE:-1}"

# Record host & git metadata
{
    echo "timestamp=$(date -Iseconds)"
    echo "git_head=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "git_branch=$(git -C "$ROOT" branch --show-current 2>/dev/null || echo unknown)"
    echo "hw_model=$(sysctl -n hw.model 2>/dev/null || echo unknown)"
    echo "cpu_brand=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
    echo "mem_bytes=$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
    echo "macos=$(sw_vers -productVersion 2>/dev/null || echo unknown)"
    echo "stats_level=$STATS_LEVEL"
    echo "duration_s=$DURATION"
    env | grep -E '^MACBOX_|^MIMALLOC_' | sort || true
} > "$OUT/meta.txt"

echo "profile-harness: output dir = $OUT"
echo "profile-harness: stats=$STATS_LEVEL duration=${DURATION}s"

MONITOR_PID=""
RUN_PID=""

cleanup() {
    if [ -n "$MONITOR_PID" ]; then
        kill "$MONITOR_PID" 2>/dev/null || true
    fi
    if [ -n "$RUN_PID" ] && kill -0 "$RUN_PID" 2>/dev/null; then
        kill -TERM "$RUN_PID" 2>/dev/null || true
        # Give macbox_metal teardown time to drain and end residency cleanly so
        # AGXDeviceUserClient is not left wedged in ?E by a premature SIGKILL.
        for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
            kill -0 "$RUN_PID" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$RUN_PID" 2>/dev/null; then
            # A hung launcher must not leak into the next sequential profile.
            kill -KILL "$RUN_PID" 2>/dev/null || true
        fi
        wait "$RUN_PID" 2>/dev/null || true
    fi
    # Do not signal a process found by name: it may belong to a different
    # MacBox session. RUN_PID is the launcher this harness actually started.
    echo "profile-harness: generating report..."
    analyze_profile "$OUT" || true
}
trap cleanup EXIT INT TERM

# Background monitor: footprint, vm_stat, ps, iostat, and two CPU samples
(
    t=0
    sampled1=0
    sampled2=0
    {
        echo "=== T=0s $(date -Iseconds) ==="
        vm_stat 2>/dev/null || true
    } >> "$OUT/vmstat.log"
    while true; do
        sleep 10
        t=$((t + 10))
        GDK_PID="$(pgrep -f 'gdk-run\.exe' | head -n 1 || true)"
        {
            echo "=== T=${t}s $(date -Iseconds) pid=${GDK_PID:-none} ==="
            if [ -n "$GDK_PID" ]; then
                ps -o pid,pcpu,pmem,rss,vsz,etime -p "$GDK_PID" 2>/dev/null || true
            fi
            vm_stat 2>/dev/null || true
            # A positional interval overrides -c on macOS and leaves iostat
            # running forever, preventing all subsequent footprint samples.
            iostat -d -c 2 -w 1 2>/dev/null | tail -n 3 || true
        } >> "$OUT/vmstat.log"
        if [ -n "$GDK_PID" ]; then
            {
                echo "=== T=${t}s $(date -Iseconds) pid=$GDK_PID ==="
                footprint -p "$GDK_PID" 2>/dev/null | head -n 35 || true
            } >> "$OUT/footprint.log"
            if [ "${MACBOX_PROFILE_SAMPLE:-0}" = "1" ]; then
                if [ "$sampled1" -eq 0 ] && [ "$t" -ge 50 ]; then
                    sampled1=1
                    sample "$GDK_PID" 3 -file "$OUT/sample-1.txt" >/dev/null 2>&1 || true
                elif [ "$sampled2" -eq 0 ] && [ "$t" -ge 100 ]; then
                    sampled2=1
                    sample "$GDK_PID" 3 -file "$OUT/sample-2.txt" >/dev/null 2>&1 || true
                fi
            fi
        fi
    done
) &
MONITOR_PID=$!

# Launch MacBox with --stats and --log info (caller args follow so caller flags/exe work normally)
if [ "$DURATION" -gt 0 ]; then
    "$ROOT/macbox.sh" --stats "$STATS_LEVEL" --log info "$@" > "$OUT/run.log" 2>&1 &
    RUN_PID=$!
    elapsed=0
    while [ "$elapsed" -lt "$DURATION" ] && kill -0 "$RUN_PID" 2>/dev/null; do
        sleep 2
        elapsed=$((elapsed + 2))
    done
else
    "$ROOT/macbox.sh" --stats "$STATS_LEVEL" --log info "$@" 2>&1 | tee "$OUT/run.log"
fi

