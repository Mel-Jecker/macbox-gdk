#!/bin/sh
set -eu
. "$(dirname "$0")/run-log.sh"

run_log_python "$@" <<'PYEOF'
import argparse
from datetime import datetime
import json
from statistics import mean, median

UTC_TIME = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z"
LOG_TIME = re.compile(rf"^({UTC_TIME})(?=\s|$)")
FRAME = "metal frame summary"
PACING = "macbox_metal: fg pacing ("
FLOW = "macbox_metal: fg flow pass:"
FLOW_FIELDS = re.compile(r"gpu mean ([\d.]+) ms, max ([\d.]+) ms over (\d+) passes")
GLASS_LOW = re.compile(r"\b1%low=([\d.]+)fps\b")
CACHE_MISS = re.compile(r"\bcached=false\b")


def utc_time(value):
    seconds, _, fraction = value[:-1].partition(".")
    return datetime.fromisoformat(f"{seconds}.{fraction[:6]:0<6}+00:00")


def log_time(line):
    match = LOG_TIME.match(line)
    return utc_time(match[1]) if match else None


def start_at(value):
    if re.fullmatch(r"[0-9]+", value) and int(value) > 0:
        return int(value)
    if re.fullmatch(UTC_TIME, value):
        try:
            return utc_time(value)
        except ValueError:
            pass
    raise argparse.ArgumentTypeError("expected a positive line number or a UTC timestamp ending in Z")


def metric(windows, field, aggregate):
    values = [window[field] for window in windows if field in window]
    return aggregate(values) if values else None


def frame_window_seconds(frame, timestamp, previous):
    if frame.get("verify_frames") and frame.get("frame_ms"):
        return frame["verify_frames"] * frame["frame_ms"] / 1000
    if timestamp and previous and timestamp > previous:
        return (timestamp - previous).total_seconds()
    return 5.0  # Nominal report period for older logs.


def low_fps(windows, field):
    times = [frame[field] for frame in windows if frame.get(field, 0) > 0]
    return 1000 / mean(times) if times else None


def pacing_fields(line):
    shown, _, rest = line.partition(" dropped ")
    dropped, _, glass = rest.partition(" glass_ms(")
    pacing = {
        f"{group}_{kind}": count
        for group, fields in (("shown", shown), ("dropped", dropped))
        for kind, count in number_fields(fields).items()
        if kind in ("real", "interp", "paced")
    }
    pacing.update(number_fields(glass))
    if match := GLASS_LOW.search(glass):
        pacing["low_fps"] = float(match[1])
    return pacing


def summarise(lines, since):
    active = since is None or since == 1
    # Each series reports on its own schedule. Its first batch may include warm-up.
    skip = set() if active else {FRAME, PACING, FLOW}
    frames, pacing, flows = [], [], []
    previous = None
    seconds = 0.0
    gpu_baseline = shader_misses = 0
    for number, line in enumerate(lines, 1):
        if not active:
            if isinstance(since, int):
                active = number >= since
            else:
                timestamp = log_time(line)
                active = timestamp is not None and timestamp >= since
            if not active:
                continue

        if FRAME in line:
            frame = number_fields(line)
            if "fps" not in frame:
                continue
            timestamp = log_time(line)
            if FRAME in skip:
                skip.remove(FRAME)
                gpu_baseline = frame.get("gpu_errors", 0)
            else:
                seconds += frame_window_seconds(frame, timestamp, previous)
                if 0 < frame.get("p99_ms", 0) <= frame.get("max_ms", 0):
                    frame["p999_estimate"] = frame["p99_ms"] + 0.9 * (frame["max_ms"] - frame["p99_ms"])
                frames.append(frame)
            previous = timestamp
        elif PACING in line:
            if PACING in skip:
                skip.remove(PACING)
            else:
                pacing.append(pacing_fields(line))
        elif FLOW in line and (match := FLOW_FIELDS.search(line)):
            if FLOW in skip:
                skip.remove(FLOW)
            else:
                flows.append((float(match[1]), float(match[2]), int(match[3])))
        elif CACHE_MISS.search(line) and ("shader translated" in line or "shader does not translate" in line):
            shader_misses += 1

    if not active:
        raise ValueError("--since is beyond the available log lines or timestamps")

    gpu_errors = next((frame["gpu_errors"] for frame in reversed(frames) if "gpu_errors" in frame), None)
    result = {
        "run_seconds": seconds if frames else None,
        "frame_windows": len(frames),
        "fps": {
            "mean": metric(frames, "fps", mean),
            "median": metric(frames, "fps", median),
            "1%_low": low_fps(frames, "p99_ms"),
            "0.1%_low": low_fps(frames, "p999_estimate"),
        },
        "gpu_ms": {"mean": metric(frames, "gpu_ms", mean), "max": metric(frames, "gpu_ms", max)},
        "frame_ms": {"mean": metric(frames, "frame_ms", mean), "max": metric(frames, "max_ms", max)},
        "over_100ms": metric(frames, "over_100ms", sum),
        "gpu_errors": max(0, gpu_errors - gpu_baseline) if gpu_errors is not None else None,
        "shader_cache_misses": shader_misses,
    }
    if pacing:
        counters = {
            key: sum(window.get(key, 0) for window in pacing)
            for key in ("shown_real", "shown_interp", "shown_paced", "dropped_real", "dropped_interp", "dropped_paced")
        }
        result["fg_pacing"] = {
            **counters,
            "dropped": counters["dropped_real"] + counters["dropped_interp"] + counters["dropped_paced"],
            "glass_mean_ms": metric(pacing, "mean", mean),
            "glass_1%_low_fps": metric(pacing, "low_fps", mean),
        }
    if flows:
        passes = sum(count for _, _, count in flows)
        result["fg_flow_pass"] = {
            "passes": passes,
            "gpu_mean_ms": sum(avg * count for avg, _, count in flows) / passes if passes else None,
            "gpu_max_ms": max(peak for _, peak, _ in flows),
        }
    return result


def display(value):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def main():
    parser = argparse.ArgumentParser(
        prog="bench-summary.sh",
        description="Summarise completed reporting windows from a single MacBox run.",
    )
    parser.add_argument("log", help="path to a MacBox run log")
    parser.add_argument("--since", type=start_at, metavar="LINE-OR-TIMESTAMP",
                        help="start at a 1-based line or UTC timestamp and skip batches that may span warm-up")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args()
    try:
        with open(args.log, encoding="utf-8", errors="replace") as stream:
            result = summarise(log_lines(stream), args.since)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for key, value in result.items():
            if isinstance(value, dict):
                value = ", ".join(f"{name}={display(item)}" for name, item in value.items())
            print(f"{key}: {display(value)}")


if __name__ == "__main__":
    main()
PYEOF
