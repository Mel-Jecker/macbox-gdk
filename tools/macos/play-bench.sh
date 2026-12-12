#!/bin/sh
# Run a repeatable input scenario and summarise its steady-state Metal log.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
exec python3 - "$root" "$@" <<'PYEOF'
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

FRAME = b"metal frame summary"
ANSI_STYLE = re.compile(rb"\x1b\[[0-9;]*m")
FPS_FIELD = re.compile(rb"\bfps=\d+(?:\.\d+)?(?=$|\s)")
KEY_NAME = re.compile(r"[A-Za-z0-9]|Enter|Esc|Tab|Back|Up|Down|Left|Right")
RELEASE_GAP = 0.2
POLL_INTERVAL = 0.05
LOG_READ_SIZE = 64 * 1024
MAX_LOG_LINE = 64 * 1024
stop_signal = None


class RunFailed(Exception):
    """A launch or gameplay failure eligible for retry."""


def seconds(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("expected finite, non-negative seconds")
    return result


def read_scenario(path):
    events = []
    for entry in re.split(r"[,\n]", path.read_text(encoding="utf-8")):
        if not entry.strip():
            continue
        try:
            at, key, *holds = (part.strip() for part in entry.split(":"))
            if not KEY_NAME.fullmatch(key) or len(holds) > 1:
                raise ValueError
            start = seconds(at)
            hold = seconds(holds[0]) if holds else 0.2
            if not math.isfinite(start + hold) or hold == 0:
                raise ValueError
        except ValueError:
            raise ValueError(f"{path}: invalid key entry {entry!r}") from None
        events.append((start, key, hold))
    if not events:
        raise ValueError(f"{path}: scenario is empty")
    return events


def scenario_schedule(events, duration, loop, seed):
    """Expand against one clock, including the seeded motion between passes."""
    rng = random.Random(seed)
    period = max(at + hold for at, _, hold in events) + RELEASE_GAP
    offset = 0
    while offset < duration:
        for at, key, hold in events:
            if offset + at < duration:
                yield offset + at, key, hold
        offset += period
        if seed is not None:
            while offset < duration:
                hold = rng.uniform(0.5, 2.0)
                yield offset, rng.choice("WASD"), hold
                yield offset, rng.choice("IJKL"), hold
                offset += hold + RELEASE_GAP
                if loop:
                    break
        if not loop:
            break


def publish_keys(path, events):
    pending = path.with_suffix(".next")
    pending.write_text("".join(f"{at:.9f}:{key}:{hold:.9f}\n" for at, key, hold in events),
                       encoding="ascii")
    pending.replace(path)


def note(message):
    print(f"play-bench: {message}", file=sys.stderr, flush=True)


def request_stop(signum, _frame):
    global stop_signal
    stop_signal = signum


def check_stop():
    if stop_signal is not None:
        raise SystemExit(128 + stop_signal)


def stop_process(process):
    # Scope both signals to this launch. Give run.sh time for prefix cleanup
    # before forcing an unresponsive launcher or any surviving descendants out.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                pass
    process.wait()


def prepare_probe(root, tmp):
    probe = shutil.which("window-probe")
    if probe:
        return probe
    probe = tmp / "window-probe"
    try:
        subprocess.run(["swiftc", "-O", "-module-cache-path", str(tmp / "swift-cache"),
                        str(root / "tools/macos/window-probe.swift"), "-o", str(probe)],
                       check=True, timeout=60, capture_output=True)
    except (OSError, subprocess.SubprocessError) as error:
        note(f"warning: no window capture possible (could not build window-probe: {error})")
        if getattr(error, "stderr", None):
            note(error.stderr.decode("utf-8", errors="replace").strip())
        return None
    return probe


def probe_output(*command):
    return subprocess.run(command, check=True, timeout=2, capture_output=True,
                          text=True, encoding="utf-8", errors="replace").stdout.strip()


def capture_window(probe, launch_pid, owner, path, previous):
    window = probe_output(probe, "find", str(launch_pid), owner)
    if not window.isascii() or not window.isdecimal() or int(window) == 0:
        raise ValueError("no matching window")
    path.unlink(missing_ok=True)
    try:
        probe_output("screencapture", "-x", "-o", "-l", window, str(path))
        if not path.stat().st_size:
            raise ValueError("empty window capture")
        diff = None
        if previous is not None and previous[0] == window:
            diff = float(probe_output(probe, "diff", str(previous[1]), str(path)))
            if not 0 <= diff <= 255:
                raise ValueError("invalid luma difference")
        return (window, path), diff
    except (OSError, ValueError, subprocess.SubprocessError):
        path.unlink(missing_ok=True)
        raise


class StuckRecovery:
    def __init__(self, probe, launch_pid, executor, captures, series, keys, scenario, args):
        self.probe = probe
        self.launch_pid = launch_pid
        self.executor = executor
        self.captures = captures
        self.series = series
        self.keys = keys
        self.scenario = scenario
        self.args = args
        self.started = time.monotonic()
        self.next_capture = self.started + args.stuck_interval
        self.slot = 0
        self.pending = None
        self.previous = None
        self.warned = False
        self.low_checks = 0
        self.paused = 0
        self.recoveries = 0
        self.diff_count = 0
        self.diff_total = 0.0

    def tick(self, now):
        if self.pending is not None:
            if not self.pending.done():
                return
            try:
                self.previous, diff = self.pending.result()
            except (OSError, ValueError, subprocess.SubprocessError):
                if not self.warned:
                    note(f"warning: no window capture possible for launch {self.launch_pid}; "
                         f"check Screen Recording permission and the window owner ({self.args.window_owner!r})")
                self.warned = True
                self.previous, diff = None, None
            else:
                self.warned = False
                self.slot = 1 - self.slot
            self.pending = None
            self.record_diff(now, diff)
        if now >= self.next_capture:
            path = self.captures[self.slot]
            self.pending = self.executor.submit(capture_window, self.probe, self.launch_pid,
                                                self.args.window_owner, path, self.previous)
            self.next_capture = now + self.args.stuck_interval

    def record_diff(self, now, diff):
        if diff is None:
            self.low_checks = 0
            return
        elapsed = now - self.started
        print(f"{elapsed:.3f},{diff:.6f}", file=self.series, flush=True)
        self.diff_count += 1
        self.diff_total += diff
        self.low_checks = self.low_checks + 1 if diff < self.args.stuck_threshold else 0
        if self.low_checks < 2:
            return

        turn = "AD"[self.recoveries % 2]
        turn_at = 1.5 + RELEASE_GAP
        resume_at = turn_at + 1.0 + RELEASE_GAP
        scenario_time = elapsed - self.paused
        schedule = [(0, "S", 1.5), (turn_at, turn, 1.0)]
        # The keys file restarts its clock on replacement. Resume from the
        # interrupted point, including the remaining portion of any active hold.
        for at, key, hold in self.scenario:
            if at + hold > scenario_time:
                start = max(at, scenario_time)
                schedule.append((resume_at + start - scenario_time, key, at + hold - start))
        publish_keys(self.keys, schedule)
        self.recoveries += 1
        note(f"stuck recovery {self.recoveries} at {elapsed:.3f}s (diff {diff:g})")
        self.paused += resume_at
        self.previous = None
        self.low_checks = 0
        self.next_capture = now + resume_at + self.args.stuck_interval

    def summarize(self):
        mean = f"{self.diff_total / self.diff_count:.3f}" if self.diff_count else "n/a"
        print(f"stuck recovery: {self.recoveries} recoveries, mean diff {mean} "
              f"({self.diff_count} checks)")


class Monitor:
    def __init__(self, process, stream, freeze_timeout):
        self.process = process
        self.stream = stream
        self.freeze_timeout = freeze_timeout
        self.pending = b""
        self.last_frame = None

    def complete_lines(self, chunk):
        *lines, partial = chunk.split(b"\n")
        for raw in lines:
            if self.pending is not None and len(self.pending) + len(raw) <= MAX_LOG_LINE:
                yield self.pending + raw
            self.pending = b""
        # None discards the rest of an oversized record through its newline.
        # The launcher already writes every byte to the full log.
        if self.pending is not None:
            if len(self.pending) + len(partial) <= MAX_LOG_LINE:
                self.pending += partial
            else:
                self.pending = None

    def watch(self, duration, ready=None, measure=None, recovery=None):
        deadline = time.monotonic() + duration
        frames = 0
        while True:
            check_stop()
            now = time.monotonic()
            chunk = self.stream.read(LOG_READ_SIZE)
            matched = False
            for raw in self.complete_lines(chunk):
                line = ANSI_STYLE.sub(b"", raw)
                if b"MacBox: unhandled exception" in line or b"wine: Unhandled" in line:
                    raise RunFailed("crash reported in launch log")
                if FRAME in line:
                    self.last_frame = now
                    if measure is not None and now < deadline and FPS_FIELD.search(line):
                        frames += 1
                if ready is not None and ready in line:
                    matched = True
                if measure is not None and now < deadline:
                    measure.write(raw + b"\n")

            status = self.process.poll()
            if status is not None:
                raise RunFailed(f"launcher exited early (status {status})")
            if ready is None and now - self.last_frame >= self.freeze_timeout:
                raise RunFailed(f"no metal frame summary for {self.freeze_timeout:g}s")
            if now >= deadline:
                if ready is not None:
                    raise RunFailed("readiness timeout")
                return frames
            if matched:
                # Before readiness the separate startup timeout applies.
                self.last_frame = now
                return frames
            if recovery is not None:
                recovery.tick(now)
            if len(chunk) < LOG_READ_SIZE:
                time.sleep(min(POLL_INTERVAL, max(0, deadline - time.monotonic())))


def run_attempt(command, env, log, measure_log, keys, menu, scenario, args, probe, capture_dir):
    publish_keys(keys, ())
    with ExitStack() as stack, log.open("wb") as output, log.open("rb") as stream:
        recovery = None
        if args.stuck_recover:
            series = stack.enter_context(log.with_suffix(".stuck.csv").open("w", encoding="ascii"))
            print("elapsed_s,mean_luma_diff", file=series, flush=True)
            captures = []
            executor = None
            if probe is not None:
                captures = [capture_dir / f"window-{slot}.png" for slot in range(2)]
                for path in captures:
                    path.unlink(missing_ok=True)
                executor = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            monitor = Monitor(process, stream, args.freeze_timeout)
            monitor.watch(args.ready_timeout, ready=args.ready_line.encode("utf-8"))
            if menu:
                note(f"ready, sending {len(menu)} menu presses")
                publish_keys(keys, menu)
                last_at, _, hold = menu[-1]
                monitor.watch(last_at + hold + RELEASE_GAP)

            note(f"starting scenario ({args.warmup:g}s warm-up, {args.duration:g}s measurement)")
            publish_keys(keys, scenario)
            if args.stuck_recover:
                recovery = StuckRecovery(probe, process.pid, executor, captures, series, keys, scenario, args)
            active_recovery = recovery if probe is not None else None
            monitor.watch(args.warmup, recovery=active_recovery)
            with measure_log.open("wb") as measure:
                # --since 2 discards the first batch of each metric, which
                # may contain frames from before the measurement started.
                measure.write(b"# play-bench measurement\n")
                frames = monitor.watch(args.duration, measure=measure, recovery=active_recovery)
            if frames < 2:
                raise RunFailed("measurement captured fewer than two frame summaries")
        finally:
            stop_process(process)
    return recovery


def main():
    root = Path(sys.argv[1]).resolve()
    parser = argparse.ArgumentParser(prog="play-bench.sh",
                                     usage="%(prog)s [options] -- <macbox.sh run args>")
    parser.add_argument("--scenario", required=True, type=Path, help="file of timed key entries")
    parser.add_argument("--loop", action="store_true", help="repeat the scenario after the last release")
    parser.add_argument("--seed", type=int, help="add repeatable random movement and turns")
    parser.add_argument("--stuck-recover", action="store_true", help="recover from low window motion")
    parser.add_argument("--window-owner", default="wine", help="window owner substring (default: %(default)s)")
    parser.add_argument("--stuck-threshold", type=seconds, default=2.0,
                        help="luma difference threshold (default: %(default)s)")
    parser.add_argument("--stuck-interval", type=seconds, default=4,
                        help="seconds between window captures (default: %(default)s)")
    parser.add_argument("--ready-line", default=FRAME.decode(), help="literal readiness text (default: %(default)s)")
    parser.add_argument("--ready-timeout", type=seconds, default=180, help="startup timeout in seconds (default: %(default)s)")
    parser.add_argument("--menu-key", default="Enter", help="key for the menu phase (default: %(default)s)")
    parser.add_argument("--menu-gap", type=seconds, default=4, help="seconds between presses (default: %(default)s)")
    parser.add_argument("--menu-presses", type=int, default=5, help="menu press count, 0 to skip (default: %(default)s)")
    parser.add_argument("--warmup", type=seconds, default=10, help="seconds before measurement (default: %(default)s)")
    parser.add_argument("--duration", type=seconds, default=30, help="measurement seconds (default: %(default)s)")
    parser.add_argument("--freeze-timeout", type=seconds, default=20, help="seconds without a frame summary (default: %(default)s)")
    parser.add_argument("--retries", type=int, default=1, help="additional attempts after failure (default: %(default)s)")
    parser.add_argument("--out", type=Path, help="new output directory (default: a temporary directory)")
    parser.add_argument("run_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(sys.argv[2:])
    if args.run_args[:1] != ["--"] or len(args.run_args) < 2:
        parser.error("provide macbox.sh run arguments after --")
    if not args.ready_line.strip() or not KEY_NAME.fullmatch(args.menu_key):
        parser.error("provide nonempty readiness text and a supported menu key")
    if min(args.ready_timeout, args.menu_gap, args.duration, args.freeze_timeout) <= 0:
        parser.error("timeouts, menu gap and duration must be positive")
    if min(args.menu_presses, args.retries) < 0:
        parser.error("menu presses and retries must be non-negative")
    if not args.window_owner.strip() or args.stuck_interval <= 0 or args.stuck_threshold > 255:
        parser.error("provide a nonempty window owner, a positive stuck interval and a threshold from 0 to 255")

    try:
        events = read_scenario(args.scenario)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    menu_hold = min(0.2, args.menu_gap / 2)
    menu = [(index * args.menu_gap, args.menu_key, menu_hold)
            for index in range(args.menu_presses)]
    scenario = list(scenario_schedule(events, args.warmup + args.duration, args.loop, args.seed))
    output_path = args.out.resolve() if args.out is not None else Path(tempfile.gettempdir()).resolve()
    if args.stuck_recover and (output_path == root or root in output_path.parents or any(
        (directory / ".git").exists() for directory in (output_path, *output_path.parents)
    )):
        parser.error("window captures must be stored outside the source tree")
    if args.out is None:
        out = Path(tempfile.mkdtemp(prefix="macbox-play-bench.", dir=output_path))
    else:
        out = output_path
        out.mkdir(parents=True)
    capture_dir = out / "tmp"
    note(f"logs in {out}")

    command = [str(root / "macbox.sh"), "run", *args.run_args[1:]]
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    with tempfile.TemporaryDirectory(prefix="macbox-play-keys.",
                                     dir=out if args.stuck_recover else None) as tmp:
        work = Path(tmp).resolve()
        keys = work / "keys.txt"
        probe = prepare_probe(root, work) if args.stuck_recover else None
        if probe is not None:
            capture_dir.mkdir(mode=0o700)
        env = dict(os.environ, MACBOX_KEYS_FILE=str(keys))
        env.pop("MACBOX_KEYS", None)
        env.setdefault("MACBOX_LOG", "info")
        for attempt in range(1, args.retries + 2):
            check_stop()
            log = out / f"attempt-{attempt}.log"
            measure = out / f"attempt-{attempt}.measure.log"
            note(f"attempt {attempt}/{args.retries + 1}, log {log}")
            try:
                recovery = run_attempt(command, env, log, measure, keys, menu, scenario, args, probe, capture_dir)
            except RunFailed as error:
                note(str(error))
                continue
            check_stop()
            summary = root / "tools/macos/bench-summary.sh"
            if summary.is_file():
                status = subprocess.call(["sh", str(summary), str(measure), "--since", "2"])
            else:
                print(f"measurement log: {measure}")
                status = 0
            if recovery is not None:
                recovery.summarize()
            return status
    check_stop()
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as error:
        note(str(error))
        sys.exit(1)
PYEOF
