"""Measure the time of the tests, of a build, and of a workload.

`docs/profiling.md` gives the method. Each subcommand runs one measurement,
prints a report, and writes the data as JSON to `<target>/perf/`. Give an
older JSON file to `--compare` to see the changes. The options of this script
come first; the arguments after them (or after `--`) go to cargo.

    python scripts/perf.py tests [options] [nextest run arguments]
    python scripts/perf.py build [options] [cargo build arguments]
    python scripts/perf.py run [options] -- <command> [arguments]
    python scripts/perf.py heap <profile.json.gz> [--top N]
    python scripts/perf.py show <file.json> [--compare <older.json>]

- `tests` runs `cargo nextest run`, reads the time of each test from a JUnit
  report, and shows the slowest tests, the time of each binary and module,
  the share of very short tests, and the tests that are on the wrong side of
  the heavy tier (the `default-filter` of a nextest profile).
- `build` runs `cargo build --timings` (by default `--workspace --tests
  --profile test`) and shows the slowest units, the share of the time after
  the metadata (mostly code generation), and the critical path.
- `run` measures the wall time, the CPU time and the peak memory of a
  command. With `--sample` it records the command with samply instead, and
  shows the CPU time in the allocator and the functions that cause it.
  With `--test-binary <binary id>` the command is a test binary of nextest.
- `alloc` counts the allocations of a command (and their bytes) by call
  stack and by owner: the heap tracing of ETW on Windows (xperf), valgrind
  `dhat` on Linux. Use it before and after a change that cuts allocations.
- `heap` shows the heap work of a profile of samply again.

The script uses the Python standard library only and works on Windows,
Linux and macOS. It reads nothing of one repository, so each napbat
repository can hold a copy of it and of `perf_process.py` (the measurement
of one process) in `scripts/`. Keep the copies identical.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ElementTree
from collections import defaultdict
from operator import itemgetter
from pathlib import Path

import perf_process

# Tests below this time spend most of it in the start of a process.
SHORT_TEST = 0.1
# A test that the heavy-tier profile runs and that takes this time or more
# belongs in the heavy tier.
HEAVY_THRESHOLD = 5.0
# A test of the heavy tier that takes less than this time belongs in the
# default run.
FAST_THRESHOLD = 2.0
# The changes that `--compare` reports: at least this many seconds and this
# ratio of the older time.
MIN_DELTA = 0.5
MIN_RATIO = 0.2

# Options of `cargo nextest run` that `cargo nextest list` does not take.
# Each one in the first set takes a value.
RUN_ONLY_VALUE = frozenset(
    "-P --profile -j --test-threads --retries --max-fail --failure-output --success-output"
    " --status-level --final-status-level --show-progress --stress-count --stress-duration"
    " --message-format --message-format-version --debugger --tracer --no-tests"
    " --flaky-result".split()
)
RUN_ONLY_FLAG = frozenset(
    "--no-fail-fast --fail-fast --no-capture --nocapture --hide-progress-bar --no-output-indent"
    " --ignore-default-filter".split()
)


# --- Common --------------------------------------------------------------


def fail(message: str) -> None:
    """Stop the script with a message."""
    print(f"perf: {message}", file=sys.stderr)
    sys.exit(2)


def stamp() -> str:
    """Return the local time as a part of a file name."""
    return time.strftime("%Y%m%d-%H%M%S")


def option_value(arguments: list[str], names: tuple[str, ...]) -> str | None:
    """Return the value of the last option of `names` before `--`, or None."""
    value = None
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--":
            break
        for name in names:
            if argument == name and index + 1 < len(arguments):
                value = arguments[index + 1]
                index += 1
            elif argument.startswith(name + "=") and name.startswith("--"):
                value = argument[len(name) + 1 :]
            elif len(name) == 2 and argument.startswith(name) and len(argument) > 2:
                value = argument[2:]
        index += 1
    return value


def workspace(arguments: list[str]) -> dict:
    """Return the workspace root, the target directory and the packages."""
    result = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        fail(f"cargo metadata failed:\n{result.stderr}")
    metadata = json.loads(result.stdout)
    target = Path(option_value(arguments, ("--target-dir",)) or metadata["target_directory"])
    return {
        "root": Path(metadata["workspace_root"]),
        "target": target,
        "packages": {package["id"]: package for package in metadata["packages"]},
    }


def git(root: Path, *arguments: str) -> str:
    """Return the output of a git command, or an empty text."""
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=root, capture_output=True, text=True, encoding="utf-8"
        )
    except OSError:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def settings(root: Path, command: list[str]) -> dict:
    """Return the settings that a comparison must hold equal."""
    names = (
        "CARGO_BUILD_JOBS",
        "NEXTEST_TEST_THREADS",
        "NEXTEST_PROFILE",
        "RUSTFLAGS",
        "CARGO_TARGET_DIR",
    )
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": command,
        "commit": git(root, "rev-parse", "--short=12", "HEAD"),
        "dirty": bool(git(root, "status", "--porcelain", "--untracked-files=no")),
        "host": platform.node(),
        "os": platform.platform(),
        "cpus": os.cpu_count(),
        "environment": {name: os.environ[name] for name in names if name in os.environ},
    }


def save(target: Path, kind: str, name: str | None, data: dict) -> Path:
    """Write `data` to `<target>/perf/<kind>-<time>[-<name>].json`."""
    directory = target / "perf"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{kind}-{stamp()}{'-' + name if name else ''}.json"
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


def load(path: str, kind: str) -> dict:
    """Read a JSON file of this script and check its kind."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("kind") != kind:
        fail(f"{path} holds `{data.get('kind')}` data, not `{kind}` data")
    return data


def table(rows: list[tuple], header: tuple) -> None:
    """Print rows in columns; the numbers align to the right."""
    rows = [tuple(str(cell) for cell in row) for row in rows]
    widths = [max(len(cell) for cell in column) for column in zip(header, *rows, strict=True)]
    for row in (tuple(str(cell) for cell in header), *rows):
        cells = []
        for index, cell in enumerate(row):
            last = index == len(row) - 1
            numeric = cell[:1].isdigit() or cell[:1] in "+-"
            if last:
                cells.append(cell)
            else:
                cells.append(cell.rjust(widths[index]) if numeric else cell.ljust(widths[index]))
        print("  " + "  ".join(cells))


def split_options(
    arguments: list[str], parser: argparse.ArgumentParser
) -> tuple[argparse.Namespace, list[str]]:
    """Parse the options of this script at the start of `arguments`.

    The first argument that is not an option of the parser starts the
    arguments of cargo. A `--` ends the options of this script.
    """
    own: dict[str, bool] = {}
    for action in parser._actions:
        for name in action.option_strings:
            own[name] = action.nargs != 0
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--":
            rest = arguments[index + 1 :]
            break
        name = argument.split("=", 1)[0]
        if name not in own:
            rest = arguments[index:]
            break
        index += 2 if own[name] and "=" not in argument else 1
    else:
        rest = []
    return parser.parse_args(arguments[:index]), rest


def compare_times(
    title: str, older: dict[str, float], newer: dict[str, float], options: argparse.Namespace
) -> None:
    """Print the keys whose time changed by `--min-delta` and `--min-ratio` or more."""
    worse = []
    better = []
    for key in older.keys() & newer.keys():
        before, after = older[key], newer[key]
        delta = after - before
        if abs(delta) < options.min_delta:
            continue
        if delta > 0 and after >= before * (1 + options.min_ratio):
            worse.append((delta, before, after, key))
        elif delta < 0 and after <= before * (1 - options.min_ratio):
            better.append((delta, before, after, key))
    added = sorted(newer.keys() - older.keys(), key=lambda key: -newer[key])
    removed = sorted(older.keys() - newer.keys(), key=lambda key: -older[key])
    print(
        f"\n{title}: {len(worse)} slower, {len(better)} faster "
        f"(change >= {options.min_delta} s and >= {options.min_ratio:.0%}), "
        f"{len(added)} new, {len(removed)} gone"
    )
    for label, rows in (("Slower", sorted(worse, reverse=True)), ("Faster", sorted(better))):
        if rows:
            print(f" {label}:")
            table(
                [
                    (f"{d:+.2f}", f"{b:.2f}", f"{a:.2f}", f"{(a / b - 1) if b else 0:+.0%}", k)
                    for d, b, a, k in rows[: options.top]
                ],
                ("delta", "before", "after", "ratio", title.lower()),
            )
    for label, keys, times in (("New", added, newer), ("Gone", removed, older)):
        if keys:
            shown = ", ".join(f"{key} ({times[key]:.2f} s)" for key in keys[:5])
            more = f" and {len(keys) - 5} more" if len(keys) > 5 else ""
            print(f" {label}: {shown}{more}")


def compare_settings(older: dict, newer: dict, keys: tuple[str, ...]) -> None:
    """Warn when the two measurements used different settings."""
    for key in keys:
        if older.get(key) != newer.get(key):
            print(f"warning: `{key}` differs: {older.get(key)!r} then {newer.get(key)!r}")


def number(value: float) -> str:
    """Format a count as an integer and a time with two or one decimals."""
    if isinstance(value, int):
        return str(value)
    return f"{value:.2f}" if abs(value) < 100 else f"{value:.1f}"


def compare_totals(rows: list[tuple[str, float, float]]) -> None:
    """Print the totals of two measurements side by side."""
    table(
        [
            (name, number(before), number(after), f"{after / before - 1:+.1%}" if before else "")
            for name, before, after in rows
        ],
        ("total", "before", "after", "change"),
    )


def common_options(parser: argparse.ArgumentParser) -> None:
    """Add the options of every measurement."""
    parser.add_argument("--compare", metavar="JSON", help="an older measurement of the same kind")
    parser.add_argument("--name", help="a label for the file name of the JSON data")
    parser.add_argument("--top", type=int, default=25, help="the number of rows of each list")
    parser.add_argument(
        "--min-delta", type=float, default=MIN_DELTA, help="seconds of a reported change"
    )
    parser.add_argument(
        "--min-ratio", type=float, default=MIN_RATIO, help="ratio of a reported change"
    )


# --- Tests ---------------------------------------------------------------


def tests_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="perf.py tests", allow_abbrev=False)
    common_options(parser)
    parser.add_argument(
        "--tier-profile",
        default="default",
        help="the profile whose default-filter is the heavy tier",
    )
    parser.add_argument("--no-tier", action="store_true", help="do not check the heavy tier")
    parser.add_argument(
        "--threshold", type=float, default=HEAVY_THRESHOLD, help="seconds of a heavy test"
    )
    parser.add_argument(
        "--fast",
        type=float,
        default=FAST_THRESHOLD,
        help="seconds below which a heavy test is fast",
    )
    return parser


def read_junit(path: Path) -> tuple[float, list[dict], list[dict]]:
    """Return the run time, the tests and the setup scripts of a JUnit report of nextest."""
    root = ElementTree.parse(path).getroot()
    tests = []
    setup = []
    for suite in root.iter("testsuite"):
        for case in suite.iter("testcase"):
            tags = {child.tag for child in case}
            if tags & {"failure", "error"}:
                status = "fail"
            elif "skipped" in tags:
                status = "skip"
            elif tags & {"flakyFailure", "flakyError"}:
                status = "flaky"
            else:
                status = "pass"
            binary = case.get("classname") or suite.get("name") or ""
            # nextest reports each setup script as a test of `@setup-script:<name>`.
            (setup if binary.startswith("@setup-script:") else tests).append({
                "binary": binary,
                "name": case.get("name"),
                "seconds": float(case.get("time") or 0),
                "status": status,
            })
    return float(root.get("time") or 0), tests, setup


def selection_arguments(arguments: list[str]) -> list[str]:
    """Return the arguments of `nextest run` that `nextest list` also takes."""
    kept = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--":
            kept.extend(arguments[index:])
            break
        name = argument.split("=", 1)[0]
        if name in RUN_ONLY_FLAG:
            index += 1
        elif name in RUN_ONLY_VALUE:
            index += 1 if "=" in argument else 2
        elif argument[:2] in ("-j", "-P") and len(argument) > 2:
            index += 1
        else:
            kept.append(argument)
            index += 1
    return kept


def heavy_tier(arguments: list[str], profile: str) -> tuple[list[str] | None, str]:
    """Return the tests that the default-filter of `profile` leaves out.

    The tests are the ones that `arguments` select. nextest evaluates the
    filter itself through `cargo nextest list`.
    """
    command = ["cargo", "nextest", "list", "--message-format", "json", "--profile", profile]
    command += selection_arguments(arguments)
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-5:])
        return None, f"`{' '.join(command)}` failed:\n{tail}"
    listing = json.loads(result.stdout)
    excluded = []
    for suite in listing["rust-suites"].values():
        for name, case in suite["testcases"].items():
            match = case.get("filter-match", {})
            if match.get("status") == "mismatch" and match.get("reason") == "default-filter":
                excluded.append(f"{suite['binary-id']} {name}")
    return excluded, ""


def module_of(name: str) -> str:
    """Return the first two module levels of a test name."""
    return "::".join(name.split("::")[:-1][:2]) or "(top level)"


def key_of(test: dict) -> str:
    """Return the key of a test: `<binary id> <test name>`."""
    return f"{test['binary']} {test['name']}"


def grouped(items: list[dict], key) -> dict[str, list[float]]:
    """Return the seconds of the items by a group key."""
    result: dict[str, list[float]] = defaultdict(list)
    for item in items:
        result[key(item)].append(item["seconds"])
    return result


def sums(items: list[dict], key) -> dict[str, float]:
    """Return the total seconds of the items by a group key."""
    return {group: sum(times) for group, times in grouped(items, key).items()}


def group_table(items: list[dict], key, top: int, title: str) -> None:
    """Print the groups with the most seconds: total, share, count and mean."""
    total = sum(item["seconds"] for item in items) or 1
    groups = sorted(grouped(items, key).items(), key=lambda item: -sum(item[1]))[:top]
    rows = [(f"{sum(t):.1f}", f"{sum(t) / total:.1%}", len(t), f"{sum(t) / len(t):.2f}", group)
            for group, t in groups]
    table(rows, ("s", "share", "count", "mean", title))


def test_table(tests: list[dict]) -> None:
    """Print one row for each test."""
    rows = [(f"{t['seconds']:.2f}", "" if t["status"] == "pass" else t["status"], t["binary"],
             t["name"]) for t in tests]
    table(rows, ("s", "", "binary", "test"))


def report_tests(data: dict, options: argparse.Namespace) -> None:
    """Print the report of one test run."""
    tests = sorted(data["tests"], key=lambda test: -test["seconds"])
    total = sum(test["seconds"] for test in tests)
    failed = sum(test["status"] == "fail" for test in tests)
    run = data["run_seconds"]
    setting = data["settings"]
    print(f"\nTests: {len(tests)} ({failed} failed); test time {total:.1f} s; run {run:.1f} s; "
          f"command {data['wall_seconds']:.1f} s"
          + (f"; parallelism {total / run:.1f}" if run else ""))
    print(f"Profile {data['profile']}, threads {data['threads']}, {setting['cpus']} CPUs, "
          f"commit {setting['commit']}{' (dirty)' if setting['dirty'] else ''}")
    setup = ", ".join(f"{s['name']} {s['seconds']:.1f} s" for s in data.get("setup", []))
    if setup:
        print(f"Setup scripts (not in the tests): {setup}")
    if not tests:
        return
    print(f"\nSlowest {options.top} tests:")
    test_table(tests[: options.top])
    print("\nBy binary:")
    group_table(tests, lambda test: test["binary"], options.top, "binary")
    print("\nBy module (two levels):")
    group_table(tests, lambda t: f"{t['binary']} {module_of(t['name'])}", options.top, "module")
    short = [test["seconds"] for test in tests if test["seconds"] < SHORT_TEST]
    print(f"\nShort tests (< {SHORT_TEST} s, mostly the start of a process): {len(short)} of "
          f"{len(tests)} ({len(short) / len(tests):.0%}), {sum(short):.1f} s "
          f"({sum(short) / total if total else 0:.1%} of the test time)")

    excluded = data.get("tier_excluded")
    if excluded is None:
        print(f"\nHeavy tier: not checked. {data.get('tier_error', '')}")
        return
    excluded = set(excluded)
    tier = data["tier_profile"]
    slow = [t for t in tests if t["seconds"] >= options.threshold and key_of(t) not in excluded]
    fast = [t for t in tests if t["seconds"] < options.fast and key_of(t) in excluded]
    measured = sum(key_of(test) in excluded for test in tests)
    print(f"\nHeavy tier (the default-filter of the profile `{tier}`): {len(excluded)} of the "
          f"selected tests, {measured} of them measured here.")
    print(f" Run by `{tier}` and >= {options.threshold} s (add to the tier): {len(slow)}")
    if slow:
        test_table(slow)
    print(f" In the tier and < {options.fast} s (remove from the tier): {len(fast)}")
    if fast:
        test_table(fast)
    if excluded and not measured:
        print(" The run measured no test of the tier. Run a profile without the filter, such as "
              "`--profile ci`, to check the tier.")


def compare_tests(older: dict, newer: dict, options: argparse.Namespace) -> None:
    """Print the changes from an older test run."""
    print(f"\nCompared with {older['settings']['time']} (commit {older['settings']['commit']}):")
    keys = ("profile", "threads")
    compare_settings({**older["settings"], **{key: older[key] for key in keys}},
                     {**newer["settings"], **{key: newer[key] for key in keys}},
                     (*keys, "cpus", "host"))
    old_tests, new_tests = older["tests"], newer["tests"]
    compare_totals([
        ("tests", len(old_tests), len(new_tests)),
        ("test time (s)", sum(t["seconds"] for t in old_tests),
         sum(t["seconds"] for t in new_tests)),
        ("run (s)", older["run_seconds"], newer["run_seconds"]),
    ])
    binary = itemgetter("binary")
    compare_times("Binary", sums(old_tests, binary), sums(new_tests, binary), options)
    compare_times("Test", sums(old_tests, key_of), sums(new_tests, key_of), options)


def command_tests(arguments: list[str]) -> int:
    options, nextest = split_options(arguments, tests_parser())
    space = workspace(nextest)
    profile = (option_value(nextest, ("-P", "--profile")) or os.environ.get("NEXTEST_PROFILE")
               or "default")
    threads = (option_value(nextest, ("-j", "--test-threads"))
               or os.environ.get("NEXTEST_TEST_THREADS") or "profile")
    # A tool configuration adds the JUnit report, below the configuration of
    # the repository. nextest writes it to `<target>/nextest/<profile>/`.
    directory = space["target"] / "perf"
    directory.mkdir(parents=True, exist_ok=True)
    unique = f"{stamp()}-{os.getpid()}"
    name = f"perf-junit-{unique}.xml"
    config = directory / f"nextest-{unique}.toml"
    config.write_text("".join(f'[profile.{json.dumps(p)}.junit]\npath = "{name}"\n'
                              for p in sorted({"default", profile})), encoding="utf-8")
    command = ["cargo", "nextest", "run", "--tool-config-file", f"perf:{config.resolve()}",
               *nextest]
    print("perf:", " ".join(command), flush=True)
    start = time.perf_counter()
    try:
        code = subprocess.call(command)
    finally:
        config.unlink(missing_ok=True)
    wall = time.perf_counter() - start
    junit = space["target"] / "nextest" / profile / name
    if not junit.exists():
        print(f"perf: nextest wrote no JUnit report ({junit}); exit code {code}", file=sys.stderr)
        return code or 1
    run, tests, setup = read_junit(junit)
    junit.unlink()
    data = {
        "kind": "tests",
        "version": 1,
        "settings": settings(space["root"], ["cargo", "nextest", "run", *nextest]),
        "profile": profile,
        "threads": threads,
        "wall_seconds": wall,
        "run_seconds": run,
        "tests": tests,
        "setup": setup,
    }
    if not options.no_tier:
        excluded, error = heavy_tier(nextest, options.tier_profile)
        data["tier_profile"] = options.tier_profile
        data["tier_excluded"] = excluded
        if error:
            data["tier_error"] = error
    report_tests(data, options)
    if options.compare:
        compare_tests(load(options.compare, "tests"), data, options)
    print(f"\nData: {save(space['target'], 'tests', options.name, data)}")
    return code


# --- Build ---------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="perf.py build", allow_abbrev=False)
    common_options(parser)
    parser.add_argument("--touch", action="append", default=[], metavar="PATH",
                        help="a file to touch before the build (a rebuild after an edit)")
    return parser


def read_timings(path: Path) -> list[dict]:
    """Return the units of a `cargo build --timings` HTML report."""
    html = path.read_text(encoding="utf-8")
    marker = "const UNIT_DATA = "
    start = html.find(marker)
    if start < 0:
        fail(f"{path} holds no `{marker.strip()}`")
    data, _ = json.JSONDecoder().raw_decode(html, start + len(marker))
    units = []
    for unit in data:
        # Older cargo states the end of the metadata (`rmeta_time`); newer
        # cargo states the sections of the compilation (`frontend`, `codegen`).
        frontend = unit.get("rmeta_time")
        for name, section in unit.get("sections") or []:
            if name == "frontend":
                frontend = section["end"]
        units.append({
            "index": unit["i"],
            "label": f"{unit['name']} {unit['version']}{unit.get('target', '')}".rstrip(),
            "package": unit["name"],
            "mode": unit.get("mode", ""),
            "start": unit["start"],
            "seconds": unit["duration"],
            "frontend": frontend,
            "unlocks": unit.get("unlocked_units", unit.get("unblocked_units", [])),
            "unlocks_after_metadata": unit.get("unlocked_rmeta_units",
                                               unit.get("unblocked_rmeta_units", [])),
        })
    return units


def critical_path(units: list[dict]) -> list[tuple[dict, float]]:
    """Return the chain of units that ends last, each with its wait.

    Each unit waits for the last dependency that unlocked it: the end of a
    unit, or the end of the front end (the metadata) of a library. The wait
    is the time from that moment to the start of the unit: a free job slot.
    """
    if not units:
        return []
    by_index = {unit["index"]: unit for unit in units}
    ready: dict[int, tuple[int, float]] = {}
    for unit in units:
        for index in unit["unlocks"]:
            ready[index] = (unit["index"], unit["start"] + unit["seconds"])
        frontend = unit["frontend"] if unit["frontend"] is not None else unit["seconds"]
        for index in unit["unlocks_after_metadata"]:
            ready[index] = (unit["index"], unit["start"] + frontend)
    current = max(units, key=lambda unit: unit["start"] + unit["seconds"])
    chain = []
    while current["index"] in ready:
        unlocker, moment = ready[current["index"]]
        chain.append((current, max(0.0, current["start"] - moment)))
        current = by_index[unlocker]
    chain.append((current, 0.0))
    return chain[::-1]


def build_end(data: dict) -> float:
    """Return the wall time of the units of a build."""
    return max((unit["start"] + unit["seconds"] for unit in data["units"]), default=0)


def report_build(data: dict, options: argparse.Namespace) -> None:
    """Print the report of one build."""
    units = sorted(data["units"], key=lambda unit: -unit["seconds"])
    end = build_end(data)
    total = sum(unit["seconds"] for unit in units)
    setting = data["settings"]
    print(f"\nBuild: {len(units)} units compiled; wall {end:.1f} s; unit time {total:.1f} s"
          + (f"; parallelism {total / end:.1f}" if end else "")
          + f"; command {data['wall_seconds']:.1f} s")
    jobs = setting["environment"].get("CARGO_BUILD_JOBS", "default")
    print(f"{setting['cpus']} CPUs, jobs {jobs}, commit {setting['commit']}"
          f"{' (dirty)' if setting['dirty'] else ''}")
    if not units:
        print("Nothing was compiled: each unit was fresh. Touch a file (`--touch`) or give a new "
              "target directory.")
        return
    print(f"\nSlowest {options.top} units (front end: to the metadata; codegen: after it):")
    rows = []
    for unit in units[: options.top]:
        split = unit["frontend"] is not None
        rows.append((f"{unit['seconds']:.1f}", f"{unit['frontend']:.1f}" if split else "",
                     f"{unit['seconds'] - unit['frontend']:.1f}" if split else "", unit["label"]))
    table(rows, ("s", "front end", "codegen", "unit"))
    split = [unit for unit in units if unit["frontend"] is not None]
    split_time = sum(unit["seconds"] for unit in split)
    codegen = sum(unit["seconds"] - unit["frontend"] for unit in split)
    other = total - split_time
    print(f"\nCode generation: {codegen:.1f} of the {split_time:.1f} s of the {len(split)} "
          f"libraries ({codegen / split_time if split_time else 0:.0%}). The other "
          f"{len(units) - len(split)} units (test binaries, binaries, build scripts) take "
          f"{other:.1f} s ({other / total:.0%} of the unit time). cargo does not split their "
          "time: it includes code generation and the link.")
    print("\nBy package:")
    group_table(units, lambda unit: unit["package"], options.top, "package")
    chain = critical_path(units)
    waited = sum(wait for _, wait in chain)
    work = sum(unit["seconds"] for unit, _ in chain)
    print("\nCritical path (each unit waits for the one above; `wait`: from ready to start):")
    table([(f"{unit['start']:.1f}", f"{wait:.1f}", f"{unit['seconds']:.1f}", unit["label"])
           for unit, wait in chain], ("start", "wait", "s", "unit"))
    print(f" The path computes for {work:.1f} s and waits for free jobs for {waited:.1f} s. "
          + ("The jobs, not the dependencies, limit the build there." if waited > work else
             "The dependencies limit the build: make a unit of the path faster or split it."))


def compare_build(older: dict, newer: dict, options: argparse.Namespace) -> None:
    """Print the changes from an older build."""
    print(f"\nCompared with {older['settings']['time']} (commit {older['settings']['commit']}):")
    compare_settings({**older["settings"], "arguments": older["arguments"]},
                     {**newer["settings"], "arguments": newer["arguments"]},
                     ("arguments", "cpus", "host"))
    compare_settings(older["settings"]["environment"], newer["settings"]["environment"],
                     ("CARGO_BUILD_JOBS",))
    old_units, new_units = older["units"], newer["units"]
    compare_totals([
        ("units", len(old_units), len(new_units)),
        ("wall (s)", build_end(older), build_end(newer)),
        ("unit time (s)", sum(u["seconds"] for u in old_units),
         sum(u["seconds"] for u in new_units)),
    ])
    for title, key in (("Package", "package"), ("Unit", "label")):
        compare_times(title, sums(old_units, itemgetter(key)), sums(new_units, itemgetter(key)),
                      options)


def command_build(arguments: list[str]) -> int:
    options, cargo = split_options(arguments, build_parser())
    cargo = cargo or ["--workspace", "--tests", "--profile", "test"]
    space = workspace(cargo)
    for path in options.touch:
        os.utime(path)
    command = ["cargo", "build", "--timings", *cargo]
    print("perf:", " ".join(command), flush=True)
    begin = time.time()
    start = time.perf_counter()
    code = subprocess.call(command)
    wall = time.perf_counter() - start
    reports = [path for path in (space["target"] / "cargo-timings").glob("cargo-timing-*.html")
               if path.stat().st_mtime >= begin - 1]
    if not reports:
        print("perf: cargo wrote no timing report", file=sys.stderr)
        return code or 1
    report = max(reports, key=lambda path: path.stat().st_mtime)
    data = {
        "kind": "build",
        "version": 1,
        "settings": settings(space["root"], command),
        "arguments": cargo,
        "touched": options.touch,
        "report": str(report),
        "wall_seconds": wall,
        "units": read_timings(report),
    }
    report_build(data, options)
    if options.compare:
        compare_build(load(options.compare, "build"), data, options)
    print(f"\nHTML report: {report}")
    print(f"Data: {save(space['target'], 'build', options.name, data)}")
    return code


# --- Run -----------------------------------------------------------------


def workload_options(parser: argparse.ArgumentParser) -> None:
    """Add the options that select the command of a workload."""
    parser.add_argument("--test-binary", metavar="BINARY_ID",
                        help="run this nextest test binary; the command is its arguments")
    parser.add_argument("--cargo-profile", help="the cargo profile of the test binary")
    parser.add_argument("--env", action="append", default=[], metavar="NAME=VALUE",
                        help="an environment variable of the command")


def run_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="perf.py run", allow_abbrev=False)
    common_options(parser)
    workload_options(parser)
    parser.add_argument("--repeat", type=int, default=1, help="run the command this many times")
    parser.add_argument("--sample", action="store_true", help="record one run with samply")
    parser.add_argument("--rate", type=int, help="the samples per second of samply")
    return parser


def workload(options: argparse.Namespace, command: list[str]) -> tuple[dict, list[str], Path,
                                                                       dict[str, str], str]:
    """Return the workspace, the command, its directory, its environment and its name."""
    if not command and not options.test_binary:
        fail("give the command after `--`")
    space = workspace([])
    directory = Path.cwd()
    environment = dict(os.environ)
    for assignment in options.env:
        key, _, value = assignment.partition("=")
        environment[key] = value
    if options.test_binary:
        path, directory = test_binary(space, options.test_binary, options.cargo_profile)
        command = [path, *command]
    return space, command, directory, environment, options.name or Path(command[0]).stem


def test_binary(space: dict, binary: str, profile: str | None) -> tuple[str, Path]:
    """Return the path of a test binary and the directory that nextest runs it in."""
    command = ["cargo", "nextest", "list", "--list-type", "binaries-only", "--message-format",
               "json", "-p", binary.split("::")[0], "-E", f"binary_id(={binary})"]
    if profile:
        command += ["--cargo-profile", profile]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        fail(f"`{' '.join(command)}` failed:\n{result.stderr}")
    for entry in json.loads(result.stdout)["rust-binaries"].values():
        if entry["binary-id"] == binary:
            package = space["packages"].get(entry["package-id"])
            directory = Path(package["manifest_path"]).parent if package else space["root"]
            return entry["binary-path"], directory
    fail(f"nextest lists no test binary `{binary}`")
    raise AssertionError


def describe_run(result: dict) -> str:
    """Return one line for one run of a command."""
    parts = [f"wall {result['wall']:.2f} s"]
    if result.get("user") is not None:
        cpu = result["user"] + result["system"]
        parts.append(f"CPU {cpu:.2f} s (user {result['user']:.2f}, system {result['system']:.2f})")
    if result.get("peak_bytes"):
        parts.append(f"peak memory {result['peak_bytes'] / 2**20:.0f} MiB")
    if result["code"]:
        parts.append(f"exit code {result['code']}")
    return ", ".join(parts)


def report_run(data: dict, options: argparse.Namespace) -> None:
    """Print the report of the runs of one command."""
    print(f"\nCommand: {' '.join(data['command'])}")
    for index, result in enumerate(data["runs"]):
        print(f" run {index + 1}: {describe_run(result)}")
    walls = [result["wall"] for result in data["runs"]]
    if len(walls) > 1:
        print(f" wall: min {min(walls):.2f} s, median {statistics.median(walls):.2f} s, "
              f"max {max(walls):.2f} s")
    if data.get("profile"):
        print(f"\nProfile: {data['profile']} (the times above include samply)")
        print(f"Open it: samply load {data['profile']}")
    if data.get("heap"):
        perf_process.report(data["heap"], options.top)


def run_times(data: dict) -> dict[str, float]:
    """Return the median wall time and CPU time of the runs."""
    result = {"wall (median)": statistics.median(run["wall"] for run in data["runs"])}
    cpu = [run["user"] + run["system"] for run in data["runs"] if run.get("user") is not None]
    if cpu:
        result["CPU (median)"] = statistics.median(cpu)
    return result


def compare_run(older: dict, newer: dict, options: argparse.Namespace) -> None:
    """Print the changes from older runs of the command."""
    print(f"\nCompared with {older['settings']['time']} (commit {older['settings']['commit']}):")
    compare_settings(older, newer, ("command",))
    compare_settings(older["settings"], newer["settings"], ("cpus", "host"))
    before, after = run_times(older), run_times(newer)
    rows = [(key, before[key], after[key]) for key in before if key in after]
    old_heap, new_heap = older.get("heap"), newer.get("heap")
    if old_heap and new_heap:
        kinds = sorted(old_heap["kinds"].keys() | new_heap["kinds"].keys())
        rows += [(f"heap {kind} (CPU s)", old_heap["kinds"].get(kind, 0.0),
                  new_heap["kinds"].get(kind, 0.0)) for kind in kinds]
    compare_totals(rows)
    if old_heap and new_heap:
        owners = [{key: sum(split.values()) for key, split in heap["owners"].items()}
                  for heap in (old_heap, new_heap)]
        compare_times("Heap owner", owners[0], owners[1], options)


def command_run(arguments: list[str]) -> int:
    options, command = split_options(arguments, run_parser())
    space, command, directory, environment, name = workload(options, command)
    data = {
        "kind": "run",
        "version": 1,
        "settings": settings(space["root"], command),
        "command": command,
        "directory": str(directory),
        "runs": [],
    }
    if options.sample:
        samply = shutil.which("samply")
        if samply is None:
            fail("samply is not installed (`cargo install --locked samply`)")
        output = space["target"] / "perf" / f"{name}-{stamp()}.json.gz"
        output.parent.mkdir(parents=True, exist_ok=True)
        # The sidecar of symbols lets `perf_process.analyze` name the frames.
        recorder = [samply, "record", "--save-only", "--unstable-presymbolicate", "-o", str(output)]
        if options.rate:
            recorder += ["--rate", str(options.rate)]
        print("perf:", " ".join([*recorder, "--", *command]), flush=True)
        data["runs"].append(perf_process.measure([*recorder, "--", *command], directory,
                                                 environment))
        data["profile"] = str(output)
        if output.exists():
            data["heap"] = perf_process.trim(perf_process.analyze(output), 200)
    else:
        for _ in range(max(1, options.repeat)):
            data["runs"].append(perf_process.measure(command, directory, environment))
    report_run(data, options)
    if options.compare:
        compare_run(load(options.compare, "run"), data, options)
    print(f"\nData: {save(space['target'], 'run', name, data)}")
    return data["runs"][-1]["code"]


# --- Allocations ---------------------------------------------------------


def command_alloc(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="perf.py alloc", allow_abbrev=False)
    common_options(parser)
    workload_options(parser)
    parser.add_argument("--stacks", type=int, default=500,
                        help="the stacks with the most allocations to read; 0 counts only")
    options, command = split_options(arguments, parser)
    space, command, directory, environment, name = workload(options, command)
    trace = space["target"] / "perf" / f"alloc-{name}-{stamp()}"
    trace.parent.mkdir(parents=True, exist_ok=True)
    print("perf: tracing the allocations of", " ".join(command), flush=True)
    counts = perf_process.count(command, directory, environment, trace, options.stacks)
    data = {"kind": "alloc", "version": 1, "settings": settings(space["root"], command),
            "command": command, "directory": str(directory), **counts}
    report_alloc(data, options)
    if options.compare:
        compare_alloc(load(options.compare, "alloc"), data, options)
    print(f"\nData: {save(space['target'], 'alloc', name, data)}")
    return 0


def report_alloc(data: dict, options: argparse.Namespace) -> None:
    print(f"\nCommand: {' '.join(data['command'])}")
    perf_process.report_counts(data, options.top)


def compare_alloc(older: dict, newer: dict, options: argparse.Namespace) -> None:
    print(f"\nCompared with {older['settings']['time']} (commit {older['settings']['commit']}):")
    compare_settings(older, newer, ("command",))
    perf_process.compare_counts(older, newer, options.top)


# --- Heap and show -------------------------------------------------------


def command_heap(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="perf.py heap", allow_abbrev=False)
    parser.add_argument("profile", help="a profile of samply (`.json.gz`)")
    parser.add_argument("--top", type=int, default=25, help="the number of rows of each list")
    options = parser.parse_args(arguments)
    perf_process.report(perf_process.analyze(Path(options.profile)), options.top)
    return 0


def command_show(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="perf.py show", allow_abbrev=False)
    common_options(parser)
    parser.add_argument("file")
    parser.add_argument("--threshold", type=float, default=HEAVY_THRESHOLD)
    parser.add_argument("--fast", type=float, default=FAST_THRESHOLD)
    options = parser.parse_args(arguments)
    data = json.loads(Path(options.file).read_text(encoding="utf-8"))
    kinds = {"tests": (report_tests, compare_tests), "build": (report_build, compare_build),
             "run": (report_run, compare_run), "alloc": (report_alloc, compare_alloc)}
    if data.get("kind") not in kinds:
        fail(f"{options.file} is not a file of this script")
    report, compare = kinds[data["kind"]]
    report(data, options)
    if options.compare:
        compare(load(options.compare, data["kind"]), data, options)
    return 0


def main(arguments: list[str]) -> int:
    commands = {"tests": command_tests, "build": command_build, "run": command_run,
                "heap": command_heap, "alloc": command_alloc, "show": command_show}
    if not arguments or arguments[0] not in commands:
        print(__doc__)
        return 0 if arguments[:1] in (["-h"], ["--help"]) else 2
    return commands[arguments[0]](arguments[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
