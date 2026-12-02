"""Run one cargo command without making the machine lag while it runs.

The pre-push hooks (`prek.toml`) and `mise run lint` run Clippy over the whole
workspace. By default cargo starts one compiler for each logical processor,
and the compilers compete with the editor and every other program for each
processor and for memory, so the desktop stutters until the check ends. This
script runs cargo on half of the logical processors, and it tells the
operating system to give the processors to interactive programs first (a
priority below normal; rustc and the linker take it too). On an idle machine
the check takes somewhat longer than with every processor. When the caller
sets `CARGO_BUILD_JOBS`, that value wins.

Usage: `python scripts/lint_cargo.py <cargo arguments>`, for example
`python scripts/lint_cargo.py clippy --workspace --all-targets -- -D warnings`.
The exit code is the exit code of cargo.

Each napbat repository holds a copy of this file in `scripts/`. Keep the
copies identical.
"""

from __future__ import annotations

import os
import subprocess
import sys

# The amount that a Unix process adds to its nice value: interactive programs
# come first, and the check still gets the processors that they leave free.
NICE_INCREMENT = 10


def jobs() -> str:
    """Return the number of jobs: half of the logical processors, at least one."""
    return str(max(1, (os.cpu_count() or 2) // 2))


def main(arguments: list[str]) -> int:
    """Run cargo with `arguments`, and return its exit code."""
    environment = dict(os.environ)
    environment.setdefault("CARGO_BUILD_JOBS", jobs())
    command = ["cargo", *arguments]
    if sys.platform == "win32":
        return subprocess.call(
            command, env=environment, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS
        )
    return subprocess.call(
        command, env=environment, preexec_fn=lambda: os.nice(NICE_INCREMENT)
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
