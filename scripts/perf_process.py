"""Measure one process: its resources, its allocations, and their CPU time.

`measure` gives the wall time, the CPU time and the peak memory of a command
with its child processes (a job object on Windows, `getrusage` elsewhere).
The two heap measurements use the allocator that the program uses (the
system heap for a test binary):

- `count`: the number of allocations and their bytes, by call stack
  (`perf.py alloc`). On Windows the heap tracing of ETW records each
  allocation (`xperf -heap`, administrator rights) and `xperf -a heap`
  aggregates the stacks with the program database of the binary. On Linux
  the tool of valgrind `dhat` does the same. macOS has no command-line
  tool for it; use Instruments (`xctrace record --template Allocations`).
- `analyze`: the CPU time in the allocator in a profile of samply
  (`perf.py run --sample`, `perf.py heap`). It reads the profile
  (`.json.gz`) and the symbols that samply wrote beside it
  (`.json.syms.json`, from `--unstable-presymbolicate`), and gives the CPU
  time in allocate, free and reallocate, the CPU time in page faults (the
  first touch of fresh memory), and the functions that cause that time.
  samply 0.13 on Windows does not read the program database of a Rust
  binary, so it names only the exported functions there.

- A sample is heap work when a frame of its stack is a function of an
  allocator: the heap of Windows (`RtlAllocateHeap`, `RtlFreeHeap` and the
  internal `Rtlp...Heap...` functions of ntdll), the C runtime (`malloc`,
  `free`), the Rust glue (`__rust_alloc`, `__rdl_alloc`), mimalloc (`mi_`),
  jemalloc (`je_`), glibc (`_int_malloc`) and the zones of macOS.
- The owner of an allocation or a sample is the first function toward the
  root, after the allocator frames, that is not of the standard library or
  of a generic container (`alloc::`, `core::`, `std::`, `hashbrown::`, ...).
  `Vec::push` is not an owner; the function that pushes is.
- The weight of a sample is its CPU time (`threadCPUDelta`). A profile
  without CPU times counts each sample once.

The module uses the Python standard library only. Each napbat repository
that holds `perf.py` holds a copy of this file beside it. Keep the copies
identical.
"""

from __future__ import annotations

import bisect
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

# The functions of an allocator. A name matches when the pattern matches it
# from its start to its end.
ALLOCATOR = re.compile(
    r"Rtlp?\w*(?:Heap|Lfh|LowFrag|FreeBlock)\w*|RtlpHp\w+|Heap(?:Alloc|Free|ReAlloc|Size)"
    r"|_?(?:malloc|calloc|realloc|free)(?:_base|_dbg|_impl)?|_?aligned_(?:malloc|free)\w*"
    r"|_?mi_\w+|__rust_\w*(?:alloc|realloc)\w*|__rdl_\w+|__rg_\w+|_int_(?:malloc|free|realloc)"
    r"|malloc_consolidate|cfree|tcache_\w+|je_\w+|_?malloc_zone_\w+|szone_\w+|nanov2_\w+"
    r"|tiny_\w+|small_\w+|operator (?:new|delete)\S*"
)
# The kernel functions of a page fault.
PAGE_FAULT = re.compile(
    r"KiPageFault|MmAccessFault|MiResolveDemandZeroFault|asm_exc_page_fault|exc_page_fault"
    r"|handle_mm_fault|do_user_addr_fault|vm_fault\w*"
)
# The first segments of the functions that do not own an allocation: the
# standard library, the generic containers and the allocators.
GLUE = (
    "alloc::", "core::", "std::", "hashbrown::", "smallvec::", "indexmap::", "thin_vec::",
    "arrayvec::", "bumpalo::", "mimalloc::", "libmimalloc_sys::", "__rust", "__rdl", "__rg_",
    "memcpy", "memmove", "memset", "RtlCopyMemory", "RtlMoveMemory", "RtlFillMemory",
)
HASH = re.compile(r"::h[0-9a-f]{16}$")
# A Rust symbol of the v0 mangling whose first crate is the standard library
# or a container (`_RNvMs8_NtCs6USBHBw88HH_5alloc7raw_vec...`).
MANGLED_GLUE = re.compile(r"_R\w*?Cs\w+?_(?:5alloc|4core|3std|9hashbrown|8smallvec)")


def short(name: str) -> str:
    """Return a function name without its generic arguments and its hash."""
    name = HASH.sub("", name)
    result = []
    depth = 0
    for index, char in enumerate(name):
        after_name = index and (name[index - 1].isalnum() or name[index - 1] in "_>")
        if char == "<" and (depth or after_name):
            depth += 1
        elif char == ">" and depth:
            depth -= 1
        elif not depth:
            result.append(char)
    text = "".join(result)
    return text if len(text) <= 140 else text[:137] + "..."


def is_glue(name: str) -> bool:
    """Return whether a function does not own the allocations that it makes.

    A name can carry its image (`image.exe!function`), as xperf writes it.
    """
    name = name.rpartition("!")[2].lstrip("<")
    return (name.startswith(GLUE) or name == "?" or ALLOCATOR.fullmatch(name) is not None
            or MANGLED_GLUE.match(name) is not None)


def symbol_tables(path: Path) -> dict[tuple[str, str], tuple[list[int], list[int], list[str]]]:
    """Return the symbols of each library of the sidecar file of samply."""
    sidecar = path.with_name(path.name.removesuffix(".gz") + ".syms.json")
    if not sidecar.exists():
        return {}
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    strings = data["string_table"]
    tables = {}
    for entry in data["data"]:
        rows = sorted(entry["symbol_table"], key=lambda row: row["rva"])
        key = (entry["debug_name"].lower(), (entry.get("code_id") or "").upper())
        tables[key] = (
            [row["rva"] for row in rows],
            [row.get("size") or 0 for row in rows],
            [strings[row["symbol"]] for row in rows],
        )
    return tables


def load(path: Path) -> tuple[dict, list]:
    """Return a profile of samply and the symbol table of each of its libraries."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        profile = json.load(file)
    tables = symbol_tables(path)
    libraries = []
    for library in profile.get("libs", []):
        key = ((library.get("debugName") or "").lower(), (library.get("codeId") or "").upper())
        libraries.append((library.get("name", "?"), tables.get(key)))
    return profile, libraries


def frame_names(thread: dict, libraries: list) -> list[tuple[str, bool]]:
    """Return the name of each frame of a thread, and whether it is kernel code."""
    strings = thread["stringArray"]
    frames, functions = thread["frameTable"], thread["funcTable"]
    resources = thread["resourceTable"]
    names = []
    for index in range(frames["length"]):
        function = frames["func"][index]
        name = strings[functions["name"][function]]
        resource = functions["resource"][function]
        library = resources["lib"][resource] if resource is not None and resource >= 0 else None
        library_name, table = libraries[library] if library is not None else ("", None)
        address = frames["address"][index]
        if table is not None and address is not None and address >= 0:
            rvas, sizes, symbols = table
            found = bisect.bisect_right(rvas, address) - 1
            if found >= 0 and (not sizes[found] or address < rvas[found] + sizes[found]):
                name = symbols[found]
            elif name.startswith("0x"):
                name = f"{library_name}+{name}"
        elif name.startswith("0x"):
            name = f"{library_name}+{name}"
        kernel = library_name.lower().endswith((".sys", "ntoskrnl.exe")) or "kernel" in library_name
        names.append((name, kernel))
    return names


def classify(names: list[tuple[str, bool]]) -> tuple[str, str] | None:
    """Return the kind of heap work of a stack (leaf first) and its owner chain, or None."""
    allocator = [i for i, (name, _) in enumerate(names) if ALLOCATOR.fullmatch(name)]
    if allocator:
        outer = allocator[-1]
        entry = names[outer][0].lower()
        kind = "reallocate" if "realloc" in entry else (
            "free" if re.search("free|dealloc|delete", entry) else "allocate")
    else:
        faults = [i for i, (name, _) in enumerate(names) if PAGE_FAULT.fullmatch(name)]
        if not faults:
            return None
        outer = faults[-1]
        kind = "page fault"
    chain = []
    for name, kernel in names[outer + 1 :]:
        if chain or not (kernel or is_glue(name)):
            chain.append(short(name))
            if len(chain) == 3:
                break
    return kind, " <- ".join(chain) or "(no owner)"


def analyze(path: Path) -> dict:
    """Return the heap work of a profile of samply."""
    profile, libraries = load(path)
    kinds: dict[str, float] = defaultdict(float)
    owners: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    chains: dict[str, float] = defaultdict(float)
    total = 0.0
    symbolized = any(table is not None for _, table in libraries)
    for thread in profile["threads"]:
        samples = thread["samples"]
        if not samples["length"]:
            continue
        cpu = samples.get("threadCPUDelta")
        weights = cpu if cpu and any(cpu) else samples.get("weight") or [1] * samples["length"]
        names = None
        stacks = thread["stackTable"]
        memo: dict[int, tuple[str, str] | None] = {}
        for stack, weight in zip(samples["stack"], weights, strict=True):
            if stack is None or not weight:
                continue
            total += weight
            if stack not in memo:
                if names is None:
                    names = frame_names(thread, libraries)
                walk, index = [], stack
                while index is not None:
                    walk.append(names[stacks["frame"][index]])
                    index = stacks["prefix"][index]
                memo[stack] = classify(walk)
            found = memo[stack]
            if found is None:
                continue
            kind, chain = found
            kinds[kind] += weight
            owners[chain.split(" <- ")[0]][kind] += weight
            chains[chain] += weight
    unit = 1e-6 if any(t["samples"].get("threadCPUDelta") for t in profile["threads"]) else (
        profile["meta"].get("interval", 1.0) / 1000)
    scale = lambda table: {key: value * unit for key, value in table.items()}  # noqa: E731
    return {
        "profile": str(path),
        "symbols": symbolized,
        "cpu_seconds": total * unit,
        "kinds": scale(kinds),
        "owners": {owner: scale(split) for owner, split in owners.items()},
        "chains": scale(chains),
    }


def report(heap: dict, top: int) -> None:
    """Print the heap work of a profile."""
    total = heap["cpu_seconds"] or 1.0
    heap_time = sum(heap["kinds"].values())
    print(f"\nHeap work in {heap['profile']}: {heap_time:.2f} of {heap['cpu_seconds']:.2f} CPU s "
          f"({heap_time / total:.1%})")
    if not heap["symbols"]:
        print(" warning: no symbol file beside the profile; the names are addresses.")
    for kind in ("allocate", "free", "reallocate", "page fault"):
        seconds = heap["kinds"].get(kind, 0.0)
        print(f"  {kind:<11} {seconds:8.2f} s  {seconds / total:6.1%}")
    owners = sorted(heap["owners"].items(), key=lambda item: -sum(item[1].values()))[:top]
    if owners:
        print(f"\nTop {top} owners (the first function outside the allocator, the standard "
              "library and the containers):")
        print(f"  {'s':>7}  {'share':>6}  {'alloc':>6}  {'free':>6}  {'fault':>6}  owner")
        for owner, split in owners:
            seconds = sum(split.values())
            print(f"  {seconds:7.2f}  {seconds / total:6.1%}  {split.get('allocate', 0):6.2f}  "
                  f"{split.get('free', 0) + split.get('reallocate', 0):6.2f}  "
                  f"{split.get('page fault', 0):6.2f}  {owner}")
    chains = sorted(heap["chains"].items(), key=lambda item: -item[1])[:top]
    if chains:
        print(f"\nTop {top} call chains (owner <- caller <- caller):")
        for chain, seconds in chains:
            print(f"  {seconds:7.2f}  {seconds / total:6.1%}  {chain}")


def trim(heap: dict, rows: int) -> dict:
    """Return the heap work with the `rows` largest owners and call chains only."""
    owners = sorted(heap["owners"].items(), key=lambda item: -sum(item[1].values()))[:rows]
    chains = sorted(heap["chains"].items(), key=lambda item: -item[1])[:rows]
    return {**heap, "owners": dict(owners), "chains": dict(chains)}


# --- Allocation counts ---------------------------------------------------


def owner_chain(frames: list[str]) -> tuple[str, str]:
    """Return the owner of a stack (leaf first) and the owner with two callers."""
    chain = []
    for frame in frames:
        if chain or not is_glue(frame):
            chain.append(short(frame.rpartition("!")[2]))
            if len(chain) == 3:
                break
    return (chain[0] if chain else "(no owner)"), " <- ".join(chain) or "(no owner)"


def aggregate(stacks: list[dict]) -> dict:
    """Return the allocations of the stacks by owner and by owner chain."""
    owners: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    chains: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for stack in stacks:
        owner, chain = owner_chain(stack["frames"])
        for table, key in ((owners, owner), (chains, chain)):
            table[key][0] += stack["count"]
            table[key][1] += stack["bytes"]
    return {"owners": dict(owners), "chains": dict(chains)}


def parse_xperf(text: str) -> tuple[dict, list[dict]]:
    """Return the totals and the stacks of the output of `xperf -a heap`.

    With `-stacks`, the output holds a block `GLOBAL ALLOCATIONS`, a block
    `TOP N` with the sum of the stacks below it, and then each stack: its
    frames (leaf first, as `image!function`) and then its counts. With
    `-totals`, it holds a table of each heap and a row `TOTAL` for each
    process: `Alloc#, Alloc KB, Out#, Out KB, Realloc#, ...`.
    """
    totals = {"count": 0, "bytes": 0, "reallocations": 0}
    stacks: list[dict] = []
    frames: list[str] = []
    block = None
    for line in text.splitlines():
        line = line.strip()
        if line.endswith(", TOTAL"):
            fields = [field.strip() for field in line.split(",")]
            totals["count"] += int(fields[0])
            totals["bytes"] += int(float(fields[1]) * 1024)
            totals["reallocations"] += int(fields[4])
        elif line.startswith("GLOBAL ALLOCATIONS"):
            block = "global"
        elif line.startswith("TOP "):
            block = "top"
        elif line.startswith("Alloc ") and ":" in line:
            count, kilobytes = (part.strip() for part in line.split(":", 1)[1].split(","))
            record = {"count": int(count), "bytes": int(float(kilobytes.split()[0]) * 1024)}
            if block == "global":
                totals["count"] += record["count"]
                totals["bytes"] += record["bytes"]
            elif frames:
                stacks.append({**record, "reallocations": 0, "frames": frames})
            frames = []
        elif line.startswith("Realloc ") and ":" in line:
            count = int(line.split(":", 1)[1].strip())
            if block == "global":
                totals["reallocations"] += count
                block = None
            elif stacks and block == "stacks":
                stacks[-1]["reallocations"] = count
        elif "!" in line and not line.startswith("-"):
            frames.append(line)
            block = "stacks"
    return totals, stacks


def count_windows(command: list[str], directory: Path, environment: dict, trace: Path,
                  stacks: int) -> dict:
    """Count the allocations of a command with the heap tracing of ETW (xperf)."""
    xperf = shutil.which("xperf")
    if xperf is None:
        sys.exit("perf: xperf is not installed (Windows Performance Toolkit of the Windows SDK)")
    session = f"perfheap{os.getpid()}"
    kernel, heap, merged = (trace.with_suffix(f".{part}.etl") for part in ("kernel", "heap", "all"))

    def call(arguments: list[str], **options) -> None:
        result = subprocess.run([xperf, *arguments], capture_output=True, text=True, **options)
        if result.returncode != 0:
            sys.exit(f"perf: `xperf {' '.join(arguments[:2])}` failed (administrator rights "
                     f"needed):\n{result.stdout}{result.stderr}")

    # The kernel session records the loads of the images, which name the frames.
    call(["-on", "PROC_THREAD+LOADER", "-f", str(kernel)])
    start = [*("-start", session, "-heap", "-PidNewProcess", subprocess.list2cmdline(command)),
             "-WaitForNewProcess", "-f", str(heap), "-BufferSize", "1024", "-MinBuffers", "128",
             "-MaxBuffers", "1024"]
    if stacks:
        start += ["-stackwalk", "HeapAlloc+HeapRealloc"]
    begin = time.perf_counter()
    try:
        subprocess.run([xperf, *start], cwd=directory, env=environment)
    finally:
        wall = time.perf_counter() - begin
        call(["-stop", session, "-stop", "-d", str(merged)])
    # The program database of a binary is beside it; xperf reads it through the
    # symbol path.
    symbols = os.pathsep.join(filter(None, (str(Path(command[0]).resolve().parent),
                                            os.environ.get("_NT_SYMBOL_PATH"))))
    report = trace.with_suffix(".txt")
    action = ["-stacks", "stc", "-top", str(stacks)] if stacks else ["-totals"]
    names = ["-symbols"] if stacks else []
    call(["-i", str(merged), *names, "-quiet", "-tle", "-o", str(report), "-a", "heap", *action],
         env={**os.environ, "_NT_SYMBOL_PATH": symbols})
    totals, found = parse_xperf(report.read_text(encoding="utf-8", errors="replace"))
    for path in (kernel, heap, merged, report):
        path.unlink(missing_ok=True)
    return {"wall": wall, "totals": totals, "stacks": found if stacks else []}


def count_dhat(command: list[str], directory: Path, environment: dict, trace: Path,
               stacks: int) -> dict:
    """Count the allocations of a command with valgrind's dhat (Linux)."""
    valgrind = shutil.which("valgrind")
    if valgrind is None:
        sys.exit("perf: valgrind is not installed; it counts the allocations on Linux")
    output = trace.with_suffix(".dhat.json")
    begin = time.perf_counter()
    subprocess.run([valgrind, "--tool=dhat", f"--dhat-out-file={output}", *command],
                   cwd=directory, env=environment)
    wall = time.perf_counter() - begin
    data = json.loads(output.read_text(encoding="utf-8"))
    output.unlink()
    table = data["ftbl"]

    def function(frame: str) -> str:
        # `0x4C2A1B3: name (in /path)` or `0x4C2A1B3: name (file.rs:12:5)`.
        return frame.split(": ", 1)[-1].rsplit(" (", 1)[0]

    found = [{"count": point["tbk"], "bytes": point["tb"], "reallocations": 0,
              "frames": [function(table[index]) for index in point["fs"]]}
             for point in data["pps"]]
    found.sort(key=lambda stack: -stack["count"])
    totals = {"count": sum(s["count"] for s in found), "bytes": sum(s["bytes"] for s in found),
              "reallocations": 0}
    return {"wall": wall, "totals": totals, "stacks": found[:stacks]}


def count(command: list[str], directory: Path, environment: dict, trace: Path,
          stacks: int) -> dict:
    """Count the allocations of a command and aggregate them by owner."""
    if sys.platform == "win32":
        result = count_windows(command, directory, environment, trace, stacks)
    elif sys.platform.startswith("linux"):
        result = count_dhat(command, directory, environment, trace, stacks)
    else:
        sys.exit("perf: no command-line allocation tracer on this host; on macOS use "
                 "`xctrace record --template Allocations --launch -- <command>`")
    return {**result, **aggregate(result["stacks"])}


def report_counts(counts: dict, top: int) -> None:
    """Print the allocations of a command."""
    totals = counts["totals"]
    print(f"\nAllocations: {totals['count']:,} ({totals['bytes'] / 2**20:,.1f} MiB), "
          f"reallocations {totals['reallocations']:,}; traced run {counts['wall']:.2f} s")
    if not counts["stacks"]:
        return
    shown = sum(stack["count"] for stack in counts["stacks"])
    print(f"The {len(counts['stacks'])} stacks with the most allocations hold {shown:,} "
          f"({shown / max(totals['count'], 1):.0%}).")
    for title, table in (("owners", counts["owners"]), ("call chains", counts["chains"])):
        print(f"\nTop {top} {title} by allocations:")
        print(f"  {'count':>11}  {'share':>6}  {'MiB':>8}  {title[:-1]}")
        for key, (number, size) in sorted(table.items(), key=lambda item: -item[1][0])[:top]:
            print(f"  {number:11,}  {number / max(totals['count'], 1):6.1%}  "
                  f"{size / 2**20:8.1f}  {key}")


def compare_counts(older: dict, newer: dict, top: int) -> None:
    """Print the change of the allocations from an older measurement."""
    before, after = older["totals"], newer["totals"]
    for key in ("count", "bytes", "reallocations"):
        change = f"{after[key] / before[key] - 1:+.1%}" if before[key] else ""
        print(f"  {key:<13} {before[key]:>15,} {after[key]:>15,}  {change}")
    if not (older["stacks"] and newer["stacks"]):
        return
    keys = older["owners"].keys() | newer["owners"].keys()
    deltas = sorted(((newer["owners"].get(key, [0, 0])[0] - older["owners"].get(key, [0, 0])[0],
                      key) for key in keys), key=lambda item: -abs(item[0]))
    deltas = [(delta, key) for delta, key in deltas if delta][:top]
    if deltas:
        print(f"\nOwners with the largest change of allocations (top {top}):")
        for delta, key in deltas:
            print(f"  {older['owners'].get(key, [0, 0])[0]:>11,} -> "
                  f"{newer['owners'].get(key, [0, 0])[0]:>11,}  {delta:+,}  {key}")


# --- Resources of a process ----------------------------------------------


def measure(command: list[str], directory: Path, environment: dict[str, str]) -> dict:
    """Run a command and return its exit code, wall time, CPU time and peak memory."""
    start = time.perf_counter()
    if os.name == "nt":
        job = WindowsJob()
        process = subprocess.Popen(command, cwd=directory, env=environment)
        job.assign(process)
        code = process.wait()
        return {"code": code, "wall": time.perf_counter() - start, **job.usage()}
    import resource

    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    code = subprocess.call(command, cwd=directory, env=environment)
    wall = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "code": code,
        "wall": wall,
        "user": after.ru_utime - before.ru_utime,
        "system": after.ru_stime - before.ru_stime,
        # The largest resident set of a child of this script so far.
        "peak_bytes": after.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
    }


class WindowsJob:
    """A job object that adds up the CPU time and the memory of a process and its children."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self.ctypes = ctypes
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        self.kernel32.QueryInformationJobObject.argtypes = (
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p)
        self.kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.handle = self.kernel32.CreateJobObjectW(None, None)
        self.assigned = False

    def assign(self, process: subprocess.Popen) -> None:
        """Add the process to the job. Its children from now on join the job too."""
        self.assigned = bool(self.handle) and bool(
            self.kernel32.AssignProcessToJobObject(self.handle, int(process._handle)))

    def usage(self) -> dict:
        """Return the CPU time of the job and the peak memory of its largest process."""
        if not self.assigned:
            return {"user": None, "system": None, "peak_bytes": None}
        ctypes = self.ctypes
        integer, size, dword = ctypes.c_int64, ctypes.c_size_t, ctypes.c_uint32

        class Accounting(ctypes.Structure):  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
            _fields_ = [(name, integer) for name in ("user", "kernel", "user2", "kernel2")] + [
                (name, dword) for name in ("faults", "processes", "active", "terminated")]

        class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
            _fields_ = [("process_time", integer), ("job_time", integer), ("flags", dword),
                        ("minimum_set", size), ("maximum_set", size), ("active", dword),
                        ("affinity", size), ("priority", dword), ("scheduling", dword),
                        ("io", ctypes.c_uint64 * 6), ("process_memory", size),
                        ("job_memory", size), ("peak_process", size), ("peak_job", size)]

        accounting, limits = Accounting(), Limits()
        for kind, record in ((1, accounting), (9, limits)):
            self.kernel32.QueryInformationJobObject(
                self.handle, kind, ctypes.byref(record), ctypes.sizeof(record), None)
        self.kernel32.CloseHandle(self.handle)
        return {
            "user": accounting.user / 1e7,
            "system": accounting.kernel / 1e7,
            # The largest committed memory of one process of the job.
            "peak_bytes": limits.peak_process,
            "processes": accounting.processes,
        }

