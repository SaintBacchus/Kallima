"""Size local builds and tests. Run without arguments to inspect the selection."""

import os
from pathlib import Path
import sys

GIB = 1024**3


def read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def hierarchy(root, groups, controller=""):
    # v2 has one "0::/path" entry. v1 controllers can have different parents.
    parts = ()
    for line in groups:
        fields = line.split(":", 2)
        if len(fields) != 3 or controller not in fields[1].split(","):
            continue
        if fields[2].startswith("/"):
            relative = Path(fields[2][1:])
            if not relative.is_absolute() and ".." not in relative.parts:
                parts = relative.parts
        break
    for depth in range(len(parts) + 1):
        yield root.joinpath(*parts[:depth])


def limits(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    cpus = os.cpu_count() or 1
    try:
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        memory = 0
    if memory <= 0:
        memory = 2 * GIB

    # A child with "max" can still be constrained by a parent slice.
    groups = read(membership).splitlines()
    cpu_caps, memory_caps = [], []
    for group in hierarchy(root, groups):
        try:
            quota, period = map(int, read(group / "cpu.max").split())
            if quota > 0 and period > 0:
                cpu_caps.append(quota // period)
        except ValueError:
            pass  # missing, "max", or malformed
        try:
            cap = int(read(group / "memory.max"))
            if cap > 0:
                memory_caps.append(cap)
        except ValueError:
            pass

    # Fall back per controller, as hybrid systems can expose only one via v2.
    if not cpu_caps:
        for mount in ("cpu", "cpu,cpuacct", "cpuacct,cpu"):
            for group in hierarchy(root / mount, groups, "cpu"):
                try:
                    quota = int(read(group / "cpu.cfs_quota_us"))
                    period = int(read(group / "cpu.cfs_period_us"))
                    if quota > 0 and period > 0:
                        cpu_caps.append(quota // period)
                except ValueError:
                    pass
    if not memory_caps:
        for group in hierarchy(root / "memory", groups, "memory"):
            try:
                cap = int(read(group / "memory.limit_in_bytes"))
                if 0 < cap < 1 << 60:  # v1 unlimited sentinel, as in runtime/env.rs
                    memory_caps.append(cap)
            except ValueError:
                pass
    return max(1, min([cpus, *cpu_caps])), min([memory, *memory_caps])


def select(cpus, memory, env):
    jobs = str(max(1, min(cpus, memory // GIB)))
    profile = "full" if cpus >= 4 and memory >= 8 * GIB else "lite"
    return (
        env.get("CARGO_BUILD_JOBS") or jobs,
        env.get("RUST_TEST_THREADS") or jobs,
        env.get("KALLIMA_BENCH_PROFILE") or profile,
    )


def explicit_profile(opts):
    for index, arg in enumerate(opts):
        if arg.startswith("--profile="):
            return arg.split("=", 1)[1]
        if arg == "--profile":
            return opts[index + 1] if index + 1 < len(opts) else ""
    return None


def command(args, profile):
    if args[:1] != ["bench"]:
        return args
    opts = args[1:]
    if explicit_profile(opts) is None:
        opts = ["--profile", profile, *opts]
    return ["cargo", "run", "--release", "-p", "kallima-bench", "--", *opts]


if __name__ == "__main__":
    cpu, ram = limits()
    jobs, threads, profile = select(cpu, ram, os.environ)
    args = sys.argv[1:]
    cmd = command(args, profile)
    selection = f"default benchmark profile={profile}"
    if args[:1] == ["bench"]:
        selection = f"benchmark profile={explicit_profile(cmd)}"
    print(
        f"{cpu} CPU, {ram / GIB:.2f} GiB, CARGO_BUILD_JOBS={jobs}, "
        f"RUST_TEST_THREADS={threads}, {selection}",
        file=sys.stderr,
    )
    if cmd:
        os.environ.update(CARGO_BUILD_JOBS=jobs, RUST_TEST_THREADS=threads)
        os.execvp(cmd[0], cmd)
