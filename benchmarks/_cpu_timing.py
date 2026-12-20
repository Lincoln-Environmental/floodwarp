# SPDX-License-Identifier: AGPL-3.0-only
"""Wall time with CPU scheduling and contention evidence for solver runs."""

import os
import time
from pathlib import Path


def affinity():
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []


def _read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def _counters():
    # All durations are cumulative seconds. Missing Linux counters stay
    # absent (in particular an unavailable wait counter is not zero wait).
    result = {}
    stat = _read("/proc/thread-self/schedstat").split()
    if len(stat) == 3:
        result["thread_runqueue_s"] = int(stat[1]) / 1e9
        result["thread_slices"] = int(stat[2])
    cpus = affinity()
    if len(cpus) == 1:
        for line in _read("/proc/stat").splitlines():
            fields = line.split()
            if fields[0] == f"cpu{cpus[0]}" and len(fields) >= 9:
                ticks = os.sysconf("SC_CLK_TCK")
                user, nice, system, _idle, _io, irq, softirq, steal = map(
                    int, fields[1:9]
                )
                result["core_busy_s"] = (user + nice + system + irq + softirq) / ticks
                result["core_steal_s"] = steal / ticks
                break
    cpu = dict(line.split() for line in _read("/sys/fs/cgroup/cpu.stat").splitlines())
    for key, label in (
        ("throttled_usec", "cgroup_throttled_s"),
        ("usage_usec", "cgroup_cpu_s"),
    ):
        if key in cpu:
            result[label] = int(cpu[key]) / 1.0e6
    if "nr_throttled" in cpu:
        result["cgroup_throttles"] = int(cpu["nr_throttled"])
    return result


def measure(run):
    """Sample the calling thread, pinned logical CPU and cgroup separately."""
    before = _counters()
    process, thread = time.process_time(), time.thread_time()
    start = time.perf_counter()
    result = run()
    wall = time.perf_counter() - start
    thread = time.thread_time() - thread
    process = time.process_time() - process
    after = _counters()
    timing = {
        "wall_s": wall,
        "process_cpu_s": process,
        "thread_cpu_s": thread,
        "thread_cpu_pct": 100 * thread / wall,
    }
    timing.update(
        {name: after[name] - before[name] for name in before.keys() & after.keys()}
    )
    if "thread_runqueue_s" in timing:
        timing["thread_wait_pct"] = 100 * timing["thread_runqueue_s"] / wall
    if "cgroup_cpu_s" in timing:
        # Includes other processes on all CPUs in this cgroup. Guest thread
        # clocks can overlap steal time, so do not subtract them from /proc/stat.
        timing["cgroup_other_cpu_s"] = timing["cgroup_cpu_s"] - process
    return result, timing
