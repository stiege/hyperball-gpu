"""Run a command when the machine is quiet, and again if something else got in the way.

Usage: python3 scripts/quiet.py COMMAND...
Adds to the command's output how many cores everything else kept busy meanwhile. Tries until
that's under OTHERS, up to ATTEMPTS times, and prints only the run with the least.
"""
import os
import resource
import subprocess
import sys
import time

OTHERS, ATTEMPTS, TICKS = 1.5, 6, os.sysconf("SC_CLK_TCK")


def busy():
    """Seconds of processor time that the machine has spent working, on all cores."""
    user, nice, system, _idle, _wait, irq, soft, *_ = map(int, open("/proc/stat").readline().split()[1:])
    return (user + nice + system + irq + soft) / TICKS


def others_while(work):
    """(what `work` returned, cores kept busy meanwhile by anything but our own children)."""
    own = lambda: sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])
    before = time.time(), busy(), own()
    result = work()
    seconds, total, ours = time.time() - before[0], busy() - before[1], own() - before[2]
    return result, max(total - ours, 0) / seconds


def main():
    best = None
    for _ in range(ATTEMPTS):
        for _ in range(60):  # wait up to five minutes for a quiet moment
            if others_while(lambda: time.sleep(5))[1] < OTHERS:
                break
        run, others = others_while(lambda: subprocess.run(sys.argv[1:], capture_output=True, text=True))
        if run.returncode:
            sys.exit(f"{' '.join(sys.argv[1:])}: {run.stderr[-300:]}")
        if best is None or others < best[1]:
            best = run.stdout.strip(), others
        if others < OTHERS:
            break
    print(f"{best[0]} others={best[1]:.1f}", flush=True)


if __name__ == "__main__":
    main()
