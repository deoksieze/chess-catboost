"""Run one experiment on one available CPU, suspending it at high host load."""

import fcntl
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path


def counters():
    stats = {}
    with open("/proc/stat") as source:
        for line in source:
            words = line.split()
            if not words or not words[0].startswith("cpu"):
                break
            values = list(map(int, words[1:9]))
            stats[words[0]] = (sum(values), values[3] + values[4])
    return stats


def busy(first, last, key="cpu"):
    elapsed = last[key][0] - first[key][0]
    return 100 * (1 - (last[key][1] - first[key][1]) / max(1, elapsed))


def available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2


def reserve_cpu(first, last, runtime):
    """Keep simultaneous one-core runs on separate available CPUs where possible."""
    directory = runtime / "cpu_leases"
    directory.mkdir(parents=True, exist_ok=True)
    ordered = sorted(os.sched_getaffinity(0), key=lambda index: busy(first, last, f"cpu{index}"))
    for cpu in ordered:
        lock = (directory / str(cpu)).open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        return cpu, lock
    return ordered[0], None


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python run_limited.py PROGRAM [ARG ...]")
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        subprocess.run([nvidia_smi, "--query-gpu=index,name,memory.used,utilization.gpu",
                        "--format=csv"], check=False)
    else:
        print("GPU telemetry unavailable; running CPU-only", flush=True)
    first = counters()
    time.sleep(1)
    last = counters()
    runtime = Path(".runtime").resolve()
    cpu, lease = reserve_cpu(first, last, runtime)
    print(f"Host CPU {busy(first,last):.1f}%, available RAM {available_gib():.1f} GiB, "
          f"using CPU {cpu}", flush=True)
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    for key, subdir in (("TMPDIR", "tmp"), ("HOME", "home"), ("XDG_CACHE_HOME", "cache"),
                        ("MPLCONFIGDIR", "mplconfig")):
        path = runtime / subdir
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env["CUDA_VISIBLE_DEVICES"] = ""
    while busy(first, last) >= 90:
        first = last
        time.sleep(2)
        last = counters()
    cmd = ["nice", "-n", "10", "taskset", "-c", str(cpu), *sys.argv[1:]]
    proc = subprocess.Popen(cmd, start_new_session=True, env=env)
    paused = False
    last_report = time.monotonic()
    try:
        while proc.poll() is None:
            try:
                return proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            first, last = last, counters()
            load = busy(first, last)
            if load >= 90 and not paused:
                os.killpg(proc.pid, signal.SIGSTOP)
                paused = True
                print(f"Suspended at {load:.1f}% host CPU", flush=True)
            elif paused and load <= 70:
                os.killpg(proc.pid, signal.SIGCONT)
                paused = False
                print(f"Resumed at {load:.1f}% host CPU", flush=True)
            if time.monotonic() - last_report >= 60:
                print(f"Host CPU {load:.1f}%, available RAM {available_gib():.1f} GiB", flush=True)
                last_report = time.monotonic()
        return proc.returncode
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGCONT)
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait()
        if lease is not None:
            lease.close()


if __name__ == "__main__":
    sys.exit(main())
