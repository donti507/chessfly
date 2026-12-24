"""Exploratory Kaggle launcher. This module imports no numerical backend."""
import os
from pathlib import Path
import subprocess
import sys
import time


BUDGETS = {"A": 8*3600 + 45*60, "B1": 6*3600 + 45*60, "B2": 6*3600 + 45*60}


def launch(part, code, output, budget=None):
    if budget is None:
        budget = BUDGETS[part]
    deadline = time.monotonic() + budget
    env = dict(os.environ, JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    workers = min(4, len(cpus)) or 1
    extra = ("extend",) if part == "B2" else ()
    for phase in ("freeze", "fit", "select", *extra, "evaluate", "collect"):
        count = workers if phase in ("fit", "extend", "evaluate") else 1
        jobs = []
        print("exploratory", part, phase, output, flush=True)
        try:
            for i in range(count):
                cmd = [sys.executable, "-B", "-O", "-m", "duan_pilot.fixed_runner",
                       "--part", part, "--phase", phase, "--out", str(Path(output).resolve()),
                       "--worker", str(i), "--workers", str(count)]
                if cpus and count > 1:
                    cmd = ["taskset", "-c", ",".join(map(str, cpus[i::count])), *cmd]
                jobs.append(subprocess.Popen(cmd, cwd=code, env=env))
            for job in jobs:
                if job.wait(timeout=max(0, deadline - time.monotonic())):
                    raise RuntimeError(f"Worker failed in {phase}. See log above.")
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("Time limit reached. Resume with the same output directory.") from exc
        finally:
            for job in jobs:
                if job.poll() is None:
                    job.kill()
                job.wait()
