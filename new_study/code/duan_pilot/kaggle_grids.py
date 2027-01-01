"""CPU Kaggle launcher. This module imports no numerical backend."""
import os
from pathlib import Path
import subprocess
import sys
import time


BASELINE_PARTS = ("BL1", "BL2", "BL_A", "BL_B", "BL_C", "BL_Ceq")
BUDGETS = {"A": 8*3600 + 45*60, "B1": 6*3600 + 45*60, "B2": 6*3600 + 45*60}


def launch(part, code, output, budget=None):
    if budget is None:
        budget = BUDGETS[part]
    extra = ("extend",) if part == "B2" else ()
    phases = ("freeze", "fit", "select", *extra, "evaluate", "collect")
    _launch(part, code, output, budget, "duan_pilot.fixed_runner", phases)


def launch_htta(part, code, output):
    if part not in ("H1", "H2"):
        raise ValueError(part)
    _launch(part, code, output, 5*3600 + 50*60, "duan_pilot.htta_runner",
            ("freeze", "run", "collect"))


def launch_confirmation(part, code, base):
    if part not in ("H3", "H4"):
        raise ValueError(part)
    output = base / ("htta_v11_" + part)
    _launch(part, code, output, 5*3600 + 50*60, "duan_pilot.htta_runner",
            ("freeze", "run", "collect"))
    files = [base / ("htta_v11_" + name) / "per_seed.csv" for name in ("H3", "H4")]
    if all(path.is_file() for path in files):
        subprocess.run([sys.executable, "-B", "-O", "-m", "duan_pilot.stats",
                        "--out", str(base / "htta_v11_stats"), *map(str, files)],
                       cwd=code, check=True)


def confirmation_roots(base, inputs):
    """Prefer explicit roots. Otherwise use the standard H3/H4 output names."""
    roots = []
    for part in ("H3", "H4"):
        name = "htta_v11_" + part
        local = base / name
        matches = [local] if local.is_dir() else sorted(p for p in inputs.rglob(name) if p.is_dir())
        if len(matches) > 1:
            raise ValueError(f"Multiple {name} directories. Specify confirmation roots explicitly.")
        roots.extend(matches)
    return roots


def launch_principle(part, code, base, confirmation=None):
    if part not in ("P1", "P2"):
        raise ValueError(part)
    if confirmation is None:
        confirmation = confirmation_roots(base, Path("/kaggle/input"))
    extra = [a for root in confirmation for a in ("--confirmation", str(Path(root).resolve()))]
    print("PR #13 confirmation directories", confirmation, flush=True)
    _launch(part, code, base / ("principle_v1_" + part), 5*3600 + 50*60,
            "duan_pilot.principle_runner", ("freeze", "run", "collect"), extra)


def launch_baselines(part, code, base, confirmation=None):
    """Run one exploratory part using read-only PR #13 confirmation outputs."""
    if part not in BASELINE_PARTS:
        raise ValueError(part)
    if confirmation is None:
        confirmation = confirmation_roots(base, Path("/kaggle/input"))
    elif isinstance(confirmation, (str, Path)):
        parent = Path(confirmation)
        confirmation = [parent/k for k in ("htta_v11_H3", "htta_v11_H4")
                        if (parent/k).is_dir()] or [parent]
    extra = [a for root in confirmation for a in ("--confirmation", str(Path(root).resolve()))]
    if not extra:
        raise FileNotFoundError("Attach PR #13 H3/H4 source files. Retraining is disabled.")
    _launch(part, code, base/"baselines_v1", 5*3600 + 25*60, "duan_pilot.tta_runner",
            ("freeze", "run", "collect"), extra)


def _launch(part, code, output, budget, module, phases, extra=()):
    deadline = time.monotonic() + budget
    env = dict(os.environ, JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    workers = min(4, len(cpus)) or 1
    for phase in phases:
        count = workers if phase in ("fit", "extend", "evaluate", "run") else 1
        jobs = []
        label = "HTTA v1, settings fixed before results" if part.startswith("H") else "exploratory"
        if part in ("H3", "H4"):
            label = "HTTA v1.1 CONFIRMATION"
        if part in ("P1", "P2"):
            label = "PRINCIPLE v1, fixed before results"
        if part in BASELINE_PARTS:
            label = "TTA baselines v1 review, exploratory"
        if part in ("CF_A", "CF_C", "CF_A_extra", "CF_C_extra"):
            label = "HTTA-search confirmation, design fixed before results"
        if part in ("TH_A", "TH_C", "CAND_A", "CAND_C", "XS_A", "XS_C"):
            label = "exploratory, post-confirmation"
        if part in ("CB_A", "CB_C", "ORC_A", "ORC_C"):
            label = "Combined-objective confirmation, design fixed before results"
        print(label, part, phase, output, flush=True)
        try:
            for i in range(count):
                cmd = [sys.executable, "-B", "-O", "-m", module,
                       "--part", part, "--phase", phase, "--out", str(Path(output).resolve()),
                       "--worker", str(i), "--workers", str(count), *extra]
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


def launch_search_confirm(part, code, base):
    """Train and evaluate the fixed new-seed A or C grid; resume same root."""
    if part not in ("CF_A", "CF_C", "CF_A_extra", "CF_C_extra"):
        raise ValueError(part)
    _launch(part, code, Path(base)/"search_confirm", 5*3600+25*60,
            "duan_pilot.search_confirm_runner", ("freeze", "run", "collect"))


def launch_post_confirmation(part, code, base, confirmation=None):
    """Read saved CF sources; resume B5 states, B4 candidates or X6 cases."""
    if part not in ("TH_A", "TH_C", "CAND_A", "CAND_C", "XS_A", "XS_C"):
        raise ValueError(part)
    confirmation = Path(base)/"search_confirm" if confirmation is None else Path(confirmation)
    module = "duan_pilot.theory_check" if part.startswith("TH_") else "duan_pilot.post_confirmation"
    _launch(part, code, Path(base)/"post_confirmation", 5*3600+25*60,
            module, ("freeze", "run", "collect"),
            ("--confirmation", str(confirmation.resolve())))


def launch_duan_baseline(part, code, base, confirmation=None):
    """Run one exploratory Duan HOLD part on the read-only saved source root."""
    if part not in ("DUAN_A", "DUAN_C"):
        raise ValueError(part)
    confirmation = Path(base)/"search_confirm" if confirmation is None else Path(confirmation)
    _launch(part, code, Path(base)/"duan_baseline", 5*3600+25*60,
            "duan_pilot.duan_baseline_runner", ("freeze", "run", "collect"),
            ("--confirmation", str(confirmation.resolve())))


def launch_combined_confirm(part, code, base):
    """Fresh-seed combined grid or optional saved-source oracle."""
    if part not in ("CB_A", "CB_C", "ORC_A", "ORC_C"):
        raise ValueError(part)
    _launch(part, code, Path(base)/"combined_confirm", 5*3600+25*60,
            "duan_pilot.combined_confirm_runner", ("freeze", "run", "collect"))


def launch_s1_v2(part, code, base):
    """Prepare/resume the exploratory A screen; same frozen inputs on reruns."""
    if part != "S1V2_A":
        raise ValueError(part)
    _launch(part, code, Path(base)/"s1_v2", 5*3600+25*60,
            "duan_pilot.s1_v2", ("freeze", "fit", "train", "run", "collect"))


def launch_s5(part, code, base, sources=None):
    """Exploratory L2 screen using existing PR #32 development checkpoints."""
    if part != "S5":
        raise ValueError(part)
    sources = Path(base)/"s4_dynamics" if sources is None else Path(sources)
    _launch(part, code, Path(base)/"s5_tangent", 5*3600+25*60,
            "duan_pilot.s5_runner", ("freeze", "run", "collect"),
            ("--sources", str(sources.resolve())))
