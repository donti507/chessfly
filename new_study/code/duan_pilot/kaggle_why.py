# Paste this entire file into one Kaggle CPU cell with the PR checkout attached.
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

[runner] = Path("/kaggle/input").glob("**/new_study/code/duan_pilot/runner.py")
root = Path(tempfile.mkdtemp(prefix="duan_why_", dir="/kaggle/working"))
print("Output directory", root, flush=True)
errors = []
for analysis, timing, filename in [
    ("main", ["--settle", "50", "--save-baselines"], "comparison.csv"),
    ("exploratory", ["--settle-scan"], "settle_scan.csv"),
]:
    reports = []
    for model in "ABCD":
        out = root / analysis / model
        job = subprocess.run(
            [sys.executable, "-O", "-m", "duan_pilot.runner", "--model", model,
             *timing, "--seeds", "10", "--out", str(out)],
            cwd=runner.parents[1], check=False,
        )
        path = out / filename
        if job.returncode or not path.exists():
            errors.append((analysis, model))
        if path.exists():
            report = pd.read_csv(path, dtype={"seed": str})
            report["exit_code"] = job.returncode
            reports.append(report)

    if reports:
        combined = pd.concat(reports, ignore_index=True)
        combined.to_csv(root / filename, index=False)
        print(analysis, filename)
        for pooled in (True, False):
            print(combined.loc[combined.seed.eq("all") == pooled].to_string(index=False))
if errors:
    raise RuntimeError(f"Check runner logs and shuffle controls for {errors}")
