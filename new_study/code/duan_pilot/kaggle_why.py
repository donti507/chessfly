# Paste this entire file into one Kaggle CPU cell with the PR checkout attached.
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

[runner] = Path("/kaggle/input").glob("**/new_study/code/duan_pilot/runner.py")
root = Path(tempfile.mkdtemp(prefix="duan_why_", dir="/kaggle/working"))
print("Output directory", root, flush=True)
reports = []
errors = []
for model in "ABCD":
    out = root / model
    job = subprocess.run(
        [sys.executable, "-O", "-m", "duan_pilot.runner", "--model", model,
         "--settle", "50", "--seeds", "10", "--out", str(out)],
        cwd=runner.parents[1], check=False,
    )
    path = out / "comparison.csv"
    if job.returncode or not path.exists():
        errors.append(model)
    if path.exists():
        report = pd.read_csv(path, dtype={"seed": str})
        report["exit_code"] = job.returncode
        reports.append(report)

if reports:
    combined = pd.concat(reports, ignore_index=True)
    combined.to_csv(root / "comparison.csv", index=False)
    for pooled in (True, False):
        print(combined.loc[combined.seed.eq("all") == pooled].to_string(index=False))
if errors:
    raise RuntimeError(f"Check runner logs and shuffle controls for {errors}")
