# Exploratory analysis only. Attach one code checkout and one saved main run.
from pathlib import Path
import subprocess
import sys

[script] = Path("/kaggle/input").glob("**/new_study/code/duan_pilot/baselines.py")
results = sorted(Path("/kaggle/input").glob("**/main/[ABCD]/results.csv"))
if not results:
    raise FileNotFoundError("Attach the saved main run or set results to your results.csv paths")
out = Path("/kaggle/working/duan_exploratory")
subprocess.run([sys.executable, "-O", "-m", "duan_pilot.baselines",
                "--out", str(out), "--results", *map(str, results)],
               cwd=script.parents[1], check=True)
