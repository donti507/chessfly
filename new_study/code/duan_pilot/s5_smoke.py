"""One development case with the full shared pool. No screen decision."""
import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd

from . import s5_runner as r
from . import screens_common as s


def smoke(out, sources):
    if s.jax.default_backend() != "cpu" or out.exists():
        raise ValueError("Use CPU and a fresh output directory")
    t = perf_counter()
    hb, targets, checks, _ = s.prepare_wiring(out/"wiring")
    source, ref = r.prepare(out, sources, hb, "A", 0)
    print("Source and wiring seconds", perf_counter()-t, "guards", ref[1:3], flush=True)
    target = s.TARGETS[0]
    net = s.grid_fit.configured(targets[target], source[0])
    folder = out/"real"/"A"/"0"/target
    r.run_case(folder, source, ref, 0, net, checks[target], target)
    data = pd.read_csv(folder/"evaluation.csv")
    methods = pd.read_csv(folder/"methods.csv")
    if len(data) != 25 or sorted(methods.method) != sorted(r.METHODS) or not data.tds.notna().any():
        raise ValueError("Incomplete smoke")
    print("Finite", data.tds.count(), "survivors", data.survives.sum(),
          "optimizer warnings", data.optimizer_warnings.sum())
    print(methods[["method", "status", "selected", "intact_pct", "spearman", "raw_spearman"]])
    print("Wall seconds", perf_counter()-t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    args = parser.parse_args()
    smoke(args.out, args.sources)
