"""Reduced CPU exercise. Synthetic stand-ins keep the real grid behind the gate."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import s4_dynamics as d
from . import screens_common as s


def smoke(out):
    if s.jax.default_backend() != "cpu":
        raise RuntimeError("CPU only")
    hb, _, _, magnitude = s.prepare_wiring(out/"wiring")
    update = s.grid_fit.make_update(s.grid_fit.configured(hb, s.design.setting("A")))
    begin = perf_counter()
    source = s.source_for(out, hb, "A", 0, update, (0,))
    if source is None:
        raise RuntimeError("Source unavailable")
    reference = d.source_log(source)
    print("Source preparation seconds", perf_counter()-begin, flush=True)
    if not np.isfinite(reference).all():
        raise ValueError("Nonfinite source spectrum")
    tables = []
    for shift in range(6):
        net, family = d.shifted(source[1], 0, shift, magnitude)
        folder = out/"smoke"/family
        start = perf_counter()
        if (folder/"done.json").exists():
            raise ValueError("Use fresh smoke output")
        # First two synthetic cases also exercise all six comparator records.
        d.run_case(folder, source, reference, 0, net, None, s.TARGETS[shift], 5,
                   None if shift < 2 else shift)
        table = pd.read_csv(folder/"evaluation.csv")
        if len(table) != 5 or not np.isfinite(table.s4_score).any():
            raise ValueError("Missing or unusable S4 scores")
        if shift < 2:
            methods = pd.read_csv(folder/"methods.csv")
            if sorted(methods.method) != sorted(d.METHODS):
                raise ValueError("Incomplete comparator set")
            print("Synthetic comparator rows", len(methods), "fallbacks", (methods.status == "fallback").sum())
        tables.append(table)
        print(family, "seconds", perf_counter()-start, flush=True)
    data = pd.concat(tables)
    print("Finite S4", np.isfinite(data.s4_score).sum(), "guard passing", s.guard_mask(data).sum())
    print("Synthetic smoke only, no gate decision", d.gate_report(data, []))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    smoke(parser.parse_args().out)
