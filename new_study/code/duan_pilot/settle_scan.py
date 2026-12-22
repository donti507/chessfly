"""Compare four time-zero choices on the same own-wiring trace per seed."""
import pandas as pd

from . import scoring
from x1_bumploss_types import LONG_STEPS

OFFSETS = (20, 50, 100, 150)


def summarize(traces, angles):
    rows = []
    for seed, states, finite in traces:
        for settle in OFFSETS:
            # Include cue-off, the settled baseline and the entire scoring window.
            stop = settle + LONG_STEPS + 1
            controls = scoring.measure(states[:stop], angles, finite[:stop], settle=settle)
            excluded = sum(scoring.score(c, c)["excluded_control"] for c in controls)
            rows.append(dict(settle_steps=settle, seed=seed, excluded=excluded,
                             starts=len(controls)))
    detail = pd.DataFrame(rows)
    totals = detail.groupby("settle_steps", as_index=False)[["excluded", "starts"]].sum()
    totals["seed"] = "all"
    report = pd.concat([totals, detail], ignore_index=True)
    report["exclusion_rate"] = report.excluded / report.starts
    return report
