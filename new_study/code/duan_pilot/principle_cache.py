"""Read-only reuse of PR #13 source and comparator artifacts."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import confirm_design as d, htta_report, pilot, grid


class Confirmation:
    def __init__(self, roots):
        self.roots = {}
        for root in map(Path, roots):
            path = root / "protocol.json"
            if path.exists():
                spec = json.loads(path.read_text())
                if (spec["label"] != d.LABEL or spec["models"] != list(d.PARTS[spec["part"]])
                        or spec["seeds"] != list(d.SEEDS) or spec["targets"] != list(d.TARGETS)
                        or spec["methods"] != list(d.METHODS) or spec["settle"] != grid.SETTLE
                        or spec["settings"] != [asdict(d.setting(m)) for m in spec["models"]]):
                    raise ValueError(f"Incompatible confirmation at {root}")
                models = spec["models"]
            elif root.name in ("htta_v11_H3", "htta_v11_H4"):
                models = d.PARTS[root.name[-2:]]
            else:
                models = [m for m in d.MODELS if (root / m).is_dir()]
                if not models and (root / "per_seed.csv").exists():
                    models = self.read(root / "per_seed.csv").model.unique()
            if not len(models):
                raise ValueError(f"No confirmation outputs at {root}")
            for model in models:
                if model in self.roots or model not in d.MODELS:
                    raise ValueError(f"Ambiguous confirmation root for {model}")
                self.roots[model] = root

    @staticmethod
    @lru_cache(maxsize=12)
    def read(path):
        data = pd.read_csv(path)
        if "run_label" not in data or not data.run_label.eq(d.LABEL).all():
            raise ValueError(f"Unexpected run label in {path}")
        return data

    def source(self, model, seed, n):
        if model not in self.roots:
            return None
        path = self.roots[model] / model / str(seed) / "source.npz"
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            if (str(data["run_label"]) != d.LABEL or str(data["model"]) != model
                    or int(data["seed"]) != seed):
                raise ValueError(f"Confirmation identity mismatch at {path}")
            gain = pilot.MODELS[d.setting(model).model][1]
            shapes = {"b": (6,), "ltau": (6,), "lw0": (), gain: (n,) if gain == "g" else (6, 6)}
            params = {k: data[k] for k in shapes}
            if any(v.shape != shapes[k] or not np.isfinite(v).all() for k, v in params.items()):
                raise ValueError(f"Invalid parameters at {path}")
            return params

    def comparison(self, model, seed, target, method):
        if model not in self.roots:
            return None
        root = self.roots[model]
        folder = root / model / str(seed)
        dest = folder / target / method

        def subset(paths):
            for path in paths:
                if path.exists():
                    rows = self.read(path)
                    for key, value in dict(model=model, seed=seed, target=target, condition=method).items():
                        if key in rows:
                            rows = rows.loc[rows[key].eq(value)]
                    if len(rows):
                        return rows.copy()
            return pd.DataFrame()

        summary = subset([folder/"summary.csv", root/"per_seed.csv"])
        rows = subset([dest/"results.csv", folder/target/"results.csv", root/"results.csv"])
        if not rows.empty and sorted(rows.start) != list(range(grid.HEADINGS)):
            raise ValueError(f"Invalid confirmation start IDs in {dest}")
        if summary.empty:
            status = subset([dest/"status.csv"])
            if status.empty:
                if rows.empty:
                    return None
                status = pd.DataFrame([dict(condition=method, status="ok", reason="")])
            if rows.empty and status.status.eq("ok").any():
                return None
            summary = htta_report.summarize(rows, status, include_gap=False)
        if len(summary) != 1:
            raise ValueError(f"Duplicate confirmation fit in {dest}")
        if summary.status.iat[0] == "ok":
            counts = summary.iloc[0][["intact", "collapse", "runaway", "deformed"]]
            if (counts.isna().any() or counts.sum() != summary.eligible.iat[0]
                    or summary.eligible.iat[0] + summary.excluded_control.iat[0] != grid.HEADINGS):
                raise ValueError(f"Inconsistent confirmation counts in {dest}")
        return summary, rows
