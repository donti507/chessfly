"""EXPLORATORY source-only sensitivities and paired PR #28 screen comparisons."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from . import grid_fit  # selects CPU before JAX initialization
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import confirm_design as design, grid, pilot, runner, scoring

METHODS = ("none", "HTTA-search")
INDEX = pd.MultiIndex.from_product([grid.SEEDS, design.TARGETS], names=["seed", "target"])
OUT = Path(__file__).resolve().parents[2] / "results/fw_distance"


def sensitivity(p, net, W, cues):
    def hold(w):
        return pilot.loss(p, dict(net, fixed_W=w), cues)
    return np.abs(np.asarray(jax.grad(hold)(W), dtype=float))


def distance(S, W, target, gather):
    # Gather both post and pre axes, retaining repeated matches.
    aligned = np.asarray(target, float)[np.ix_(gather, gather)]
    denom = np.sum(S * np.abs(W))
    if not np.isfinite(denom) or denom <= 0 or not np.isfinite(aligned).all():
        raise ValueError("Undefined FWD")
    return np.sum(S * np.abs(aligned - W)) / denom


def member(archive, suffix):
    matches = [p for p in archive.namelist() if ("/" + p).endswith("/screens_jan/" + suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one screens_jan/{suffix}")
    return archive.open(matches[0])


def predictors(hb, targets, model, archive):
    setting = design.setting(model)
    net = grid_fit.configured(hb, setting)
    rows = []
    for seed in grid.SEEDS:
        with member(archive, f"{model}/{seed}/source.npz") as stream, np.load(stream) as data:
            if str(data["model"]) != model or data["seed"].item() != seed:
                raise ValueError("Source identity mismatch")
            p = {k: jnp.asarray(data[k]) for k in ("b", "ltau", "lw0", "Z")}
        W = pilot.weights(p, net)
        S = sensitivity(p, net, W, jnp.asarray(grid_fit.CUES))
        for target, gather, baseline in targets:
            T = pilot.weights(p, grid_fit.configured(target, setting))
            rows.append(dict(analysis="EXPLORATORY", model=model, seed=seed,
                             target=target["name"], type_distance=baseline,
                             fwd=distance(S, np.asarray(W), T, gather)))
    return pd.DataFrame(rows).set_index(["seed", "target"]).loc[INDEX]


def outcomes(table, model):
    selected = table[table.method.isin(METHODS) & table.seed.isin(grid.SEEDS)]
    if not selected.model.eq(model).all():
        raise ValueError("Wrong screen model")
    wide = selected.pivot(index=["seed", "target"], columns="method", values="intact_pct")
    valid = selected.intact_pct.between(0, 100)
    if model == "C" and "eligible_cues" in selected:
        # Keep undefined secondary outcomes in the frozen 70-case cohort.
        valid |= selected.intact_pct.isna() & selected.eligible_cues.eq(0)
    if (set(wide.index) != set(INDEX) or set(wide.columns) != set(METHODS)
            or len(selected) != len(INDEX)*len(METHODS) or not valid.all()):
        raise ValueError("Incomplete or invalid screen")
    return wide.loc[INDEX, list(METHODS)]


def correlations(x):
    # Rank afresh within every resample, including repeated seed blocks.
    ranks = rankdata(x, axis=-1)
    ranks -= ranks.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(ranks, axis=-1, keepdims=True)
    unit = np.divide(ranks, norms, out=np.full_like(ranks, np.nan), where=norms > 0)
    return (unit[..., :2, :] * unit[..., 2:, :]).sum(axis=-1)


def compare(cases, method):
    x = cases.loc[INDEX, ["fwd", "type_distance", method]].to_numpy(float).T.copy()
    x[2] *= -1
    pooled = correlations(x)
    blocks = x.reshape(3, 10, 7).transpose(1, 0, 2)
    within = correlations(blocks)
    sampled = np.random.default_rng(11019).integers(10, size=(2000, 10))
    boot = correlations(blocks[sampled].transpose(0, 2, 1, 3).reshape(2000, 3, 70))
    delta = boot[:, 0] - boot[:, 1]
    return pooled, within, delta


def summary(cases):
    lines = ["EXPLORATORY | v3 Spearman vs -intact_pct | 70 cases per model",
             "Paired whole-seed bootstrap | 11019 | 2000 draws | 95% percentile CI"]
    for model, frame in cases.groupby("model"):
        for method in METHODS:
            if method in frame and frame[method].isna().any():
                missing = frame[frame[method].isna()]
                seeds = sorted(set(missing.index.get_level_values("seed")))
                lines.append(f"{model} {method} undefined intact_pct for {len(missing)} cases "
                             f"with zero eligible cues (seeds {seeds}). No imputation or exclusion.")
            (a, b), within, delta = compare(frame, method)
            low, high = np.percentile(delta, [2.5, 97.5])
            u, v = within.mean(axis=0)
            lines.extend([f"{model} {method} pooled FWD={a:.6f} type={b:.6f} "
                          f"delta={a-b:.6f} CI=[{low:.6f}, {high:.6f}] "
                          f"undefined draws={np.isnan(delta).sum()}",
                          f"  secondary within-seed mean FWD={u:.6f} type={v:.6f} "
                          f"delta={u-v:.6f} undefined seeds={np.isnan(within).any(axis=1).sum()}"])
            if model == "A" and method == "none":
                lines.append("Primary decision " + ("PASS" if a-b >= .10 and low > 0 else "REJECTED"))
    return "\n".join(lines) + "\n"


def wiring(folder):
    hb, *nets = runner.load_networks(runner.ARCHIVE, folder, ("hemibrain", *design.TARGETS))
    targets = []
    for net in nets:
        # Reverse gather as in target_in_source_order. Matches need not be invertible.
        gather = scoring.alignment(net, hb)["target_to_source"]
        targets.append((net, gather, grid.distance(hb, net)["distance"]))
    return hb, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sc_a", type=Path)
    parser.add_argument("sc_c", type=Path)
    args = parser.parse_args()
    frames = []
    with TemporaryDirectory() as folder:
        hb, targets = wiring(Path(folder))
        for model, path in zip("AC", (args.sc_a, args.sc_c)):
            with ZipFile(path) as archive:
                frame = predictors(hb, targets, model, archive)
                with member(archive, "per_case.csv") as stream:
                    frames.append(frame.join(outcomes(pd.read_csv(stream), model), validate="1:1"))
    cases = pd.concat(frames)
    report = summary(cases)
    OUT.mkdir(parents=True, exist_ok=True)
    cases.to_csv(OUT / "cases.csv")
    (OUT / "summary.txt").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
