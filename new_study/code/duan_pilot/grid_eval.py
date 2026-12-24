"""Exploratory paired swaps. Consume fixed fits only."""
import numpy as np
import pandas as pd

from . import grid, grid_fit as fit, pilot, scoring, swap


def evaluate_seed(setting, hb, targets, checks, seed, folder):
    done = folder / "results.csv"
    if done.exists() or not (folder / "snapshot.npz").exists():
        return
    params = fit.restore_fit(folder)
    W = pilot.weights(params, hb)
    controls, _ = fit.measure(setting, hb, params, W, full=True)
    rows = []
    skipped = []

    def record(target, condition, items):
        for i, item in enumerate(items):
            rows.append(dict(model=setting.model, setting=setting.name, target=target,
                             seed=seed, condition=condition, start=i, settle_steps=grid.SETTLE,
                             cue_rad=fit.CUES[i], **scoring.score(item, controls[i])))

    record("hemibrain", "own_hemibrain", controls)
    drop, shuffle = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    plain, rescaled = swap.paired_drop10(hb, drop)
    for condition, net in (("hemibrain_drop10pct", plain),
                           ("hemibrain_drop10pct_rescaled", rescaled),
                           ("within_type_shuffle", swap.shuffle(hb, shuffle))):
        items, _ = fit.measure(setting, net, params, pilot.weights(params, net))
        record("hemibrain", condition, items)

    for target, net in targets.items():
        check = checks[target]
        p = swap.transfer(params, hb, net, check["target_to_source"])
        raw = pilot.weights(p, net)
        for mode in grid.MODES:
            condition = f"swap_{target}_{mode}"
            try:
                scaled = grid.normalize(W, raw, hb["tid"], net["tid"], mode)
            except ValueError as exc:
                skipped.append(dict(target=target, condition=condition, reason=str(exc)))
                continue
            items, _ = fit.measure(setting, net, p, scaled, check)
            record(target, condition, items)
    fit.save_csv(pd.DataFrame(skipped, columns=["target", "condition", "reason"]),
                 folder / "skipped.csv")
    fit.save_csv(pd.DataFrame(rows), done)


def summarize(setting, frame, checks, seed):
    own = frame.loc[frame.condition.eq("own_hemibrain")]
    rows = []
    for target, check in checks.items():
        row = dict(model=setting.model, setting=setting.name, target=target, seed=seed,
                   status=check["status"], reason=check.get("reason", ""),
                   distance=check.get("distance"), input_ratio=check.get("input_ratio"),
                   starts=len(own), excluded=int(own.excluded_control.sum()))
        for mode in grid.MODES:
            name = "plain" if mode == "no_refit" else mode
            subset = frame.loc[frame.condition.eq(f"swap_{target}_{mode}")]
            eligible = subset.loc[~subset.excluded_control]
            row[name + "_eligible"] = len(eligible)
            row[name + "_intact_pct"] = 100 * eligible.classification.eq("intact").mean()
            if len(subset) < len(own) and check["status"] == "aligned":
                row["status"] = "partial"
                row["reason"] = "see seed skipped.csv"
        rows.append(row)
    return rows


def collect(setting, directory, checks):
    frames, rows = [], []
    for seed in grid.SEEDS:
        file = directory / str(seed) / "results.csv"
        if file.exists():
            frame = pd.read_csv(file)
            frames.append(frame)
            rows.extend(summarize(setting, frame, checks, seed))
    if not frames:
        return [dict(model=setting.model, setting=setting.name, target=name,
                     seed="all", status="training_failed", reason="No completed own fits",
                     distance=check.get("distance"), input_ratio=check.get("input_ratio"))
                for name, check in checks.items()]
    frame = pd.concat(frames, ignore_index=True)
    fit.save_csv(frame, directory / "results.csv")
    fit.save_csv(scoring.summarize(frame), directory / "summary.csv")
    pooled = summarize(setting, frame, checks, "all")
    fit.save_csv(pd.DataFrame(pooled + rows), directory / "dose_response.csv")
    return pooled
