"""EXPLORATORY X4: fly-clustered and thinning-replicate sensitivity statistics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from confirm_h1_h3 import OUTPUT_DIR, PRIMARY_SCALE
from drift_check1 import STUDY_DIR, regression
from drift_check1c import auc
from make_figures_v3 import refit_summaries

LABEL = "EXPLORATORY"
RESAMPLES = 2000
SEED = 0


def read(results, name):
    return pd.read_csv(results / f"{name}.csv", float_precision="round_trip")


def ci(samples):
    samples = np.asarray(samples)
    valid = samples[np.isfinite(samples)]
    if not len(valid):
        return dict(ci_low=np.nan, ci_high=np.nan, valid_bootstraps=0)
    low, high = np.quantile(valid, (0.025, 0.975))
    return dict(ci_low=low, ci_high=high, valid_bootstraps=len(valid))


def cluster_draws(groups):
    rng = np.random.default_rng(SEED)
    for indices in rng.integers(len(groups), size=(RESAMPLES, len(groups))):
        yield np.concatenate([groups[i] for i in indices], axis=0)


def h1_fits(rows):
    fits = []
    for (fly, _, _), unit in rows.groupby(["source_fly", "network", "target"]):
        r, slope = regression(unit.predicted_change200.to_numpy(), unit.observed_change200.to_numpy())
        if np.isfinite([r, slope]).all():
            fits.append((fly, r, slope))
    return pd.DataFrame(fits, columns=["source_fly", "r", "slope"])


def h1_h3(results):
    archive = read(results, "confirm_h1_h3")
    eligible = archive.loc[~(archive.control_lost200 | archive.diverged)]
    primary = eligible.loc[eligible.scale.eq(PRIMARY_SCALE) & ~eligible.bump_lost200]
    fits = h1_fits(primary)
    clusters = [group[["r", "slope"]].to_numpy() for _, group in fits.groupby("source_fly")]
    if len(clusters) != 4 or len(fits) != 104:
        raise ValueError(f"Unexpected H1 units: {len(clusters)} source flies and {len(fits)} fits")
    distributions = np.asarray([np.median(draw, axis=0) for draw in cluster_draws(clusters)])
    rows = []
    h1_point = fits[["r", "slope"]].median()
    if tuple(h1_point.round(3)) != (0.842, 0.892):
        raise ValueError("Archived H1 point estimates differ from the frozen report")
    for fly, cohort in [("pooled", fits), *fits.groupby("source_fly")]:
        for index, col in enumerate(("r", "slope")):
            interval = ci(distributions[:, index]) if fly == "pooled" else {}
            rows.append(dict(question="H1", metric=f"median_{col}", source_fly=fly, scale=PRIMARY_SCALE,
                             estimate=cohort[col].median(), n=len(cohort), n_clusters=cohort.source_fly.nunique(),
                             denominator_unit="source network × target fits", **interval))
    scored = eligible.loc[eligible.scale.eq(0.05) & np.isfinite(eligible.rho_max)]
    fields = ["bump_lost200", "rho_max"]
    h3_clusters = [group[fields].to_numpy(dtype=float) for _, group in scored.groupby("source_fly")]
    if len(h3_clusters) != 4 or len(scored) != 6630:
        raise ValueError("Unexpected H3 cohort")
    if round(auc(scored.bump_lost200.to_numpy(), scored.rho_max.to_numpy()), 3) != 0.675:
        raise ValueError("Archived H3 point estimate differs from the frozen report")
    distribution = [auc(draw[:, 0].astype(bool), draw[:, 1]) for draw in cluster_draws(h3_clusters)]
    for fly, cohort in [("pooled", scored), *scored.groupby("source_fly")]:
        interval = ci(distribution) if fly == "pooled" else {}
        rows.append(dict(question="H3", metric="spectral_radius_auc", source_fly=fly, scale=0.05,
                         estimate=auc(cohort.bump_lost200.to_numpy(), cohort.rho_max.to_numpy()),
                         n=len(cohort), n_lost=int(cohort.bump_lost200.sum()),
                         n_clusters=cohort.source_fly.nunique(), denominator_unit="eligible starts", **interval))
    return pd.DataFrame(rows), archive


def survival_by_scale(results, archive):
    rows = []
    for scale, group in archive.groupby("scale"):
        eligible = group.loc[~(group.control_lost200 | group.diverged)]
        intact = eligible.loc[~eligible.bump_lost200]
        fits = h1_fits(intact)
        rows.append(dict(scale=scale, median_r=fits.r.median(), median_slope=fits.slope.median(),
                         n_units_fit=len(fits), n_starts=len(group), n_eligible=len(eligible),
                         n_intact=len(intact), n_lost=int(group.bump_lost200.sum()),
                         n_diverged=int(group.diverged.sum()), saved_source="confirm_h1_h3.csv"))
    archived = pd.DataFrame(rows).set_index("scale")
    local = read(results, "h2diag_linearity").set_index("scale")
    overlap = archived.index.intersection(local.index)
    common = ["median_r", "median_slope", "n_units_fit", "n_starts", "n_eligible", "n_intact", "n_lost", "n_diverged"]
    np.testing.assert_allclose(archived.loc[overlap, common], local.loc[overlap, common], atol=1e-10, rtol=0)
    table = pd.concat([archived, local.loc[~local.index.isin(archived.index), common].assign(
        saved_source="h2diag_linearity.csv")]).sort_index().reset_index()
    table["survival_all"] = (table.n_starts - table.n_lost) / table.n_starts
    table["survival_h1_eligible"] = table.n_intact / table.n_eligible
    return table.assign(question="survivorship", metric="survival_h1_eligible",
                        estimate=table.survival_h1_eligible, n=table.n_eligible, denominator_unit="eligible starts")


def replay_fixa():
    from fixA_depth_matched_distances import D, PAIRS, VERSIONS, load, one_rep

    raw = {version: load(version) for version in VERSIONS}
    depth = min(counts.sum() for _, counts in raw.values())
    rng = np.random.default_rng(SEED)
    rows = []
    for rep in range(20):
        first, second = (one_rep(raw, depth, 5, rng) for _ in range(2))
        floors = {v: D(first, second, v, v) for v in VERSIONS}
        for source, a, b in PAIRS:
            distance = D(first, first, a, b)
            rows.append(dict(analysis=LABEL, rep=rep, source=source, a=a, b=b, dist=distance,
                             floor_a=floors[a], floor_b=floors[b],
                             excess=distance - 0.5 * (floors[a] + floors[b])))
    return pd.DataFrame(rows)


def fix_a(results, replicates):
    floor_saved = read(results, "fixA_floors").set_index(["rep", "version"]).floor.sort_index()
    floors = pd.concat([
        replicates[["rep", col, f"floor_{col}"]].set_axis(["rep", "version", "floor"], axis=1)
        for col in ("a", "b")
    ]).drop_duplicates().set_index(["rep", "version"], verify_integrity=True).floor.sort_index()
    pd.testing.assert_index_equal(floor_saved.index, floors.index)
    np.testing.assert_allclose(floors, floor_saved, rtol=0, atol=1e-9)
    saved = read(results, "fixA_depth_matched").set_index(["source", "a", "b"]).sort_index()
    gids = ["source", "a", "b"]
    grouped = replicates.groupby(gids)
    observed = grouped.dist.agg(dist_mean="mean", dist_lo=lambda s: s.quantile(0.025),
                                dist_hi=lambda s: s.quantile(0.975))
    observed["excess_mean"] = grouped.excess.mean()
    pd.testing.assert_index_equal(observed.index, saved.index)
    np.testing.assert_allclose(observed, saved[observed.columns], rtol=0, atol=1e-9)
    # Archived excess limits use fixed grand-mean floors. The bootstrap below
    # jointly resamples the distances and corresponding floors within rep.
    pair_floor = observed.dist_mean - observed.excess_mean
    np.testing.assert_allclose(observed.dist_lo - pair_floor, saved.excess_lo, rtol=0, atol=1e-9)
    np.testing.assert_allclose(observed.dist_hi - pair_floor, saved.excess_hi, rtol=0, atol=1e-9)
    table = replicates.pivot(index="rep", columns=gids, values="excess")
    if table.shape != (20, 12) or table.isna().any().any():
        raise ValueError("Expected 20 complete paired Fix A thinning replicates")
    selects = np.random.default_rng(SEED).integers(len(table), size=(RESAMPLES, len(table)))
    draws = pd.DataFrame(table.to_numpy()[selects].mean(axis=1), columns=table.columns)
    denom = draws["between flies"].min(axis=1).to_numpy()
    smallest = observed.loc["between flies", "excess_mean"].idxmin()
    denom_point = observed.at[("between flies", *smallest), "excess_mean"]
    rows = []
    for (a, b), values in observed.loc["synapse detector"].iterrows():
        numerator = draws[("synapse detector", a, b)].to_numpy()
        simulated = np.divide(numerator, denom, out=np.full_like(denom, np.nan), where=denom > 0)
        rows.append(dict(question="Fix A", metric="detector_to_min_between_fly_excess",
                         comparison=f"{a} / {b}", reference_pair=" / ".join(smallest),
                         estimate=values.excess_mean / denom_point, n=len(table),
                         numerator=values.excess_mean, denominator=denom_point,
                         denominator_unit="paired thinnings", **ci(simulated)))
    return pd.DataFrame(rows)


def fix_c(results):
    rates, _ = refit_summaries(read(results, "fixC_L0"), read(results, "fixC_L05"))
    return rates.assign(question="Fix C", metric="rescue_rate", noise=rates.level,
                        estimate=rates.rescued_pct / 100, numerator=rates.n_rescued,
                        denominator=rates.n, denominator_unit="runs included by protocol").drop(columns="level")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--replay-fixa", action="store_true", help="Reproduce the 20 original seeded Fix A thinnings.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rep_path = OUTPUT_DIR / "x4_fixa_replicates.csv"
    if args.replay_fixa and Path.cwd() != STUDY_DIR:
        parser.error("--replay-fixa must be run from new_study/ for the original Fix A loader")
    replicates = replay_fixa() if args.replay_fixa else pd.read_csv(rep_path, float_precision="round_trip")
    ratios = fix_a(OUTPUT_DIR, replicates)
    inference, archive = h1_h3(OUTPUT_DIR)
    survival = survival_by_scale(OUTPUT_DIR, archive)
    rescue = fix_c(OUTPUT_DIR)
    stats = pd.concat([inference, ratios, rescue, survival], ignore_index=True).assign(analysis=LABEL)
    stats.to_csv(args.out / "x4_stats.csv", index=False)
    if args.replay_fixa:
        replicates.to_csv(args.out / rep_path.name, index=False)

    ci_fields = ["estimate", "ci_low", "ci_high", "valid_bootstraps"]
    rescue_view = rescue.loc[rescue.protocol.eq("best_all"), ["noise", "category", "steps", "n", "n_rescued", "rescued_pct"]]
    report = (
        "EXPLORATORY X4 statistical sensitivity\n"
        "Intervals are 95% percentile bootstrap intervals with 2,000 draws and seed 0. "
        "H1 and H3 resample whole source flies with all their eligible units or starts; the pooled "
        "point estimators are the original unit median and start-level AUC. Intervals based on four "
        "source clusters are a sensitivity analysis. Per-fly points are included in the CSV.\n\n"
        + inference.loc[inference.source_fly.eq("pooled"), ["question", "metric", "n", "n_clusters", *ci_fields]].to_string(index=False)
        + "\n\nFix A pairs and floors were replayed with the original 20 seeded draws and verified "
        "against every saved pair-distance summary and replicate floor. The bootstrap resamples "
        "joint replicate IDs and takes the smallest between-fly mean excess within each draw. "
        "The reference pair shown is the smallest in the point estimate.\n\n"
        + ratios[["comparison", "reference_pair", *ci_fields]].to_string(index=False)
        + "\n\nFix C best validation-selected refit. Rescue means test error <30°. "
        "Failed test runs remain in the denominator after validation selection. The CSV includes all protocols.\n\n"
        + rescue_view.to_string(index=False)
        + "\n\nH1 drift fits use bump-intact starts. Survival is shown for all starts "
        "and for the H1-eligible subset after control-loss and divergence exclusions.\n\n"
        + survival[["scale", "n_units_fit", "median_r", "median_slope", "n_starts", "n_eligible", "n_intact",
                    "survival_all", "survival_h1_eligible", "saved_source"]].to_string(index=False)
        + "\n"
    )
    (args.out / "x4_summary.txt").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
