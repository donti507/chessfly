"""EXPLORATORY post-hoc diagnosis of failed H2.

The linearity curve reuses the H1 frozen source rings, gains, maps, and
baseline subtraction. Fits are computed per source network × target across
intact starts and then summarized by medians, as in H1. The loss percentage
uses all cued starts, with an H1-screened percentage also recorded.

The outcome split uses the actual Fix C refitted target dynamics and maps
cue inputs, biases, and readout from the source onto the target. Bump loss
uses the check 1b amplitude criterion relative to the end of the cue. Drift
is the absolute wrapped displacement from the decoded post-cue heading at
step 200. Absolute error relative to the instructed cue is also reported.
Both error outcomes use intact starts only. Predictor and baseline scores
come from the committed H2 CSV. The independent model fit is unchanged.

For the self-consistent diagnostic, settle each refitted target for 300 steps
past the cue. Replace the projected speed with the measured intrinsic heading
change over five steps divided by five, and reuse the check 1c integrator.
Report correlations against the archived Fix C test200.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from confirm_h1_h3 import (
    FLIES, NETWORK_DIR, N_HEADINGS, OUTPUT_DIR, PARAMETERS, analyze_target, clean_rings,
    follow_bump, load_maps, load_wirings, regression, settle_ring, simulate_relative,
    target_in_source_order, transplant_indices,
)
from confirm_h2 import METRICS, correlations, read_refits
from drift_check1 import CUE_STEPS, LONG_STEPS, advance, read_heading, wrap
from drift_check1c import LOCAL_STEPS
import matplotlib.pyplot as plt


LABEL = "EXPLORATORY"
SCALES = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


def linearity(wirings, counts, maps, params_path):
    frames = []
    for ring in clean_rings(wirings, params_path):
        for target, (weights, _, _) in wirings.items():
            if target == ring.source:
                continue
            indices = target_in_source_order(maps, counts, ring.source, target)
            if indices is not None:
                frames.append(analyze_target(ring, target, weights[np.ix_(indices, indices)], SCALES))
        print(f"{LABEL} linearity processed {ring.network}", flush=True)
    results = pd.concat(frames, ignore_index=True)
    rows = []
    for scale, group in results.groupby("scale"):
        eligible = group.loc[~(group["control_lost200"] | group["diverged"])]
        intact = eligible.loc[~eligible["bump_lost200"]]
        fits = np.asarray([
            regression(unit["predicted_change200"].to_numpy(), unit["observed_change200"].to_numpy())
            for _, unit in intact.groupby(["network", "target"])
        ]).reshape(-1, 2)
        valid = fits[np.isfinite(fits).all(axis=1)]
        r, slope = np.median(valid, axis=0) if len(valid) else (np.nan, np.nan)
        rows.append(dict(
            scale=scale, median_r=r, median_slope=slope, n_units_fit=len(valid),
            n_starts=len(group), n_lost=group["bump_lost200"].sum(),
            pct_bump_lost=100 * group["bump_lost200"].mean(),
            n_control_lost=group["control_lost200"].sum(), n_diverged=group["diverged"].sum(),
            n_eligible=len(eligible), n_intact=len(intact),
            pct_bump_lost_h1_eligible=100 * eligible["bump_lost200"].mean(),
        ))
    return pd.DataFrame(rows)


def plot_linearity(table, path):
    fig, axis = plt.subplots(figsize=(7.1, 4.3), layout="constrained")
    loss_axis = axis.twinx()
    r, = axis.plot(table["scale"], table["median_r"], "o-", color="#245b97", label="Median Pearson r")
    slope, = axis.plot(table["scale"], table["median_slope"], "s--", color="#267465", label="Median slope")
    loss, = loss_axis.plot(table["scale"], table["pct_bump_lost"], "^:", color="#a14628", label="Bump lost")
    axis.set(title="EXPLORATORY — H2 post-hoc linearity diagnosis",
             xlabel="Fraction of the transplant weight change (s)", ylabel="Fit across intact starts")
    loss_axis.set(ylabel="Bump lost (% of all starts)", ylim=(0, 100))
    loss_axis.tick_params(axis="y", labelcolor=loss.get_color())
    loss_axis.yaxis.label.set_color(loss.get_color())
    axis.set_xlim(0, 1.03)
    axis.set_xticks(np.linspace(0, 1, 6))
    axis.grid(axis="y", alpha=0.25)
    axis.legend(handles=[r, slope, loss], loc="best", frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def outcome_starts(weights, bias, cue_bias, epg, readout, offset, cue_headings):
    states = np.zeros_like(cue_bias)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(CUE_STEPS):
            states = advance(states, weights, cue_bias)
        initial_heading, initial_amp = read_heading(states, epg, readout, offset)
        empty = np.empty((0, *weights.shape), dtype=weights.dtype)
        _, _, endpoints = simulate_relative(states, initial_heading, weights, empty, bias, epg, readout, offset)
        _, change, _, lost = endpoints[LONG_STEPS]
        cue_error = np.abs(wrap(initial_heading + change - cue_headings))
    valid = ~lost & np.isfinite(change) & np.isfinite(cue_error)
    return pd.DataFrame(dict(
        start=np.arange(len(cue_headings)), cue_heading_rad=cue_headings,
        initial_decoded_heading_rad=initial_heading, initial_bump_amplitude=initial_amp,
        bump_lost=~valid, outcome=np.where(valid, "drifted", "bump_lost"),
        drift200_rad=np.where(valid, np.abs(change), np.nan),
        cue_error200_rad=np.where(valid, cue_error, np.nan),
    ))


def intrinsic_prediction(weights, bias, cue_bias, epg, readout, offset, cue_headings):
    with np.errstate(over="ignore", invalid="ignore"):
        states, theta, _ = settle_ring(weights, bias, cue_bias, epg, readout, offset, cue_headings)
        final = states
        for _ in range(LOCAL_STEPS):
            final = advance(final, weights, bias)
        next_theta, _ = read_heading(final, epg, readout, offset)
        speed = wrap(next_theta - theta) / LOCAL_STEPS
    finite = np.isfinite(states).all(axis=1) & np.isfinite(final).all(axis=1)
    speed[~finite] = np.nan
    good = np.isfinite(theta) & np.isfinite(speed)
    n_knots = len(np.unique(theta[good] % (2 * np.pi)))
    predicted = follow_bump(theta[good], speed[good])
    valid = np.isfinite(predicted)
    return dict(
        n_ring_starts=len(theta), n_valid_speeds=int(good.sum()), n_speed_knots=n_knots,
        n_predicted_starts=int(valid.sum()),
        own_ring_predicted_drift200_rad=np.abs(predicted[valid]).mean() if valid.any() else np.nan,
    )


def analyze_refits(wirings, counts, maps, params_path, h2_path, gains_path):
    h2 = pd.read_csv(h2_path).set_index(["network", "target"], verify_integrity=True)
    eligible = h2.loc[h2["status"] == "ok"]
    refits = read_refits(gains_path)
    with np.load(params_path, allow_pickle=False) as archive:
        indices = {network: index for index, network in enumerate(archive["conds"])}
        parameters = {key: archive[key] for key in PARAMETERS if key != "g_neuron"}
    cue_headings = np.linspace(-np.pi, np.pi, N_HEADINGS + 1, dtype=np.float32)[:-1]
    cue = np.column_stack((np.cos(cue_headings), np.sin(cue_headings), np.ones_like(cue_headings)))

    starts, outcome_rows, intrinsic_rows = [], [], []
    for (network, target), h2_row in eligible.iterrows():
        refit = refits.loc[(network, target)]
        source = h2_row["source"]
        normalized, groups, _ = wirings[target]
        n = len(groups)
        gains = refit["gain"][:n]
        mapping = transplant_indices(maps, counts, source, target)
        if (mapping is None or refit["source"] != source or refit["status"] != "ok"
                or int(refit["target_n"]) != n or len(gains) != n or not np.isfinite(gains).all()
                or not np.isclose(refit["test200"], h2_row["test200"], rtol=1e-7, atol=1e-8)):
            raise ValueError(f"{LABEL}: H2 inputs disagree for {network} → {target}")
        i = indices[network]
        er, pen, epg = groups == "ER", groups == "PEN", groups == "EPG"
        weights = normalized * np.exp(gains)[:, None]
        bc, bv = parameters["bc"][i, mapping], parameters["bv"][i, mapping]
        bias = bc * er + bv * pen
        cue_bias = (cue @ parameters["Wc"][i][:, mapping] + bc) * er + bv * pen
        readout, offset = parameters["R"][i, mapping][epg], parameters["r"][i]
        args = weights, bias, cue_bias, epg, readout, offset, cue_headings
        metadata = {"network": network, "source": source, "source_fly": h2_row["source_fly"], "target": target}
        run = outcome_starts(*args)
        starts.append(run.assign(**metadata))
        outcome_rows.append(dict(
            **metadata, **{key: h2_row[key] for key in METRICS},
            n_starts=len(run), n_bump_lost=run["bump_lost"].sum(),
            n_bump_intact=(~run["bump_lost"]).sum(), fraction_bump_lost=run["bump_lost"].mean(),
            intact_mean_drift200_rad=run["drift200_rad"].mean(),
            intact_mean_cue_error200_rad=run["cue_error200_rad"].mean(),
        ))
        intrinsic_rows.append(dict(**metadata, test200_deg=refit["test200"], **intrinsic_prediction(*args)))
    print(f"{LABEL} simulated {len(outcome_rows)} H2 refits; {len(h2) - len(eligible)} H2 units ineligible", flush=True)
    return pd.concat(starts, ignore_index=True), pd.DataFrame(outcome_rows), pd.DataFrame(intrinsic_rows)


def by_source_fly(table):
    yield "pooled", table
    for fly in FLIES:
        yield fly, table.loc[table["source_fly"] == fly]


def summarize_correlations(outcomes, intrinsic):
    rows = []
    for source_fly, units in by_source_fly(outcomes):
        for outcome in ("intact_mean_drift200_rad", "fraction_bump_lost", "intact_mean_cue_error200_rad"):
            usable = units.loc[np.isfinite(units[[*METRICS, outcome]]).all(axis=1)]
            for predictor, rho in correlations(usable.rename(columns={outcome: "test200"})).items():
                rows.append(dict(diagnostic="outcome_split", source_fly=source_fly,
                                 outcome=outcome, predictor=predictor, n_units=len(usable), rho=rho))
    predictor, outcome = "own_ring_predicted_drift200_rad", "test200_deg"
    for source_fly, units in by_source_fly(intrinsic):
        usable = units.loc[np.isfinite(units[[predictor, outcome]]).all(axis=1)]
        rho = spearmanr(usable[predictor], usable[outcome]).statistic if (
            usable[predictor].nunique() > 1 and usable[outcome].nunique() > 1
        ) else np.nan
        rows.append(dict(diagnostic="self_consistent", source_fly=source_fly,
                         outcome=outcome, predictor=predictor, n_units=len(usable), rho=rho))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    print(f"{LABEL} post-hoc diagnosis of failed H2", flush=True)
    wirings = load_wirings()
    counts = {name: len(row[0]) for name, row in wirings.items()}
    maps = load_maps(NETWORK_DIR)
    params = OUTPUT_DIR / "stage4d_params.npz"
    curve = linearity(wirings, counts, maps, params)
    starts, outcomes, intrinsic = analyze_refits(
        wirings, counts, maps, params, OUTPUT_DIR / "confirm_h2.csv", OUTPUT_DIR / "refit_gains_L0.npz",
    )
    corrs = summarize_correlations(outcomes, intrinsic)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("linearity", curve), ("outcome_starts", starts), ("outcome_split", outcomes),
        ("self_consistent", intrinsic), ("correlations", corrs),
    ):
        table.insert(0, "analysis", LABEL)
        table.to_csv(args.out_dir / f"h2diag_{name}.csv", index=False)
    plot_linearity(curve, args.out_dir / "h2diag_linearity.png")
    print(f"\n{LABEL} linearity curve, median fits on intact starts")
    columns = ["scale", "median_r", "median_slope", "n_units_fit", "pct_bump_lost", "pct_bump_lost_h1_eligible"]
    print(curve[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n{LABEL} outcome split, pooled Spearman rho")
    print(corrs.loc[(corrs["diagnostic"] == "outcome_split") & (corrs["source_fly"] == "pooled"),
                    ["outcome", "predictor", "n_units", "rho"]].to_string(index=False))
    print(f"\n{LABEL} intrinsic drift vs archived test200, Spearman rho")
    print(corrs.loc[corrs["diagnostic"] == "self_consistent", ["source_fly", "n_units", "rho"]].to_string(index=False))
    print(f"{LABEL} refitted starts with bump loss: {starts['bump_lost'].sum()}/{len(starts)}")
    print(f"{LABEL} refitted rings without a finite prediction: "
          f"{intrinsic['own_ring_predicted_drift200_rad'].isna().sum()}/{len(intrinsic)}")


if __name__ == "__main__":
    main()
