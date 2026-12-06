"""Generate the v3 paper figures from archived results_v3 CSVs.

Usage from new_study/:
    python code/make_figures_v3.py [--font-dir /path/to/installed/Arial/fonts]

Only deterministic summaries of saved observations are calculated. The H1,
H3, Fix C and HB1 reference values are checked before any results or figures
are written. Fig. 1A is a blank panel for the hand-drawn schematic.
"""

import argparse
import io
import re
from contextlib import redirect_stdout
from itertools import combinations, product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

from confirm_h1_h3 import BASE, PRIMARY_SCALE, auc, report
from drift_check1 import regression


STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results_v3"
FIGURES = STUDY / "figures_v3"
DPI = 350
WIDTH_IN = 7.45
BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
INK, GRAY = "#18232B", "#5A6570"
COLORS = (BLUE, ORANGE, GREEN, PURPLE)
MARKERS = ("o", "s", "^", "D")
FLIES = ("mcns", "hemibrain", "fafb", "banc")
ADDENDUM_WIRINGS = (*FLIES, "fafb_buhmann")
VERSIONS = {
    "mcns": "Male CNS", "mcns_neuprint": "MCNS neuPrint", "mcns_v09": "MCNS v0.9",
    "hemibrain": "Hemibrain", "fafb": "FlyWire", "fafb_unfiltered": "FlyWire unfiltered",
    "fafb_buhmann": "FlyWire Buhmann", "banc": "BANC", "banc_v626": "BANC v626",
    "pooled": "Pooled",
}
PAIR_CLASSES = ("filtering", "synapse detector", "between flies")
PAIR_LABELS = ("Filtering", "Synapse\ndetector", "Between\nflies")
REFIT_KEY = ["source", "target", "seed", "level"]
WARM = ("orig", "long", "restart")
DRIFT_GROUPS = ["eps", "network", "draw"]
REQUIRED = {
    "addB_HB1": "source target d_deg row_type median_d_deg p_one_sided",
    "addB_HB2": "source target row_type pair_type integration_gain ou80_error_deg ou80_diverged_starts n_pairs n_pairs_gain_ge_0_80",
    "fixA_depth_matched": "source a b dist_mean dist_lo dist_hi",
    "glom_avg_distances": "a b averaged_dist_mean averaged_dist_lo averaged_dist_hi",
    "fixC_L0": "source target seed level protocol val test40 test200",
    "fixC_L05": "source target seed level protocol val test40 test200",
    "fixC_paired": "level category compare n median_gain_deg",
    "mech_test": "level perturb amp_ratio200 err200",
    "drift_check1b": "eps network draw full_linear_20 change20_sim bump_lost20 bump_lost20_unperturbed",
    "drift_check1c": "eps network draw follow_bump_200 full_linear_200 err200_sim bump_lost200 bump_lost200_unperturbed",
    "confirm_h1_h3": "source_fly scale network target control_lost200 diverged bump_lost200 predicted_change200 observed_change200 rho_max",
    "h2diag_linearity": "scale median_r pct_bump_lost",
    "fixB_stats": "test quantity value p note",
    "gap3_pathway_ratios": "version threshold pre_group post_group metric ratio_vs_mcns detection_corrected_ratio_vs_mcns",
    "gap4_noorman_D": "statistic fly_id D_rad2_s ci_low_rad2_s ci_high_rad2_s",
    "gap4_sensitivity": "rotation_threshold_deg_s forward_threshold_mm_s cohort median_D_rad2_s ci_low_rad2_s ci_high_rad2_s",
    "confirm_h2": "source_fly status test200 predicted_mean_abs200 wiring_distance delta_w_frobenius",
    "h3_auc_reconciliation": "row_definition scale spectral_radius_auc bump_loss_base_rate",
    "coarse_ring_pilot_fits": "version endpoint_error200_deg lambda1 lambda1_imag",
    "coarse_ring_pilot2_fits": "version error200_deg lambda1 lambda1_imag",
    "coarse_ring_pilot_drift": "scope scale r pct_bump_lost",
    "integration_pilot": "wiring seed sequence horizon_steps mean_wrapped_error_deg integration_gain",
    "integration_pilot2": "wiring seed sequence horizon_steps final_ou_error80_deg final_ou_integration_gain",
    "integration_pilot3_learning_curve": "wiring seed update integration_gain running_best_ou_error_deg",
}


def load_inputs():
    tables = {}
    for name, fields in REQUIRED.items():
        path = RESULTS / f"{name}.csv"
        table = pd.read_csv(path, float_precision="round_trip")
        missing = sorted(set(fields.split()) - set(table.columns))
        if missing:
            raise ValueError(f"{path.name} is missing {', '.join(missing)}")
        tables[name] = table
    return tables


def h1_summary(trajectories):
    # Call the original report on H1's primary scale only. This uses the
    # original per-unit fitting and aggregation without invoking its H3 bootstrap.
    buffer = io.StringIO()
    with pd.option_context("display.precision", 16), redirect_stdout(buffer):
        report(trajectories.loc[trajectories.scale.eq(PRIMARY_SCALE)], [])
    lines = buffer.getvalue().splitlines()
    first = next(i for i, line in enumerate(lines) if line.lstrip().startswith("source_fly"))
    last = next(i for i, line in enumerate(lines) if line.startswith("H1 source flies"))
    table = pd.read_csv(io.StringIO("\n".join(lines[first:last])), sep=r"\s+")
    exact = tuple(table.set_index("source_fly").loc["pooled", ["median_r", "median_slope"]])
    if tuple(round(v, 3) for v in exact) != (0.842, 0.892):
        raise ValueError(f"H1 pooled r and slope are {exact}, expected 0.842 and 0.892 at three decimals")
    return table


def h3_roc(trajectories):
    eligible = trajectories.loc[trajectories.scale.eq(0.05) & ~trajectories.control_lost200
                                & ~trajectories.diverged & np.isfinite(trajectories.rho_max)]
    outcomes = eligible.bump_lost200.to_numpy(dtype=bool)
    area = auc(outcomes, eligible.rho_max.to_numpy())
    if round(area, 3) != 0.675:
        raise ValueError(f"H3 AUC is {area}, expected 0.675 at three decimals")
    # Advance both cumulative counts at a tie before adding the ROC point.
    groups = eligible.groupby("rho_max").bump_lost200.agg(["sum", "size"]).sort_index(ascending=False)
    positives = int(outcomes.sum())
    negatives = len(outcomes) - positives
    tpr = np.r_[0, groups["sum"].cumsum().to_numpy() / positives]
    fpr = np.r_[0, (groups["size"] - groups["sum"]).cumsum().to_numpy() / negatives]
    roc_area = ((tpr[1:] + tpr[:-1]) * np.diff(fpr) / 2).sum()
    if not np.isclose(roc_area, area, rtol=0, atol=1e-12):
        raise ValueError(f"H3 ROC area {roc_area} disagrees with the original AUC {area}")
    return pd.DataFrame(dict(scale=0.05, threshold=np.r_[np.inf, groups.index],
                             false_positive_rate=fpr, true_positive_rate=tpr,
                             auc=area, n_positive=positives, n_negative=negatives))


def refit_pair_class(source, target):
    if source == target:
        raise ValueError(f"Unexpected own-wiring row in Fix C: {source}")
    if BASE.get(source, source) != BASE.get(target, target):
        return "between flies"
    if "fafb_buhmann" in (source, target):
        return "synapse detector"
    return "filtering"


def best_refit(data, protocols, label):
    candidates = data.loc[data.protocol.isin(protocols)].dropna(subset=["val"])
    return candidates.loc[candidates.groupby(REFIT_KEY).val.idxmin()].assign(protocol=label)


def refit_summaries(clean, noisy):
    data = pd.concat([clean, noisy], ignore_index=True)
    data["category"] = [refit_pair_class(a, b) for a, b in zip(data.source, data.target)]
    selected = [best_refit(data, WARM, "best_warm"), best_refit(data, (*WARM, "cold"), "best_all")]
    data = pd.concat([data, *selected], ignore_index=True)
    groups = ["level", "category", "protocol"]
    rows = []
    for (level, category, protocol), group in data.groupby(groups):
        n = len(group[REFIT_KEY].drop_duplicates())
        if len(group) != n:
            raise ValueError(f"Duplicate outcomes for Fix C protocol {protocol} and noise {level}")
        for steps in (40, 200):
            rescued = int(group[f"test{steps}"].lt(30).sum())
            rows.append((level, category, protocol, steps, n, rescued, 100 * rescued / n))
    rates = pd.DataFrame(rows, columns=[*groups, "steps", "n", "n_rescued", "rescued_pct"])
    view = rates.loc[rates.level.eq(0.5) & rates.protocol.eq("best_all")]
    observed = view.pivot(index="steps", columns="category", values="rescued_pct").loc[
        [40, 200], list(PAIR_CLASSES)
    ].round().astype(int).to_numpy().tolist()
    if observed != [[92, 75, 55], [67, 25, 12]]:
        raise ValueError(f"Fix C noise-0.5 rescue rates are {observed}, expected [[92, 75, 55], [67, 25, 12]]")
    spread = (data.loc[data.protocol.isin(("orig", "best_all"))]
              .groupby(["level", "source", "target", "protocol"]).test40
              .agg(n_seed_errors="count", min_error_deg="min", max_error_deg="max").reset_index())
    spread["seed_spread_deg"] = (spread.max_error_deg - spread.min_error_deg).where(spread.n_seed_errors >= 2)
    return rates, spread


def fixc_paired_check(noisy, saved):
    noisy = noisy.loc[noisy.level.eq(0.5)].copy()
    noisy["category"] = [refit_pair_class(a, b) for a, b in zip(noisy.source, noisy.target)]
    key = [*REFIT_KEY, "category"]
    warm = best_refit(noisy, WARM, "best_warm")
    cold = noisy.loc[noisy.protocol.eq("cold")]
    orig = noisy.loc[noisy.protocol.eq("orig")]
    data = pd.concat([orig, warm, cold], ignore_index=True)
    wide = data.pivot(index=key, columns="protocol", values=["test40", "test200"])
    matched_keys = pd.MultiIndex.from_frame(warm[key]).intersection(pd.MultiIndex.from_frame(cold[key]))
    labels = dict(zip(PAIR_CLASSES, ("2 same fly: filtering", "3 same fly: synapse detector", "4 different flies")))
    archived = saved.loc[saved.level.eq(0.5)].set_index(["category", "compare"])
    rows = []
    for category, group in wide.groupby(level="category"):
        # The archive compares each method to orig at 40 steps, on finite pairs.
        for protocol in ("best_warm", "cold"):
            delta = (group["test40"]["orig"] - group["test40"][protocol]).dropna()
            check = archived.loc[(labels[category], f"orig - {protocol}")]
            if len(delta) != check.n or not np.isclose(delta.median(), check.median_gain_deg, rtol=0, atol=1e-8):
                raise ValueError(f"Fix C paired archive disagrees with L05 for {category}, orig - {protocol}")
        matched = group.loc[group.index.isin(matched_keys)]
        for steps in (40, 200):
            errors = matched[f"test{steps}"]
            delta = (errors.best_warm - errors.cold).dropna()
            rows.append(dict(category=category, steps=steps, n_matched=len(errors),
                             n_warm_rescued=int(errors.best_warm.lt(30).sum()),
                             n_cold_rescued=int(errors.cold.lt(30).sum()),
                             n_both_finite=len(delta), median_warm_minus_cold_deg=delta.median()))
    return pd.DataFrame(rows)


def wrapped_drift_rows(data, predicted, observed, lost, also_finite=()):
    # Each archived network has passed the own-wiring screen in 1b.
    networks = data.network.str.rsplit("|", n=1).str[-1]
    if data.network.nunique() != 18 or not networks.eq("0.0").all():
        raise ValueError("Fig 5 drift panels require the 18 screened clean networks")
    intact = data.loc[~(data[lost] | data[f"{lost}_unperturbed"])]
    # Check 1c requires both predictors and the outcome to be finite.
    finite = np.isfinite(intact[[predicted, observed, *also_finite]]).all(axis=1)
    selected = intact.loc[finite, [*DRIFT_GROUPS, predicted, observed]].rename(
        columns={predicted: "predicted_rad", observed: "simulated_rad"}
    )
    angles = ["predicted_rad", "simulated_rad"]
    selected[angles] = np.pi - np.remainder(np.pi - selected[angles], 2 * np.pi)
    return selected


def drift_fits(rows):
    fits = []
    for (eps, network, draw), group in rows.groupby(DRIFT_GROUPS):
        r, slope = regression(group.predicted_rad.to_numpy(), group.simulated_rad.to_numpy())
        fits.append((eps, network, draw, r, slope))
    per_network = (pd.DataFrame(fits, columns=[*DRIFT_GROUPS, "r", "slope"])
                   .groupby(["eps", "network"])[["r", "slope"]].median())
    return per_network.groupby(level="eps").median().join(rows.groupby("eps").size().rename("n_starts"))


def drift_panel_data(short, long):
    short = wrapped_drift_rows(short.loc[short.eps.eq(0.01)], "full_linear_20", "change20_sim", "bump_lost20")
    long = wrapped_drift_rows(long, "follow_bump_200", "err200_sim", "bump_lost200", ("full_linear_200",))
    a, b = drift_fits(short), drift_fits(long)
    if len(a) != 1 or tuple(a.loc[0.01, ["r", "slope"]].round(2)) != (0.98, 1.01):
        raise ValueError(f"Fig 5A does not reproduce the archived 1% full-linear fit:\n{a}")
    expected_eps = [0.0025, 0.005, 0.01, 0.02]
    spread = b[["r", "slope"]].agg(["min", "max"]).round(2)
    if list(b.index) != expected_eps or spread.to_numpy().tolist() != [[0.84, 0.89], [0.87, 0.93]]:
        raise ValueError(f"Fig 5B does not reproduce the archived follow-the-bump fit range:\n{b}")
    fits = pd.concat([a.assign(panel="A"), b.assign(panel="B")]).reset_index()
    return short, long, fits


def addendum_b_summaries(hb1, hb2):
    pairs = hb1.loc[hb1.row_type.eq("unordered_pair"), ["source", "target", "d_deg"]].copy()
    expected = {frozenset(pair) for pair in combinations(ADDENDUM_WIRINGS, 2)}
    observed = {frozenset(pair) for pair in zip(pairs.source, pairs.target)}
    if len(pairs) != len(expected) or observed != expected or not np.isfinite(pairs.d_deg).all():
        raise ValueError("HB1 requires a finite saved effect for each of the ten unordered pairs")

    effects = pairs.d_deg.to_numpy()
    signs = np.asarray(list(product((-1, 1), repeat=len(effects))))
    # The committed HB1 test uses the mean for its one-sided statistic.
    p = float(((signs * effects).mean(axis=1) >= effects.mean() - 1e-12).mean())
    median = float(np.median(effects))
    if (round(median, 3), round(p, 3)) != (0.759, 0.378):
        raise ValueError(f"HB1 median d and p are {median:.9f} and {p:.9f}. Expected 0.759 and 0.378.")
    saved_test = hb1.loc[hb1.row_type.eq("test"), ["median_d_deg", "p_one_sided"]].to_numpy()
    if saved_test.shape != (1, 2) or not np.allclose(saved_test[0], (median, p), rtol=0, atol=1e-6):
        raise ValueError("Saved HB1 test values disagree with the summary of the unordered pairs")
    test = pd.DataFrame([dict(n_unordered_pairs=len(pairs), median_d_deg=median, p_one_sided=p)])

    pairs["pair_type"] = np.where(pairs.source.map(lambda v: BASE.get(v, v)).eq(
        pairs.target.map(lambda v: BASE.get(v, v))), "within_fly", "between_fly")
    pairs = pairs.sort_values("d_deg", ascending=False, ignore_index=True)

    columns = ["source", "target", "pair_type", "integration_gain", "ou80_error_deg", "ou80_diverged_starts"]
    gains = hb2.loc[hb2.row_type.eq("ordered_pair"), columns].copy()
    ordered_expected = {pair for pair in product(ADDENDUM_WIRINGS, repeat=2) if pair[0] != pair[1]}
    if len(gains) != len(ordered_expected) or set(zip(gains.source, gains.target)) != ordered_expected:
        raise ValueError("HB2 requires one saved row for each of the twenty ordered pairs")
    gains["gain_available"] = np.isfinite(gains.integration_gain)
    gains["gain_ge_0_80"] = gains.gain_available & gains.integration_gain.ge(0.80)
    counts = ["n_pairs", "n_pairs_gain_ge_0_80"]
    strata = gains.groupby("pair_type").agg(
        n_pairs=("gain_available", "size"), n_gains_available=("gain_available", "sum"),
        n_pairs_gain_ge_0_80=("gain_ge_0_80", "sum"),
    )
    saved = hb2.loc[hb2.row_type.eq("fraction")].set_index("pair_type").sort_index()
    if (strata.n_pairs.to_dict() != {"between_fly": 18, "within_fly": 2}
            or list(saved.index) != list(strata.index)
            or not np.array_equal(strata[counts].to_numpy(), saved[counts].to_numpy())):
        raise ValueError("Saved HB2 fractions disagree with the ordered-pair rows")
    strata["fraction_gain_ge_0_80"] = strata.n_pairs_gain_ge_0_80 / strata.n_pairs
    return pairs, test, gains, strata.reset_index()


def set_style(font_dir):
    if font_dir:
        for file in sorted(font_dir.iterdir()):
            if file.suffix.lower() in {".ttf", ".otf"}:
                font_manager.fontManager.addfont(file)
    font_manager.findfont(font_manager.FontProperties(family="Arial"), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRAY, "axes.linewidth": 0.7, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.cal": "Arial", "mathtext.sf": "Arial", "mathtext.tt": "Arial",
    })


def panels(rows, cols, height, **kwargs):
    return plt.subplots(rows, cols, figsize=(WIDTH_IN, height), layout="constrained", **kwargs)


def title(ax, letter, desc, exploratory=False):
    ax.set_title(f"{letter}  {desc}" + ("\n     EXPLORATORY" if exploratory else ""), loc="left", fontweight="bold")


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#DFE5E8", linewidth=0.6)
    ax.set_axisbelow(True)


def fig2(fixa, glom):
    joined = fixa.merge(glom, on=["a", "b"], validate="one_to_one", how="left")
    if joined.averaged_dist_mean.isna().any():
        raise ValueError("An archived Fix A pair has no saved glomerulus distance")
    fig, axes = panels(1, 2, 4.8, sharey=True)
    ypos = np.arange(len(joined))
    between = joined.source.eq("between flies").to_numpy()
    for ax, columns, label, name, exploratory in (
        (axes[0], ("dist_mean", "dist_lo", "dist_hi"), "A", "Fix A, neuron-level", False),
        (axes[1], ("averaged_dist_mean", "averaged_dist_lo", "averaged_dist_hi"), "B", "Glomerulus averages", True),
    ):
        mean, lo, hi = (joined[c].to_numpy() for c in columns)
        for mask, color, marker, group in [(~between, BLUE, "o", "Within fly"), (between, ORANGE, "s", "Between flies")]:
            ax.errorbar(mean[mask], ypos[mask], xerr=[mean[mask] - lo[mask], hi[mask] - mean[mask]],
                        fmt=marker, markersize=4, color=color, capsize=2, label=group)
        title(ax, label, name, exploratory)
        ax.set(xlabel="Depth-matched wiring-map distance", xlim=(0, 0.30))
        grid(ax, "x")
    axes[0].set_yticks(ypos, [f"{VERSIONS[a]} / {VERSIONS[b]}" for a, b in zip(joined.a, joined.b)])
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper right", frameon=False)
    return fig


def rescue_panel(ax, data, series):
    x = np.arange(len(PAIR_CLASSES))
    for i, (protocol, steps, name) in enumerate(series):
        subset = data.loc[data.protocol.eq(protocol) & data.steps.eq(steps)].set_index("category")
        values = subset.loc[list(PAIR_CLASSES), "rescued_pct"]
        ax.bar(x + (i - 0.5) * 0.30, values, width=0.28, color=COLORS[i], label=name)
    ax.set_xticks(x, PAIR_LABELS)
    ax.set(ylim=(0, 114), yticks=np.arange(0, 101, 25))
    grid(ax)
    ax.legend(loc="upper center", ncols=2, frameon=False, handlelength=0.8, columnspacing=0.8)


def fig3(rates):
    fig, axes = panels(1, 3, 3.45, sharey=True)
    data = rates.loc[rates.level.eq(0.5)]
    title(axes[0], "A", "Best warm or cold refit", True)
    rescue_panel(axes[0], data, [("best_all", 40, "40 steps"), ("best_all", 200, "200 steps")])
    for i, steps in enumerate((40, 200), start=1):
        title(axes[i], "BC"[i - 1], f"{steps} steps · warm vs cold", True)
        rescue_panel(axes[i], data, [("best_warm", steps, "Best warm"), ("cold", steps, "Cold")])
    axes[0].set_ylabel("Rescued at noise 0.5 (%)\nHeading error < 30°")
    return fig


def fig4(data):
    fig, axes = panels(1, 2, 3.4, sharex=True, sharey=True)
    for ax, letter, perturbation, name in zip(
        axes, "AB", ("uniform x1.01", "cell-type gains 1% sd"), ("Uniform weight increase of 1%", "Cell-type gain noise of 1%")
    ):
        title(ax, letter, name, True)
        selected = data.loc[data.perturb.eq(perturbation)]
        n_missing = int((~np.isfinite(selected.amp_ratio200)).sum())
        for (level, group), color, marker in zip(selected.groupby("level"), COLORS, MARKERS):
            visible = group.loc[group.amp_ratio200.gt(0) & np.isfinite(group.amp_ratio200)]
            ax.scatter(visible.amp_ratio200, visible.err200, s=12, color=color, marker=marker, alpha=0.75,
                       linewidths=0, label=f"Training noise {level:g}")
        ax.axvspan(0.5, 2, color="#E5EEF4", zorder=0)
        for boundary in (0.5, 2):
            ax.axvline(boundary, color=GRAY, linewidth=0.8, linestyle=":")
        ax.set(xscale="log", xlabel="Bump amplitude ratio", ylim=(0, 180))
        ax.text(0.5, 0.96, "Intact range", transform=ax.get_xaxis_transform(), va="top", fontsize=8)
        ax.text(0.98, 0.04, f"Amplitude unavailable for {n_missing} rows", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color=GRAY)
        grid(ax)
    axes[0].set_ylabel("200-step heading error (°)")
    axes[1].legend(loc="upper right", frameon=False)
    return fig


def prediction_scatter(ax, data, annotation):
    limit = np.pi
    ax.plot([-limit, limit], [-limit, limit], linestyle="--", linewidth=0.8, color=GRAY)
    ax.scatter(data.predicted_rad, data.simulated_rad, s=3, color=BLUE, alpha=0.20,
               linewidths=0, rasterized=True)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="Predicted change (rad)",
           ylabel="Simulated change (rad)", aspect="equal")
    ax.text(0.04, 0.96, annotation, transform=ax.transAxes, ha="left", va="top", fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=2))
    grid(ax, "both")


def fig5(short, long, fits, h1):
    fig, axes = panels(1, 3, 3.1)
    title(axes[0], "A", "20-step linear response", True)
    a = fits.loc[fits.panel.eq("A")].iloc[0]
    prediction_scatter(axes[0], short, f"1% gain noise\nMedian r = {a.r:.2f}\nMedian slope = {a.slope:.2f}")
    title(axes[1], "B", "200-step drift prediction", True)
    b = fits.loc[fits.panel.eq("B")]
    prediction_scatter(axes[1], long, f"0.25–2% gain noise\nMedian r = {b.r.min():.2f}–{b.r.max():.2f}"
                       f"\nMedian slope = {b.slope.min():.2f}–{b.slope.max():.2f}")
    ax = axes[2]
    title(ax, "C", "H1, real perturbations")
    labels = (*FLIES, "pooled")
    r = h1.set_index("source_fly").loc[list(labels), "median_r"]
    ax.axvline(0.8, color=GRAY, linewidth=0.9, linestyle="--")
    ax.text(0.793, 0.97, "0.80", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=8)
    ax.scatter(r, np.arange(len(r)), color=[*COLORS, INK], s=24, zorder=3)
    ax.set_yticks(np.arange(len(r)), [VERSIONS[key] for key in labels])
    ax.invert_yaxis()
    ax.set(xlim=(0.7, 1.0), xlabel="Median Pearson r at s = 0.02")
    grid(ax, "x")
    return fig


def fig6(linearity, roc):
    fig, (ax, roc_ax) = panels(1, 2, 3.6)
    title(ax, "A", "Transplant-scale sweep", True)
    loss = ax.twinx()
    loss.spines.right.set_visible(True)
    fit_line, = ax.plot(linearity.scale, linearity.median_r, "o-", color=BLUE, label="Median r", markersize=4)
    loss_line, = loss.plot(linearity.scale, linearity.pct_bump_lost, "s--", color=ORANGE,
                           label="Bump loss", markersize=4)
    ax.set(xlabel="Transplant scale s", ylabel="Median r, intact starts", ylim=(0.68, 0.96))
    loss.set(ylabel="Bump loss, all starts (%)", ylim=(0, 100))
    loss.yaxis.label.set_color(ORANGE)
    loss.tick_params(axis="y", labelcolor=ORANGE)
    grid(ax)
    ax.legend(handles=[fit_line, loss_line], loc="upper right", frameon=False)
    title(roc_ax, "B", "H3, bump-loss prediction")
    roc_ax.plot([0, 1], [0, 1], linestyle="--", color=GRAY, linewidth=0.8)
    roc_ax.plot(roc.false_positive_rate, roc.true_positive_rate, color=BLUE, linewidth=1.5,
                label=f"AUC = {roc.auc.iat[0]:.3f}")
    roc_ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="False-positive rate", ylabel="True-positive rate")
    roc_ax.legend(loc="lower right", frameon=False)
    grid(roc_ax, "both")
    return fig


def fig7(pairs, test, gains, strata):
    fig, (effect, gain) = panels(1, 2, 4.05, width_ratios=(1.15, 1))
    stats = test.iloc[0]
    title(effect, "A", f"HB1 · median d = {stats.median_d_deg:.3f}°, p = {stats.p_one_sided:.3f}")
    effect.axvline(0, color=GRAY, linewidth=0.8)
    effect.axvline(10, color=GRAY, linewidth=0.9, linestyle="--")
    effect.text(10, 0.98, "10° criterion", transform=effect.get_xaxis_transform(),
                ha="center", va="top", fontsize=8)
    ypos = np.arange(1, len(pairs) + 1)
    for pair_type, label, color, marker in (("within_fly", "Within fly", ORANGE, "s"),
                                             ("between_fly", "Between flies", BLUE, "o")):
        group = pairs.pair_type.eq(pair_type)
        effect.scatter(pairs.loc[group, "d_deg"], ypos[group], s=26, color=color, marker=marker,
                       label=label, zorder=3)
    effect.set_yticks(ypos, [f"{VERSIONS[a]} / {VERSIONS[b]}" for a, b in zip(pairs.source, pairs.target)])
    effect_limit = max(45, 10 * np.ceil(pairs.d_deg.abs().max() / 10))
    effect.set(xlabel="Hold-trained − integration-trained error (°)",
               ylim=(len(pairs) + 0.65, -0.25), xlim=(-effect_limit, effect_limit),
               xticks=[-40, -20, 0, 10, 20, 40])
    grid(effect, "x")
    effect.legend(loc="lower right", frameon=False, handletextpad=0.3)

    title(gain, "B", "HB2 · Transferred gain")
    gain.axvline(0, color=GRAY, linewidth=0.8)
    labels = []
    strata = strata.set_index("pair_type")
    for i, (pair_type, label, color, marker) in enumerate((
        ("within_fly", "Within fly", ORANGE, "s"), ("between_fly", "Between flies", BLUE, "o"),
    )):
        group = gains.loc[gains.pair_type.eq(pair_type) & gains.gain_available]
        counts = strata.loc[pair_type]
        labels.append(f"{label}\n{int(counts.n_pairs_gain_ge_0_80)}/{int(counts.n_pairs)} reach 0.80")
        gain.scatter(group.integration_gain, i + np.linspace(-0.21, 0.21, len(group)),
                     s=24, color=color, marker=marker)
    gain.set_yticks(range(len(labels)), labels)
    limit = max(0.06, np.ceil(gains.loc[gains.gain_available, "integration_gain"].abs().max() * 100 + 1) / 100)
    gain.set(xlabel="Integration gain (seed average)", xlim=(-limit, limit), ylim=(1.58, -0.53))
    for row in gains.loc[~gains.gain_available].itertuples():
        gain.text(0.03, 0.04, f"Gain unavailable · {VERSIONS[row.source]} to {VERSIONS[row.target]}",
                  transform=gain.transAxes, ha="left", va="bottom", fontsize=8, color=GRAY)
    grid(gain, "x")
    return fig


def fig_s1(spread):
    fig, axes = panels(1, 2, 3.55, sharey=True)
    for ax, level, letter in zip(axes, (0.0, 0.5), "AB"):
        title(ax, letter, f"Training noise {level:g}", True)
        for i, method in enumerate(("orig", "best_all")):
            y = spread.loc[spread.level.eq(level) & spread.protocol.eq(method), "seed_spread_deg"].dropna()
            x = i + np.linspace(-0.15, 0.15, len(y))
            ax.scatter(x, y, color=COLORS[i], marker=MARKERS[i], s=14, alpha=0.72, linewidths=0)
        ax.axhline(40, color=GRAY, linestyle="--", linewidth=0.8)
        ax.set_xticks([0, 1], ["Original", "Best validation refit"])
        ax.set(xlim=(-0.45, 1.45), ylim=(0, None))
        grid(ax)
    axes[0].set_ylabel("40-step error range across seeds (°)")
    return fig


def fixb_label(row):
    if row.test.startswith("1a"):
        return "Distance–refit ρ, ordered pairs"
    if row.test.startswith("1b"):
        return "Distance–refit ρ, unordered permutation"
    if row.test.startswith("1c"):
        return "Distance–refit ρ, block permutation"
    if row.test.startswith("1d"):
        return f"Distance–refit ρ, omit {VERSIONS[row.quantity.split()[-1]]}"
    if row.test.startswith("2 "):
        return "Detector minus between-fly median error"
    if row.test.startswith("3 "):
        return "Pairs favoring neuron gains" if "/" in row.value else "Mean fly-level log gain ratio"
    return "Noise vs. own error ρ" if "own error" in row.quantity else "Noise vs. 0.95× weight error ρ"


def fig_s2(data):
    fig, ax = panels(1, 1, 5.2)
    title(ax, "A", "Fix B, dependence-aware statistics", True)
    ax.set_axis_off()
    records = []
    for row in data.itertuples():
        value = row.value
        if row.test.startswith("2 "):
            interval = re.search(r"CI (\[[^]]+\])", row.note)
            if interval is None:
                raise ValueError("Missing saved Fix B pipeline–fly interval")
            value = f"{value}° {interval[1]}"
        p = "—" if pd.isna(row.p) else ("<0.0001" if row.p == 0 else f"{row.p:.4f}")
        records.append([fixb_label(row), value, p])
    table = ax.table(cellText=records, colLabels=["Test", "Estimate", "p"], cellLoc="left",
                     colLoc="left", colWidths=[0.61, 0.25, 0.14], bbox=(0, 0.01, 1, 0.96))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor("#E3EDF4" if row == 0 else ("#F2F5F7" if row % 2 == 0 else "white"))
        if row == 0:
            cell.set_text_props(weight="bold")
    return fig


def fig_s3(data):
    groups = ("EPG", "PEN_a", "PEN_b", "PEG", "Delta7", "ER")
    names = {"PEN_a": "PEN-a", "PEN_b": "PEN-b", "Delta7": "Δ7"}
    pathways = [(pre, post) for pre in groups for post in groups]
    chosen = data.loc[data.threshold.eq("ge_5") & data.metric.eq("synapses")
                      & data.pre_group.isin(groups) & data.post_group.isin(groups)]
    versions = tuple(key for key in VERSIONS if key != "pooled")
    fig, axes = panels(1, 2, 9.0, sharey=True)
    cmap = LinearSegmentedColormap.from_list("ratios", [ORANGE, "#FFFDFC", BLUE])
    cmap.set_bad("#DCE0E3")
    for ax, letter, label, col in zip(axes, "AB", ("Raw ratios", "Detection-corrected ratios"),
                                    ("ratio_vs_mcns", "detection_corrected_ratio_vs_mcns")):
        mat = chosen.pivot(index=["pre_group", "post_group"], columns="version", values=col)
        matrix = mat.loc[pathways, list(versions)].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log2(matrix)
        # Zero is a low observed ratio. Gray is reserved for undefined values.
        ratio = np.where(matrix == 0, -3, ratio)
        img = ax.imshow(ratio, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2))
        ax.set_xticks(np.arange(len(versions)), [VERSIONS[v] for v in versions], rotation=60, ha="right")
        title(ax, letter, label)
        for y in range(len(groups), len(pathways), len(groups)):
            ax.axhline(y - 0.5, color="white", linewidth=0.6)
    axes[0].set_yticks(np.arange(len(pathways)), [f"{names.get(a, a)} → {names.get(b, b)}" for a, b in pathways])
    colorbar = fig.colorbar(img, ax=axes, orientation="horizontal", shrink=0.48, pad=0.025,
                           extend="both", ticks=[-2, -1, 0, 1, 2])
    colorbar.set_ticklabels(["0.25×", "0.5×", "1×", "2×", "4×"])
    colorbar.set_label("Synapse-count ratio to male CNS, ≥5 synapses per edge (gray = undefined)")
    return fig


def fig_s4(data, sensitivity):
    fig, (ax, sens) = panels(1, 2, 4.0)
    title(ax, "A", "Darkness drift per fly")
    flies = data.loc[data.statistic.eq("fly")]
    median = data.loc[data.statistic.eq("median")].iloc[0]
    y = np.arange(len(flies))
    ax.scatter(flies.D_rad2_s, y, color=BLUE, s=22)
    ax.errorbar(median.D_rad2_s, len(flies), xerr=[[median.D_rad2_s - median.ci_low_rad2_s],
                                                 [median.ci_high_rad2_s - median.D_rad2_s]],
                fmt="s", color=ORANGE, markersize=4, capsize=3)
    ax.set_yticks(np.r_[y, len(flies)], [*flies.fly_id.astype(int).astype(str), "Median, 95% CI"])
    ax.invert_yaxis()
    ax.set(xlabel="Diffusion coefficient D (rad²/s)", ylabel="Fly ID", xlim=(0, None))
    grid(ax, "x")
    title(sens, "B", "Standing-threshold sensitivity", True)
    all_flies = sensitivity.loc[sensitivity.cohort.eq("all")]
    for (forward, group), color, marker in zip(all_flies.groupby("forward_threshold_mm_s"), COLORS, MARKERS):
        group = group.sort_values("rotation_threshold_deg_s")
        d = group.median_D_rad2_s
        sens.errorbar(group.rotation_threshold_deg_s, d, yerr=[d - group.ci_low_rad2_s, group.ci_high_rad2_s - d],
                      marker=marker, markersize=4, color=color, capsize=2, linewidth=0.8, label=f"{forward:g} mm/s")
    sens.set(xlabel="Rotation threshold (°/s)", ylabel="Median D (rad²/s)", xticks=[5, 10, 20], ylim=(0, None))
    sens.legend(title="Forward threshold", loc="upper right", frameon=False)
    grid(sens)
    return fig


def fig_s5(data):
    fig, axes = panels(1, 3, 3.25, sharey=True)
    visible = data.loc[data.status.eq("ok")]
    for ax, letter, x, name, label in zip(
        axes, "ABC", ("predicted_mean_abs200", "wiring_distance", "delta_w_frobenius"),
        ("Drift predictor", "Wiring baseline", "Weight difference baseline"),
        ("Predicted drift (rad)", "Wiring-map distance", "ΔW Frobenius norm"),
    ):
        title(ax, letter, name)
        for fly, color, marker in zip(FLIES, COLORS, MARKERS):
            v = visible.loc[visible.source_fly.eq(fly)]
            ax.scatter(v[x], v.test200, color=color, marker=marker, s=14, alpha=0.76, linewidths=0,
                       label=VERSIONS[fly])
        grid(ax)
        ax.set_xlabel(label)
        if x == "delta_w_frobenius" and visible[x].gt(0).all():
            ax.set_xscale("log")
    axes[0].set_ylabel("Post-refit 200-step test error (°)")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.18), ncols=4, frameon=False)
    return fig


def fig_s6(data):
    setups = (
        ("Synthetic cell-type gain noise", "Synthetic gain scale ε", [
            ("1c_as_reported", "1c as reported"),
            ("1c_H3_networks_and_exclusions", "H3 exclusions"),
            ("1c_within_H3_s005_strength_range", "Strength overlap"),
        ]),
        ("Real transplant differences", "Transplant scale s", [
            ("real_all_finite_scores", "All scored starts"), ("H3_exclusions", "H3 exclusions"),
        ]),
    )
    fig, axes = panels(2, 2, 5.85, sharex="col", sharey="row")
    for i, (name, xlabel, series) in enumerate(setups):
        top, lower = axes[:, i]
        title(top, "AB"[i], name, True)
        for (definition, label), color, marker in zip(series, COLORS, MARKERS):
            points = data.loc[data.row_definition.eq(definition)].sort_values("scale")
            top.plot(points.scale, points.spectral_radius_auc, marker=marker, color=color, markersize=4, label=label)
            lower.plot(points.scale, points.bump_loss_base_rate * 100, marker=marker, color=color, markersize=4)
        top.axhline(0.5, color=GRAY, linestyle=":", linewidth=0.8)
        top.set(ylim=(0.45, 0.95))
        lower.set(xlabel=xlabel, ylim=(0, 48))
        lower.xaxis.set_major_locator(FixedLocator(sorted(data.loc[data.row_definition.eq(series[0][0]), "scale"].unique())))
        lower.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        top.legend(loc="upper left", frameon=False)
        grid(top)
        grid(lower)
    axes[0, 0].set_ylabel("Spectral-radius AUC")
    axes[1, 0].set_ylabel("Bump-loss base rate (%)")
    return fig


def fig_s7(first, second, drift):
    fig, axes = panels(2, 2, 6.4)
    ordered = list(first.version)
    other = second.set_index("version").loc[ordered]
    x = np.arange(len(ordered))
    version_labels = [VERSIONS[v].replace("Wire ", "Wire\n").replace("BANC v", "BANC\nv") for v in ordered]
    for ax, letter, label, old, new, criterion in (
        (axes[0, 0], "A", "Fit error", first.endpoint_error200_deg, other.error200_deg, 30),
        (axes[0, 1], "B", "Leading eigenvalue", np.hypot(first.lambda1, first.lambda1_imag),
         np.hypot(other.lambda1, other.lambda1_imag), 0.97),
    ):
        title(ax, letter, label, True)
        ax.scatter(x - 0.12, old, marker="o", color=BLUE, s=20, label="Pilot 1")
        ax.scatter(x + 0.12, new, marker="s", color=ORANGE, s=20, label="Pilot 2")
        ax.axhline(criterion, color=GRAY, linestyle="--", linewidth=0.8)
        ax.set_xticks(x, version_labels, rotation=20, ha="right")
        grid(ax)
    axes[0, 0].set_ylabel("200-step endpoint error (°)")
    axes[0, 0].legend(frameon=False, loc="upper left")
    axes[0, 1].set_ylabel("Leading eigenvalue modulus")
    pairs = drift.loc[drift.scope.eq("all_pairs")].sort_values("scale")
    for ax, letter, label, col, ylabel, ylim in (
        (axes[1, 0], "C", "Pilot 1 drift prediction", "r", "Median Pearson r", (0, 1)),
        (axes[1, 1], "D", "Pilot 1 bump loss", "pct_bump_lost", "Bump loss (%)", (0, 100)),
    ):
        title(ax, letter, label, True)
        ax.plot(pairs.scale, pairs[col], "o-", color=BLUE if col == "r" else ORANGE, markersize=4)
        ax.set(xlabel="Transplant scale s", ylabel=ylabel, ylim=ylim, xticks=pairs.scale)
        grid(ax)
    return fig


def fig_s8(first, second, curve):
    fig, axes = panels(2, 2, 6.2)
    ou80 = lambda table: table.loc[table.sequence.eq("ou") & table.horizon_steps.eq(80)].set_index(["wiring", "seed"])
    old, new = ou80(first), ou80(second)
    fits = [(name, seed) for name in ("mcns", "fafb") for seed in (0, 1)]
    for i, key in enumerate(fits):
        old_fit, new_fit = old.loc[key], new.loc[key]
        color, marker = COLORS[i], MARKERS[i]
        axes[0, 0].plot([1, 2], [old_fit.mean_wrapped_error_deg, new_fit.final_ou_error80_deg],
                        marker=marker, color=color, markersize=4)
        axes[1, 0].plot([1, 2], [old_fit.integration_gain, new_fit.final_ou_integration_gain],
                        marker=marker, color=color, markersize=4)
        saved = curve.loc[curve.wiring.eq(key[0]) & curve.seed.eq(key[1])].sort_values("update")
        if len(saved):
            updates = saved["update"] / 1000
            axes[0, 1].plot(updates, saved.running_best_ou_error_deg, color=color, linewidth=1.15)
            axes[1, 1].plot(updates, saved.integration_gain, color=color, linewidth=1.15)
    for ax, letter, label in zip(axes.flat, "ABCD", ("Held-out OU error", "Pilot 3 validation OU error",
                                                   "Held-out OU gain", "Pilot 3 validation OU gain")):
        title(ax, letter, label, True)
        grid(ax)
    for ax in axes[:, 0]:
        ax.set_xticks([1, 2], ["Pilot 1 · best", "Pilot 2 · last"])
        ax.set_xlim(0.8, 2.2)
    for ax in axes[:, 1]:
        ax.set(xlabel="Optimizer updates (thousands)", xlim=(0, 41))
    axes[0, 0].set_ylabel("80-step test error (°)")
    axes[0, 1].set_ylabel("Running-best 80-step error (°)")
    axes[1, 0].set_ylabel("Integration gain")
    axes[1, 1].set_ylabel("Current integration gain")
    for ax in axes[1, :]:
        ax.axhline(0.9, color=GRAY, linestyle="--", linewidth=0.8)
    axes[0, 1].text(0.99, 0.97, "Partial run", transform=axes[0, 1].transAxes, ha="right", va="top", fontsize=8)
    handles = [Line2D([0], [0], color=color, marker=marker, markersize=4, label=f"{VERSIONS[fit[0]]} seed {fit[1]}")
               for fit, color, marker in zip(fits, COLORS, MARKERS)]
    axes[1, 0].legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False, ncols=2)
    return fig


def save_figure(name, fig):
    fig.savefig(FIGURES / f"{name}.tiff", dpi=DPI, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(FIGURES / f"{name}.pdf", dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, help="Use Arial fonts installed outside the system font directories.")
    args = parser.parse_args()
    t = load_inputs()
    h1 = h1_summary(t["confirm_h1_h3"])
    roc = h3_roc(t["confirm_h1_h3"])
    rates, spread = refit_summaries(t["fixC_L0"], t["fixC_L05"])
    paired = fixc_paired_check(t["fixC_L05"], t["fixC_paired"])
    short, long, drift = drift_panel_data(t["drift_check1b"], t["drift_check1c"])
    pairs, hb1, gains, strata = addendum_b_summaries(t["addB_HB1"], t["addB_HB2"])
    print("Verified H1 pooled r = 0.842 and slope = 0.892, H3 AUC = 0.675, "
          "Fix C rescue rates at noise 0.5, and HB1 median d = 0.759° and p = 0.378.")
    set_style(args.font_dir)
    figures = {
        "Fig1A": plt.figure(figsize=(WIDTH_IN / 2, 2.7)),
        "Fig2": fig2(t["fixA_depth_matched"], t["glom_avg_distances"]),
        "Fig3": fig3(rates),
        "Fig4": fig4(t["mech_test"]),
        "Fig5": fig5(short, long, drift, h1),
        "Fig6": fig6(t["h2diag_linearity"], roc),
        "Fig7": fig7(pairs, hb1, gains, strata),
        "S1": fig_s1(spread),
        "S2": fig_s2(t["fixB_stats"]),
        "S3": fig_s3(t["gap3_pathway_ratios"]),
        "S4": fig_s4(t["gap4_noorman_D"], t["gap4_sensitivity"]),
        "S5": fig_s5(t["confirm_h2"]),
        "S6": fig_s6(t["h3_auc_reconciliation"]),
        "S7": fig_s7(t["coarse_ring_pilot_fits"], t["coarse_ring_pilot2_fits"], t["coarse_ring_pilot_drift"]),
        "S8": fig_s8(t["integration_pilot"], t["integration_pilot2"], t["integration_pilot3_learning_curve"]),
    }
    for name, summary in [
        ("h1_by_fly", h1), ("h3_roc", roc), ("fixc_rescue", rates), ("seed_spread", spread),
        ("fixc_paired_check", paired), ("drift_panel_fits", drift),
        ("addb_hb1_pairs", pairs), ("addb_hb1_test", hb1), ("addb_hb2_pairs", gains), ("addb_hb2_strata", strata),
    ]:
        summary.to_csv(RESULTS / f"fig_derived_{name}.csv", index=False)
    FIGURES.mkdir(exist_ok=True)
    for name, fig in figures.items():
        save_figure(name, fig)
        print(f"Saved {name}.tiff and {name}.pdf")


if __name__ == "__main__":
    main()
