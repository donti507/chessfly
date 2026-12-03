"""EXPLORATORY comparison of the archived drift check 1c and H3 bump-loss AUCs.

Use the spectral-radius score only and score individual starting headings.
For the harmonized 1c rows require an H3 source network, an intact unperturbed
control and a finite simulated change, as for the H3 report. Synthetic epsilon
and real-transplant s parameterize different perturbations. Shared numerical
values identify an archive comparison without matching physical strength.
Also restrict synthetic draws to the within-source range of Frobenius norms
in the archived s = 0.05 real transplants. This screens for strength overlap
while retaining the original perturbation directions and loss labels.
"""

import numpy as np
import pandas as pd

from confirm_h1_h3 import NETWORK_DIR, load_maps, load_wirings, target_in_source_order
from drift_check1c import OUTPUT_DIR, SCORES, auc


def h3_strength_ranges(real):
    wirings = {name: row[0] for name, row in load_wirings().items()}
    counts = {name: len(weights) for name, weights in wirings.items()}
    maps = load_maps(NETWORK_DIR)
    with np.load(OUTPUT_DIR / "stage4d_params.npz", allow_pickle=False) as archive:
        gains = dict(zip(archive["conds"], archive["g_neuron"]))
    rows = []
    at_h3_scale = real.loc[real["scale"] == 0.05, ["network", "source", "target"]].drop_duplicates()
    for row in at_h3_scale.itertuples(index=False):
        take = target_in_source_order(maps, counts, row.source, row.target)
        source_gain = np.exp(gains[row.network][:counts[row.source]])[:, None]
        source = wirings[row.source] * source_gain
        target = wirings[row.target][np.ix_(take, take)] * source_gain
        perturbed = (source + 0.05 * (target.astype(np.float64) - source)).astype(source.dtype)
        rows.append((row.network, np.linalg.norm(perturbed.astype(np.float64) - source)))
    return pd.DataFrame(rows, columns=["network", "strength"]).groupby("network")["strength"].agg(["min", "max"])


def summarize(data, scale_column, score, perturbation_unit, perturbation, analysis, eligible, shared_scales):
    rows = []
    for scale, group in data.groupby(scale_column):
        selected = group.loc[eligible.loc[group.index] & np.isfinite(group[score])]
        label = selected["bump_lost200"].to_numpy(dtype=bool)
        rows.append(dict(
            analysis="EXPLORATORY", perturbation=perturbation, row_definition=analysis,
            scale_parameter=scale_column, scale=scale, nominal_scale_in_both_archives=scale in shared_scales,
            n_source_networks=selected["network"].nunique(), source_networks=",".join(sorted(selected["network"].unique())),
            perturbation_unit=perturbation_unit, n_perturbations=len(selected[["network", perturbation_unit]].drop_duplicates()),
            n_starts_before_screen=len(group), n_starts=len(selected), n_lost=int(label.sum()),
            bump_loss_base_rate=label.mean() if len(label) else np.nan,
            spectral_radius_auc=auc(label, selected[score].to_numpy()),
        ))
    return rows


def main():
    synthetic = pd.read_csv(OUTPUT_DIR / "drift_check1c.csv", float_precision="round_trip")
    real = pd.read_csv(OUTPUT_DIR / "confirm_h1_h3.csv", float_precision="round_trip")
    h3_networks = set(real.loc[real["scale"] == 0.05, "network"])
    common_scales = set(synthetic["eps"]) & set(real["scale"])
    synthetic_scored = synthetic[list(SCORES)].notna().all(axis=1)
    synthetic_eligible = (synthetic_scored & synthetic["network"].isin(h3_networks)
                          & ~synthetic["bump_lost200_unperturbed"] & np.isfinite(synthetic["err200_sim"]))
    bounds = synthetic[["network"]].join(h3_strength_ranges(real), on="network")
    strength_overlap = synthetic["delta_w_frobenius"].between(bounds["min"], bounds["max"])
    real_eligible = ~(real["control_lost200"] | real["diverged"])
    rows = summarize(synthetic, "eps", "perturbed_rho_max", "draw", "synthetic_cell_type_log_gain_noise",
                     "1c_as_reported", synthetic_scored, common_scales)
    rows += summarize(synthetic, "eps", "perturbed_rho_max", "draw", "synthetic_cell_type_log_gain_noise",
                      "1c_H3_networks_and_exclusions", synthetic_eligible, common_scales)
    rows += summarize(synthetic, "eps", "perturbed_rho_max", "draw", "synthetic_cell_type_log_gain_noise",
                      "1c_within_H3_s005_strength_range", synthetic_eligible & strength_overlap, common_scales)
    rows += summarize(real, "scale", "rho_max", "target", "real_transplant_weight_difference",
                      "real_all_finite_scores", pd.Series(True, index=real.index), common_scales)
    rows += summarize(real, "scale", "rho_max", "target", "real_transplant_weight_difference",
                      "H3_exclusions", real_eligible, common_scales)
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "h3_auc_reconciliation.csv", index=False)
    index = table.set_index(["row_definition", "scale"])
    as_reported = index.loc["1c_as_reported"]
    matched = index.loc["1c_H3_networks_and_exclusions"]
    overlap = index.loc["1c_within_H3_s005_strength_range"]
    h3 = index.loc[("H3_exclusions", 0.05)]
    real_all = index.loc[("real_all_finite_scores", 0.05)]
    if set(synthetic["network"]) == h3_networks:
        network_sentence = f"The two archives use the same {len(h3_networks)} screened level-zero source networks."
    else:
        network_sentence = f"The 1c archive overlaps {len(h3_networks & set(synthetic['network']))} of {len(h3_networks)} H3 source networks."
    nominal = ", ".join(
        f"{scale:g} ({matched.loc[scale, 'spectral_radius_auc']:.3f} synthetic, "
        f"{index.loc[('H3_exclusions', scale), 'spectral_radius_auc']:.3f} real)"
        for scale in sorted(common_scales)
    )
    lines = [
        f"EXPLORATORY — {network_sentence} 1c samples five synthetic gain draws per network and H3 uses six real wiring targets.",
        f"The archived 1c spectral-radius AUC was {as_reported.spectral_radius_auc.min():.3f}–{as_reported.spectral_radius_auc.max():.3f}, with {as_reported.bump_loss_base_rate.min():.1%}–{as_reported.bump_loss_base_rate.max():.1%} bump loss at epsilon 0.0025–0.02.",
        f"At s = 0.05, H3 AUC was {h3.spectral_radius_auc:.3f} with {h3.bump_loss_base_rate:.1%} loss ({h3.n_lost}/{h3.n_starts}) after exclusions, compared with {real_all.spectral_radius_auc:.3f} and {real_all.bump_loss_base_rate:.1%} across all scored starts.",
        f"Applying H3’s exclusions to 1c gave AUC {matched.spectral_radius_auc.min():.3f}–{matched.spectral_radius_auc.max():.3f} and {matched.bump_loss_base_rate.min():.1%}–{matched.bump_loss_base_rate.max():.1%} loss. Shared numerical settings were {nominal}.",
        f"The 1c archive ends at epsilon = 0.02. Screening {int(overlap.n_perturbations.sum())} synthetic draws for overlap with each source’s real s = 0.05 Frobenius range gave defined AUCs of {overlap.spectral_radius_auc.min():.3f}–{overlap.spectral_radius_auc.max():.3f}. The lowest epsilon had no losses in this subset.",
    ]
    summary = "\n".join(f"- {line}" for line in lines) + "\n"
    (OUTPUT_DIR / "h3_auc_reconciliation_summary.md").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
