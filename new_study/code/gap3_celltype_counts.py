"""Count directed cell-type pathways in the archived compass subnetworks.

Run with Python, NumPy, pandas, SciPy, and Matplotlib. The first run extracts
missing network files. PEN and ER include their subtypes, and ER subtype names
without an underscore include their annotated subdivisions. EPG includes EPGt.
Parent and subtype rows overlap and should be read at their respective levels.

Ratios compare each pathway and metric with mcns at the same threshold.
Detection correction multiplies each raw ratio by the shared-region
male-CNS-to-dataset factor. Zero mcns denominators and undefined means are
blank in the CSV.
"""

from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.sparse import load_npz

from wiring_maps import group_of

# Shared-region detection ratios (male CNS / dataset).
# Scheffer (2025), Table 4, https://doi.org/10.1101/2025.10.16.682869
DETECTION_CORRECTION_FACTORS = {
    "mcns": 1.0,
    "mcns_neuprint": 1.0,
    "mcns_v09": 1.0,
    "hemibrain": 1.34,
    "fafb": 1.45,  # Princeton detector
    "fafb_unfiltered": 1.45,
    "fafb_buhmann": 1.26,
    "banc": 1.95,
    "banc_v626": 1.95,
}
VERSIONS = tuple(DETECTION_CORRECTION_FACTORS)
REFERENCE = "mcns"
FOUR_FLIES = ("mcns", "hemibrain", "fafb", "banc")
BASE_GROUPS = ("EPG", "PEN", "PEN_a", "PEN_b", "PEG", "Delta7", "ER")
NETWORK_FILES = ("subnetwork_neurons.csv", "subnetwork_adjacency.npz", "subnetwork_nt.csv")
THRESHOLDS = {"as_stored": 1, "ge_5": 5}
PATHWAY_COLUMNS = ["pre_group", "post_group"]
COUNT_KEYS = ["version", "threshold", *PATHWAY_COLUMNS]
PATHWAY_METRICS = ["synapses", "connections", "mean_synapses_per_connection"]
STUDY_DIR = Path(__file__).resolve().parents[1]
NETWORK_DIR = STUDY_DIR / "networks"
OUTPUT_DIR = STUDY_DIR / "results_v3"


def extract_missing_networks(network_dir):
    """Extract the version files from the archive without overwriting local inputs."""
    missing = [
        Path(version) / filename
        for version in VERSIONS
        for filename in NETWORK_FILES
        if not (network_dir / version / filename).exists()
    ]
    if missing:
        with ZipFile(network_dir / "hd_networks_all.zip") as archive:
            for relative_path in missing:
                contents = archive.read(f"networks/{relative_path.as_posix()}")
                output = network_dir / relative_path
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("xb") as file:
                    file.write(contents)


def neuron_memberships(types):
    """Match the repository's base labels and retain PEN/ER subdivisions."""
    types = types.str.strip().replace({"PEN1": "PEN_a", "PEN2": "PEN_b"})
    base_groups = group_of(types)
    er_subtypes = types.str.extract(r"^(ER[1-6][a-z]?)(?:_[a-z0-9]+)?$", expand=False)
    memberships = []
    for label, base, er_subtype in zip(types, base_groups, er_subtypes):
        if label in {"PEN", "ER"}:
            memberships.append({label})
        elif pd.isna(base) or (base == "ER" and pd.isna(er_subtype)):
            raise ValueError(f"Unrecognized compass cell type {label!r}")
        elif base == "ER":
            memberships.append({base, er_subtype, label})
        elif base in ("PEN_a", "PEN_b"):
            memberships.append({"PEN", base})
        else:
            memberships.append({base})
    return memberships


def load_network(version):
    directory = NETWORK_DIR / version
    types = pd.read_csv(directory / "subnetwork_neurons.csv", usecols=["type"])["type"]
    adjacency = load_npz(directory / "subnetwork_adjacency.npz").toarray()
    if adjacency.shape != (len(types), len(types)):
        raise ValueError(
            f"{version} adjacency shape {adjacency.shape} does not match {len(types)} neurons"
        )
    if not np.all(np.isfinite(adjacency) & (adjacency >= 0) & (adjacency == np.floor(adjacency))):
        raise ValueError(f"{version} adjacency must contain nonnegative integer synapse counts")
    return neuron_memberships(types), adjacency.astype(np.int64)


def summarize_networks(networks, groups):
    pathway_index = pd.MultiIndex.from_product([groups, groups], names=PATHWAY_COLUMNS)
    neurons = []
    pathways = []
    for version, (memberships, adjacency) in networks.items():
        membership = np.array(
            [[group in labels for group in groups] for labels in memberships], dtype=np.int64
        )
        neurons_per_group = membership.sum(axis=0)
        for threshold, min_synapses in THRESHOLDS.items():
            kept = adjacency >= min_synapses
            # Adjacency rows are presynaptic and columns are postsynaptic.
            synapses = (membership.T @ np.where(kept, adjacency, 0) @ membership).ravel()
            connections = (membership.T @ kept @ membership).ravel()
            means = np.divide(
                synapses, connections,
                out=np.full(synapses.shape, np.nan),
                where=connections > 0,
            )
            neurons.append(pd.DataFrame({
                "version": version,
                "threshold": threshold,
                "pre_group": groups,
                "post_group": "",
                "metric": "neurons",
                "value": neurons_per_group,
            }))
            pathways.append(pd.DataFrame({
                "synapses": synapses,
                "connections": connections,
                "mean_synapses_per_connection": means,
            }, index=pathway_index).reset_index().assign(version=version, threshold=threshold))
    return pd.concat(neurons, ignore_index=True), pd.concat(pathways, ignore_index=True)


def pathway_ratios(pathway_counts):
    match_columns = ["threshold", *PATHWAY_COLUMNS, "metric"]
    reference = pathway_counts.loc[
        pathway_counts["version"] == REFERENCE, [*match_columns, "value"]
    ].rename(columns={"value": "mcns_value"})
    ratios = pathway_counts.merge(reference, on=match_columns, validate="many_to_one")
    ratios["detection_correction_factor"] = ratios["version"].map(DETECTION_CORRECTION_FACTORS)

    denominator = ratios["mcns_value"].where(ratios["mcns_value"] > 0)
    ratios["ratio_vs_mcns"] = ratios["value"] / denominator
    ratios["detection_corrected_ratio_vs_mcns"] = (
        ratios["ratio_vs_mcns"] * ratios["detection_correction_factor"]
    )
    return ratios[[
        *COUNT_KEYS, "metric", "detection_correction_factor",
        "ratio_vs_mcns", "detection_corrected_ratio_vs_mcns",
    ]]


def save_heatmaps(ratios, neuron_counts, output_dir):
    selected = ratios[(ratios["threshold"] == "ge_5") & (ratios["metric"] == "synapses")]
    reference_paths = selected.loc[
        (selected["version"] == REFERENCE) & selected["ratio_vs_mcns"].notna(), PATHWAY_COLUMNS
    ]
    pathways = pd.MultiIndex.from_frame(reference_paths)

    neurons = neuron_counts[neuron_counts["threshold"] == "ge_5"]
    present = neurons.pivot(index="pre_group", columns="version", values="value").reindex(
        columns=VERSIONS
    ) > 0
    pre = present.loc[pathways.get_level_values("pre_group")].to_numpy()
    post = present.loc[pathways.get_level_values("post_group")].to_numpy()
    group_available = pre & post
    plots = (
        (
            "ratio_vs_mcns", "gap3_ratios_heatmap.png",
            "Pathway synapse counts relative to male CNS v1.0", "log₂ (synapse count / mcns)",
        ),
        (
            "detection_corrected_ratio_vs_mcns", "gap3_corrected_ratios_heatmap.png",
            "Detection-corrected pathway ratios relative to male CNS v1.0",
            "log₂ (detection-corrected ratio to mcns)",
        ),
    )
    ratio_columns = [column for column, *_ in plots]
    ratio_values = selected[ratio_columns]
    positive = ratio_values.where(ratio_values > 0)
    extent = max(1, np.ceil(np.log2(positive).abs().max().max()))
    for column, filename, title, scale_label in plots:
        grid = selected.pivot(index=PATHWAY_COLUMNS, columns="version", values=column)
        values = grid.reindex(index=pathways, columns=VERSIONS).to_numpy()
        colors = np.log2(np.where(group_available & (values > 0), values, np.nan))
        colors[group_available & (values == 0)] = -extent - 1
        save_heatmap(colors, pathways, output_dir / filename, extent, title, scale_label)


def save_heatmap(colors, pathways, path, extent, title, scale_label):
    panels = np.array_split(np.arange(len(pathways)), 6)
    fig, axes = plt.subplots(1, len(panels), figsize=(24, 16))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.13, top=0.92, wspace=0.52)
    fig.suptitle(title, fontsize=20, y=0.984)
    fig.text(0.5, 0.954, "Connections with ≥5 synapses · pathways with a positive mcns count",
             ha="center", fontsize=12)

    absent_color = "#e4e6eb"
    zero_color = "#25213a"
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad=absent_color, under=zero_color)
    for ax, rows in zip(axes, panels):
        mesh = ax.imshow(colors[rows], cmap=cmap, vmin=-extent, vmax=extent,
                         interpolation="nearest", aspect="auto")
        ax.set_xticks(np.arange(len(VERSIONS)), VERSIONS, rotation=55, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(rows)), [f"{pre} → {post}" for pre, post in pathways[rows]],
                      fontsize=6)
        ax.tick_params(axis="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    scale_ax = fig.add_axes([0.26, 0.048, 0.28, 0.012])
    fig.colorbar(mesh, cax=scale_ax, orientation="horizontal", label=scale_label)
    fig.legend(
        handles=[Patch(color=absent_color, label="Group absent"),
                 Patch(color=zero_color, label="Zero synapses")],
        loc="center left", bbox_to_anchor=(0.56, 0.05), ncols=2, frameon=False,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def print_largest_spreads(pathways):
    thresholded = pathways[pathways["threshold"] == "ge_5"]
    counts = thresholded.pivot(index=PATHWAY_COLUMNS, columns="version", values="synapses")
    counts = counts[list(FOUR_FLIES)].copy()
    counts["spread"] = counts.max(axis=1) - counts.min(axis=1)
    largest = counts.nlargest(10, "spread").copy()
    largest.index = [f"{pre} → {post}" for pre, post in largest.index]
    largest.index.name = "Pathway"
    largest.columns.name = None
    print("\nLargest synapse-count spreads across four flies at ≥5 synapses per connection")
    print("Spread is the maximum minus the minimum pathway total.")
    print(largest.to_string())


def main():
    extract_missing_networks(NETWORK_DIR)
    networks = {version: load_network(version) for version in VERSIONS}
    observed_groups = {
        group for memberships, _ in networks.values() for labels in memberships for group in labels
    }
    groups = (*BASE_GROUPS, *sorted(observed_groups.difference(BASE_GROUPS)))
    neurons, pathways = summarize_networks(networks, groups)
    pathway_counts = pathways.melt(COUNT_KEYS, PATHWAY_METRICS, var_name="metric", value_name="value")
    counts = pd.concat([neurons, pathway_counts], ignore_index=True)
    ratios = pathway_ratios(pathway_counts)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    counts.to_csv(OUTPUT_DIR / "gap3_celltype_counts.csv", index=False, float_format="%.12g")
    ratios.to_csv(OUTPUT_DIR / "gap3_pathway_ratios.csv", index=False, float_format="%.12g")
    save_heatmaps(ratios, neurons, OUTPUT_DIR)
    print_largest_spreads(pathways)


if __name__ == "__main__":
    main()
