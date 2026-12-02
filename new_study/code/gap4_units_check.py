"""Check the units and threshold sensitivity of the Noorman darkness analysis.

Run from the repository root with python new_study/code/gap4_units_check.py.
"""

import csv
from itertools import product

import numpy as np

from gap4_noorman_drift import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    MAT_PATH,
    OUTPUT_DIR,
    STUDY_DIR,
    bootstrap_median,
    download_data,
    fly_fits,
    load_trials,
)

ROTATION_THRESHOLDS = (5, 10, 20)
FORWARD_THRESHOLDS = (0.25, 0.5, 1)
EXCLUDED_FLY = 394
VELOCITY_CODE = (
    "https://github.com/HermundstadLab/DiscreteRingAttractor/blob/"
    "1d9e83af0d71e8ab828563b991655341eea68fc7/plotVelocityAnalysisFigs.m#L36-L37"
)
NOORMAN_METHODS = "https://pmc.ncbi.nlm.nih.gov/articles/PMC11537979/#Sec13"
TREADMILL_PROTOCOL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC2945246/#F2"


def print_velocity_check(data):
    print("\nThe MAT file and Figshare metadata do not label either velocity's units.")
    print(f"The authors' MATLAB code labels FlyRotate_w2p in deg/s. {VELOCITY_CODE}")
    print(
        "The Noorman Methods cite Seelig et al. for the treadmill measurements. "
        f"{NOORMAN_METHODS}"
    )
    print(
        "Seelig et al. Fig. 2 reports forward velocity in mm/s. "
        "We use mm/s for FlyForward_w2p based on that protocol. "
        f"{TREADMILL_PROTOCOL}"
    )

    print("\nAbsolute velocities across all trials")
    print(f"{'Field':<20} {'Unit':<6} {'Samples':>9} {'P1':>12} {'P50':>12} {'P99':>12}")
    for field, unit in (("FlyRotate_w2p", "deg/s"), ("FlyForward_w2p", "mm/s")):
        values = getattr(data, field)
        p1, p50, p99 = np.percentile(np.abs(values), [1, 50, 99])
        print(f"{field:<20} {unit:<6} {values.size:>9,} {p1:12.6f} {p50:12.6f} {p99:12.6f}")


def main():
    download_data(MAT_PATH)
    data, fly_ids = load_trials(MAT_PATH)
    if EXCLUDED_FLY not in fly_ids:
        raise ValueError(f"Fly {EXCLUDED_FLY} is missing from the dataset")
    print_velocity_check(data)

    rows = []
    for rotation, forward in product(ROTATION_THRESHOLDS, FORWARD_THRESHOLDS):
        # Both cutoffs are applied directly in the velocity fields' units.
        estimates = {
            fly_id: diffusion
            for fly_id, diffusion, *_ in fly_fits(
                data, fly_ids, rotation_threshold=rotation, forward_threshold=forward
            )
        }
        without_fly = [d for fly_id, d in estimates.items() if fly_id != EXCLUDED_FLY]
        cohorts = (
            ("all", list(estimates.values())),
            (f"without_{EXCLUDED_FLY}", without_fly),
        )
        for cohort, diffusion_by_fly in cohorts:
            median, low, high = bootstrap_median(diffusion_by_fly)
            rows.append((rotation, forward, cohort, len(diffusion_by_fly), median, low, high))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "gap4_sensitivity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([
            "rotation_threshold_deg_s", "forward_threshold_mm_s", "cohort", "n_flies",
            "median_D_rad2_s", "ci_low_rad2_s", "ci_high_rad2_s",
        ])
        writer.writerows(rows)

    print(
        "\nMedian D and 95% fly-bootstrap CI in rad^2/s "
        f"({BOOTSTRAP_RESAMPLES:,} resamples, seed {BOOTSTRAP_SEED})"
    )
    print(
        f"{'Rot (deg/s)':>11} {'Fwd (mm/s)':>10} {'Cohort':<12} "
        f"{'Flies':>5} {'Median D':>10} {'95% CI':>22}"
    )
    for rotation, forward, cohort, n_flies, median, low, high in rows:
        print(
            f"{rotation:11g} {forward:10g} {cohort:<12} {n_flies:5d} "
            f"{median:10.6f}  [{low:.6f}, {high:.6f}]"
        )
    print(f"\nSaved {csv_path.relative_to(STUDY_DIR)}")


if __name__ == "__main__":
    main()
