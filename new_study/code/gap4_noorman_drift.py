"""Estimate E-PG bump diffusion during standing in Noorman et al. darkness trials.

Run with Python, NumPy, SciPy, and Matplotlib. The Figshare dataset
(DOI 10.25378/janelia.26169355) is downloaded on first run.
Paths are relative to new_study/.
"""

import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.io import loadmat

STUDY_DIR = Path(__file__).resolve().parents[1]
MAT_PATH = STUDY_DIR / "data_noorman" / "NoormanEtAlFlyWalkingInDarkness2PBehData.mat"
FIGSHARE_URL = "https://ndownloader.figshare.com/files/47507636"
FIGSHARE_MD5 = "bd38869687de1198d480c14b6b686890"
OUTPUT_DIR = STUDY_DIR / "results_v3"
TRIALS_PER_FLY = 5
N_FLIES = 10
SAMPLE_RATE_HZ = 10
LAG_SAMPLES = np.arange(1, int(1.5 * SAMPLE_RATE_HZ) + 1)
LAG_SECONDS = LAG_SAMPLES / SAMPLE_RATE_HZ
FIT_DESIGN = np.column_stack((2 * LAG_SECONDS, np.ones_like(LAG_SECONDS)))
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0


def download_data(path):
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name} from Figshare", flush=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp_path = Path(temp_dir) / path.name
        checksum = hashlib.md5(usedforsecurity=False)
        with urlopen(FIGSHARE_URL, timeout=60) as response, temp_path.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                checksum.update(chunk)
                file.write(chunk)
        if checksum.hexdigest() != FIGSHARE_MD5:
            raise ValueError(f"{path.name} does not match the published Figshare checksum")
        temp_path.replace(path)


def load_trials(path):
    dark_data = loadmat(
        path, variable_names=["DarkData"], struct_as_record=False
    )["DarkData"].item()
    n_trials = N_FLIES * TRIALS_PER_FLY
    for field, expected_shape in (
        ("BumpPosition", (n_trials, 12000)),
        ("FlyRotate_w2p", (n_trials, 12000)),
        ("FlyForward_w2p", (n_trials, 12000)),
        ("TwoP_Fs", (n_trials, 1)),
        ("Fly", (n_trials, 1)),
    ):
        shape = getattr(dark_data, field).shape
        print(f"DarkData.{field} shape = {shape}")
        if shape != expected_shape:
            raise ValueError(f"Expected shape {expected_shape} for {field}, got {shape}")

    # The recorded rates differ from the nominal value by floating-point roundoff.
    if not np.allclose(dark_data.TwoP_Fs, SAMPLE_RATE_HZ, rtol=0, atol=1e-8):
        raise ValueError("Expected a 10 Hz sampling rate in all trials")
    trial_blocks = dark_data.Fly.reshape(N_FLIES, TRIALS_PER_FLY)
    fly_ids = trial_blocks[:, 0]
    if np.unique(fly_ids).size != N_FLIES or not np.all(trial_blocks == fly_ids[:, None]):
        raise ValueError("Expected one unique fly ID per consecutive block of five trials")
    print(f"Verified {n_trials} trials at 10 Hz from {N_FLIES} flies, five trials each.")
    print("Fly IDs in trial order:", ", ".join(map(str, fly_ids)))
    return dark_data, fly_ids


def standing_bouts(
    bump, rotation, forward, min_samples, *, rotation_threshold=10, forward_threshold=0.5
):
    """Yield each qualifying run within one trial, including runs at its edges."""
    standing = (np.abs(rotation) < rotation_threshold) & (np.abs(forward) < forward_threshold)
    boundaries = np.flatnonzero(np.diff(standing, prepend=False, append=False))
    for start, stop in boundaries.reshape(-1, 2):
        if stop - start >= min_samples:
            yield bump[start:stop]


def wrapped_msd(bouts, lag_samples):
    """Pool within-bout pairs across all trials for one fly at each lag."""
    msd = np.empty(len(lag_samples))
    for index, lag in enumerate(lag_samples):
        squared_sum = 0.0
        count = 0
        for bout in bouts:
            delta = bout[lag:] - bout[:-lag]
            delta = delta[np.isfinite(delta)]
            wrapped = (delta + np.pi) % (2 * np.pi) - np.pi
            squared_sum += np.dot(wrapped, wrapped)
            count += wrapped.size
        if not count:
            raise ValueError(f"Missing within-bout pairs at lag {lag} samples")
        msd[index] = squared_sum / count
    return msd


def fly_fits(data, fly_ids, *, rotation_threshold=10, forward_threshold=0.5):
    """Fit the same within-bout MSD model to each fly at the given velocity cutoffs."""
    for fly_index, fly_id in enumerate(fly_ids):
        first_trial = fly_index * TRIALS_PER_FLY
        bouts = []
        for trial in range(first_trial, first_trial + TRIALS_PER_FLY):
            bouts.extend(
                standing_bouts(
                    data.BumpPosition[trial],
                    data.FlyRotate_w2p[trial],
                    data.FlyForward_w2p[trial],
                    2 * SAMPLE_RATE_HZ,
                    rotation_threshold=rotation_threshold,
                    forward_threshold=forward_threshold,
                )
            )
        msd = wrapped_msd(bouts, LAG_SAMPLES)
        diffusion, intercept = np.linalg.lstsq(FIT_DESIGN, msd, rcond=None)[0]
        standing_s = sum(map(len, bouts)) / SAMPLE_RATE_HZ
        yield fly_id, diffusion, intercept, len(bouts), standing_s, msd


def bootstrap_median(diffusion_by_fly):
    """Return the median D and percentile interval from resampling flies."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample_shape = (BOOTSTRAP_RESAMPLES, len(diffusion_by_fly))
    draws = rng.choice(diffusion_by_fly, sample_shape, replace=True)
    low, high = np.percentile(np.median(draws, axis=1), [2.5, 97.5])
    return np.median(diffusion_by_fly), low, high


def main():
    download_data(MAT_PATH)
    data, fly_ids = load_trials(MAT_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "gap4_noorman_D.csv"
    figure_path = OUTPUT_DIR / "gap4_noorman_msd.png"
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    rows = []
    print("\nPer-fly diffusion (rad^2/s) in standing bouts")
    for fly_id, diffusion, intercept, n_bouts, standing_s, msd in fly_fits(data, fly_ids):
        rows.append(("fly", fly_id, diffusion, intercept, n_bouts, standing_s, "", ""))
        print(f"  Fly {fly_id}: {diffusion:.6f} ({n_bouts} bouts, {standing_s:.1f} s)")

        (line,) = ax.plot(LAG_SECONDS, msd, label=str(fly_id), linewidth=1.8)
        ax.plot(
            LAG_SECONDS, FIT_DESIGN @ [diffusion, intercept], "--",
            color=line.get_color(), linewidth=1.2, alpha=0.8,
        )

    median, low, high = bootstrap_median([row[2] for row in rows])
    rows.append(("median", "", median, "", "", "", low, high))

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([
            "statistic", "fly_id", "D_rad2_s", "intercept_rad2", "n_bouts",
            "standing_s", "ci_low_rad2_s", "ci_high_rad2_s",
        ])
        writer.writerows(rows)

    ax.set(
        title="Bump diffusion during standing in darkness",
        xlabel="Lag (s)",
        ylabel="Mean squared wrapped displacement (rad²)",
        xticks=LAG_SECONDS[::2],
    )
    ax.grid(alpha=0.2)
    ax.legend(title="Fly ID", ncols=5, loc="upper left")
    ax.add_artist(ax.get_legend())
    ax.legend(
        handles=[
            Line2D([], [], color="0.25", label="Observed MSD"),
            Line2D([], [], color="0.25", linestyle="--", label="Least-squares fit"),
        ],
        loc="center right",
    )
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    print(f"\nMedian D = {median:.6f} rad^2/s")
    print(f"95% fly-bootstrap CI = [{low:.6f}, {high:.6f}] rad^2/s "
          f"({BOOTSTRAP_RESAMPLES:,} resamples, seed {BOOTSTRAP_SEED})")
    print(f"Saved {csv_path.relative_to(STUDY_DIR)} and {figure_path.relative_to(STUDY_DIR)}")


if __name__ == "__main__":
    main()
