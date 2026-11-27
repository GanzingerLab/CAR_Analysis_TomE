#%%
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from postSPIT.io_utils import get_time_interval

FOLDER = r"D:\Data\Tom e\output"
ANALYSIS_FOLDER = r"D:\Data\Tom e\analysis"

MIN_COLOC_FRAMES = 10
BEFORE = -2
AFTER = 5

#%%

def prepare_average_tracks(df, min_coloc_frames=10, before=-2, after=5):
    results = []

    for folder, subdf in tqdm(df.groupby("run"), desc="Aligning tracks"):
        path = os.path.join(folder, "cluster_analysis_spots_filtered", "638nm_roi_locs_nm_trackpy_ColocsTracks_stats.hdf")

        if not os.path.exists(path):
            print(f"Missing statistics: {folder}")
            continue

        stats = pd.read_hdf(path)
        stats = stats[stats["num_frames_coloc"] >= min_coloc_frames].copy()

        if stats.empty:
            continue

        meta = stats[["colocID", "overlap_t"]].copy()
        meta["start_coloc"] = meta["overlap_t"].apply(lambda x: x[0])
        meta["end_coloc"] = meta["overlap_t"].apply(lambda x: x[-1])

        tracks = subdf.merge(meta.drop(columns="overlap_t"), on="colocID", how="inner")

        if tracks.empty:
            continue

        tracks["t_corr"] = tracks["t"] - tracks["start_coloc"]

        # Check temporal coverage using both particles together
        ranges = tracks.groupby("colocID")["t_corr"].agg(tmin="min", tmax="max")

        valid = ranges[(ranges["tmin"] <= before) & (ranges["tmax"] >= after - 1)].index
        tracks = tracks[tracks["colocID"].isin(valid)].copy()

        # Keep measurements up to the end of colocalization
        tracks = tracks[tracks["t"] <= tracks["end_coloc"]].copy()

        dt = get_time_interval(folder)
        tracks["time_corr_s"] = tracks["t_corr"] * dt

        results.append(tracks)

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)

def average_tracks(grouped, measurement="velocity", method="geometric"):

    def calculate(group):
        values = group[measurement].to_numpy(dtype=float)
        values = values[np.isfinite(values)]

        if method == "geometric":
            values = np.log(values[values > 0])
        elif method != "arithmetic":
            raise ValueError("method must be 'geometric' or 'arithmetic'")

        n = len(values)

        if n == 0:
            return pd.Series({"mean": np.nan, "sem": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": 0})

        mean = np.mean(values)
        sem = np.std(values, ddof=1) / np.sqrt(n) if n > 1 else np.nan

        if method == "geometric":
            return pd.Series({
                "mean": np.exp(mean),
                "sem": np.exp(mean) * sem,
                "ci_low": np.exp(mean - sem) if n > 1 else np.nan,
                "ci_high": np.exp(mean + sem) if n > 1 else np.nan,
                "n": n
            })

        return pd.Series({
            "mean": mean,
            "sem": sem,
            "ci_low": mean - sem if n > 1 else np.nan,
            "ci_high": mean + sem if n > 1 else np.nan,
            "n": n
        })

    return grouped.apply(calculate).reset_index()
#%%
path = os.path.join(ANALYSIS_FOLDER, "all_cotracks_radial_velocity_intensity_timepoints.csv")

df = pd.read_csv(path)

aligned_tracks = prepare_average_tracks(
    df,
    min_coloc_frames=MIN_COLOC_FRAMES,
    before=BEFORE,
    after=AFTER
)

aligned_tracks.to_csv(os.path.join(ANALYSIS_FOLDER, "tracks_aligned_to_colocalization.csv"), index=False)

print(f"Selected colocalizations: {aligned_tracks[['run', 'colocID']].drop_duplicates().shape[0]}")
print(f"Measurements: {len(aligned_tracks)}")
#%% Add experimental metadata

from pathlib import Path

def add_metadata(df):
    df = df.copy()

    paths = df["run"].apply(lambda p: Path(p))

    df["CAR"] = paths.apply(lambda p: p.parent.name)
    df["expression"] = paths.apply(lambda p: p.parent.parent.name.split("_")[-1])

    return df

aligned_tracks = add_metadata(aligned_tracks)

print(aligned_tracks[["CAR", "expression"]].value_counts())
#%% Average velocities

grouped = aligned_tracks.groupby(["CAR", "expression", "particle", "t_corr"])

avg_velocity = average_tracks(grouped, measurement="velocity", method="geometric")
#%% Plot average tracks
#%% Plot average velocities

import matplotlib.pyplot as plt
import numpy as np

expressions = sorted(avg_velocity["expression"].dropna().unique())

fig, axes = plt.subplots(1, len(expressions), figsize=(6 * len(expressions), 4), sharey=True)
axes = np.atleast_1d(axes)

for ax, expression in zip(axes, expressions):
    sub = avg_velocity[avg_velocity["expression"] == expression]

    for (car, particle), group in sub.groupby(["CAR", "particle"]):
        group = group.sort_values("t_corr")

        ax.plot(group["t_corr"], group["mean"], linewidth=2, label=f"{car} | {particle}")
        ax.fill_between(group["t_corr"], group["ci_low"], group["ci_high"], alpha=0.2)

    ax.axvline(0, color="black", linestyle="--", alpha=0.5)
    ax.set_title(f"{expression} expression")
    ax.set_xlabel("Frames relative to colocalization onset")
    ax.set_ylim(0, 150)
    ax.set_xlim(-50, 50)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Velocity (nm/s)")

plt.tight_layout()
plt.show()