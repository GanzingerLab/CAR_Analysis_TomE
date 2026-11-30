#%% Imports
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import settings as cfg

from analysis import prepare_average_tracks, average_tracks, add_metadata

#%% Align tracks to colocalization onset

path = os.path.join(cfg.ANALYSIS_FOLDER, "all_cotracks_radial_velocity_intensity_timepoints.csv")

df = pd.read_csv(path)

aligned_tracks = prepare_average_tracks(df, min_coloc_frames=cfg.MIN_COLOC_FRAMES, before=cfg.AVG_BEFORE, after=cfg.AVG_AFTER)

aligned_tracks.to_csv(os.path.join(cfg.ANALYSIS_FOLDER, "tracks_aligned_to_colocalization.csv"), index=False)

print(f"Selected colocalizations: {aligned_tracks[['run', 'colocID']].drop_duplicates().shape[0]}")
print(f"Measurements: {len(aligned_tracks)}")

#%% Add experimental metadata

aligned_tracks = add_metadata(aligned_tracks)

print(aligned_tracks[["CAR", "expression"]].value_counts())

#%% Average velocities

grouped = aligned_tracks.groupby(["CAR", "expression", "particle", "t_corr"])

avg_velocity = average_tracks(grouped, measurement="velocity", method="geometric")

#%% Plot average velocities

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