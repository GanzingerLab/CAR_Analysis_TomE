#%%
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from segmentation import find_run_folders

FOLDER = r"D:\Data\Tom e\output"
OUTPUT_FOLDER = r"D:\Data\Tom e\analysis"

CHANNELS = {"Zap70": "488nm", "CD19": "638nm"}
SPOT_AREA = 9  # 3x3 pixel region

run_paths = find_run_folders(FOLDER)


#%% Functions

def get_valid_cell_frames(folder):
    """Return every (frame, cell_id) where the dynamic segmentation contains the cell."""
    path = os.path.join(folder, "cell_detection", "rois.npz")

    with np.load(path) as data:
        rois = data["rois"]

        records = []
        for frame, mask in enumerate(rois):
            cell_ids = np.unique(mask)
            cell_ids = cell_ids[cell_ids > 0]

            records.extend((frame, int(cell_id)) for cell_id in cell_ids)

    return pd.DataFrame(records, columns=["frame", "cell_id"])


def calculate_frame_intensities(folder, channel, valid_frames):
    """Calculate spot, cluster and total intensity for each cell and valid frame."""

    spots_path = os.path.join(folder, "cluster_analysis_spots_filtered", f"{channel}_roi_locs_nm.csv")
    clusters_path = os.path.join(folder, "cluster_analysis", f"clusters_{channel}.hdf")

    if not os.path.exists(spots_path):
        raise FileNotFoundError(spots_path)
    if not os.path.exists(clusters_path):
        raise FileNotFoundError(clusters_path)

    spots = pd.read_csv(spots_path)
    clusters = pd.read_hdf(clusters_path)

    # Spot intensity: normalized mean intensity x 9 pixels
    spots = spots[["t", "cell_id", "norm_intensity_im"]].copy()
    spots["spot_intensity"] = spots["norm_intensity_im"] * SPOT_AREA

    spots_frame = (
        spots.groupby(["t", "cell_id"], as_index=False)["spot_intensity"]
        .sum()
        .rename(columns={"t": "frame", "spot_intensity": "spots_sum"})
    )

    # Cluster intensity: sum of normalized integrated intensities
    clusters_frame = (
        clusters.groupby(["frame", "cell_id"], as_index=False)["norm_sum_int"]
        .sum()
        .rename(columns={"norm_sum_int": "clusters_sum"})
    )

    # Start with every frame in which the cell is present
    df = valid_frames.copy()

    df = df.merge(spots_frame, on=["frame", "cell_id"], how="left", validate="one_to_one")
    df = df.merge(clusters_frame, on=["frame", "cell_id"], how="left", validate="one_to_one")

    # No detected spots/clusters in a valid frame -> zero intensity
    df[["spots_sum", "clusters_sum"]] = df[["spots_sum", "clusters_sum"]].fillna(0)

    df["total_sum"] = df["spots_sum"] + df["clusters_sum"]

    return df


def summarize_cell_intensities(df, suffix):
    """Calculate temporal mean, median and maximum intensity for each cell."""

    summary = df.groupby("cell_id", as_index=False).agg(
        n_frames=("frame", "nunique"),
        spots_mean=("spots_sum", "mean"),
        spots_median=("spots_sum", "median"),
        spots_max=("spots_sum", "max"),
        clusters_mean=("clusters_sum", "mean"),
        clusters_median=("clusters_sum", "median"),
        clusters_max=("clusters_sum", "max"),
        total_mean=("total_sum", "mean"),
        total_median=("total_sum", "median"),
        total_max=("total_sum", "max")
    )

    return summary.rename(columns={col: f"{col}_{suffix}" for col in summary.columns if col != "cell_id"})


#%% Process all Runs

results = []
all_frames = []
failed_runs = []

for folder in tqdm(run_paths, desc="Whole-synapse intensity"):
    try:
        valid_frames = get_valid_cell_frames(folder)

        if valid_frames.empty:
            print(f"No segmented cells: {folder}")
            continue

        channel_summaries = []
        channel_frames = []

        for particle, channel in CHANNELS.items():
            suffix = "zap" if particle == "Zap70" else "cd"

            frame_df = calculate_frame_intensities(folder, channel, valid_frames)
            summary = summarize_cell_intensities(frame_df, suffix)

            frame_df = frame_df.rename(columns={
                "spots_sum": f"spots_sum_{suffix}",
                "clusters_sum": f"clusters_sum_{suffix}",
                "total_sum": f"total_sum_{suffix}"
            })

            channel_summaries.append(summary)
            channel_frames.append(frame_df)

        # Combine per-cell summaries
        merged = channel_summaries[0].merge(channel_summaries[1], on="cell_id", how="outer")

        # Ratios between Zap70 and CD19
        for metric in ("spots_mean", "spots_median", "spots_max",
                       "clusters_mean", "clusters_median", "clusters_max",
                       "total_mean", "total_median", "total_max"):

            zap = merged[f"{metric}_zap"]
            cd = merged[f"{metric}_cd"]

            merged[f"{metric}_ratio"] = zap.div(cd.where(cd > 0))

        merged.insert(0, "run", folder)
        results.append(merged)

        # Combine per-frame measurements
        frames = channel_frames[0].merge(channel_frames[1], on=["frame", "cell_id"], how="outer")
        frames.insert(0, "run", folder)
        all_frames.append(frames)

    except Exception as error:
        failed_runs.append({"run": folder, "error": str(error)})
        print(f"FAILED: {folder}: {error}")


#%% Save results

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

if not results:
    raise RuntimeError("No Runs were successfully analyzed.")

final_result = pd.concat(results, ignore_index=True)
final_frames = pd.concat(all_frames, ignore_index=True)

final_result.to_csv(os.path.join(OUTPUT_FOLDER, "whole_synapse_integrated_intensity.csv"), index=False)
final_frames.to_csv(os.path.join(OUTPUT_FOLDER, "whole_synapse_intensity_per_frame.csv"), index=False)

print(f"Runs analyzed: {len(results)}")
print(f"Cells analyzed: {len(final_result)}")
print(f"Cell-frame measurements: {len(final_frames)}")
print(f"Failed Runs: {len(failed_runs)}")

if failed_runs:
    pd.DataFrame(failed_runs).to_csv(os.path.join(OUTPUT_FOLDER, "whole_synapse_failed_runs.csv"), index=False)