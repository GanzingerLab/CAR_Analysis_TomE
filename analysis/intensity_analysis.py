import os
import numpy as np
import pandas as pd
import settings as cfg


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


def calculate_frame_intensities(folder, channel, valid_frames, spot_area=cfg.SPOT_AREA):
    """Calculate spot, cluster and total intensity for each cell and valid frame."""

    spots_path = os.path.join(folder, "cluster_analysis_spots_filtered", f"{channel}_roi_locs_nm.csv")
    clusters_path = os.path.join(folder, "cluster_analysis", f"clusters_{channel}.hdf")

    if not os.path.exists(spots_path):
        raise FileNotFoundError(spots_path)
    if not os.path.exists(clusters_path):
        raise FileNotFoundError(clusters_path)

    spots = pd.read_csv(spots_path)
    clusters = pd.read_hdf(clusters_path)

    # Spot intensity: normalized mean intensity x spot area
    spots = spots[["t", "cell_id", "norm_intensity_im"]].copy()
    spots["spot_intensity"] = spots["norm_intensity_im"] * spot_area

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


def analyze_run_intensities(folder, channels, spot_area=cfg.SPOT_AREA):
    """Calculate whole-synapse intensities and intensity ratios for one Run."""

    valid_frames = get_valid_cell_frames(folder)

    if valid_frames.empty:
        print(f"No segmented cells: {folder}")
        return None, None

    channel_summaries = []
    channel_frames = []

    for particle, channel in channels.items():
        suffix = "zap" if particle == "Zap70" else "cd"

        frame_df = calculate_frame_intensities(folder, channel, valid_frames, spot_area=spot_area)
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
    for metric in ("spots_mean", "spots_median", "spots_max", "clusters_mean", "clusters_median", "clusters_max", "total_mean", "total_median", "total_max"):
        zap = merged[f"{metric}_zap"]
        cd = merged[f"{metric}_cd"]

        merged[f"{metric}_ratio"] = zap.div(cd.where(cd > 0))

    merged.insert(0, "run", folder)

    # Combine per-frame measurements
    frames = channel_frames[0].merge(channel_frames[1], on=["frame", "cell_id"], how="outer")
    frames.insert(0, "run", folder)

    return merged, frames