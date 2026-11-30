import os
import numpy as np
import pandas as pd
import settings as cfg

from pathlib import Path
from tqdm import tqdm
from postSPIT.io_utils import get_time_interval


def prepare_average_tracks(df, min_coloc_frames=cfg.MIN_COLOC_FRAMES, before=cfg.AVG_BEFORE, after=cfg.AVG_AFTER):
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


def add_metadata(df):
    df = df.copy()

    paths = df["run"].apply(lambda p: Path(p))

    df["CAR"] = paths.apply(lambda p: p.parent.name)
    df["expression"] = paths.apply(lambda p: p.parent.parent.name.split("_")[-1])

    return df