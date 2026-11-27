#%% Imports and settings
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from postSPIT import tirf_analysis as ta
from skimage.measure import regionprops_table
from postSPIT.io_utils import get_time_interval
FOLDER = r"D:\Data\Tom e"
TRACK_SELECTION_FILE = os.path.join(FOLDER, "cotracks_longer_10frames.csv")
OUTPUT_FOLDER = os.path.join(FOLDER, "analysis")
NM_PER_PIXEL = 90.16


def get_dynamic_centroids(folder, nm_per_pixel=NM_PER_PIXEL):
    path = os.path.join(folder, "cell_detection", "rois.npz")

    with np.load(path) as data:
        rois = data["rois"]

    results = []

    for frame, mask in enumerate(rois):
        props = regionprops_table(mask, properties=("label", "centroid"))

        df = pd.DataFrame({
            "t": frame,
            "cell_id": props["label"],
            "center_y_nm": props["centroid-0"] * nm_per_pixel,
            "center_x_nm": props["centroid-1"] * nm_per_pixel
        })

        results.append(df)

    return pd.concat(results, ignore_index=True)

def compute_radial_metrics(tracks, stats, dynamic_centroids, nm_per_pixel=90.16, t_col="time_s", coloc_col="colocID"):
    """
    Calculate radial motion metrics relative to both static and dynamic cell centroids.

    Static centroid: obtained from SPIT colocalization statistics.
    Dynamic centroid: obtained from the per-frame segmentation masks.

    Track coordinates and centroid coordinates are expressed in nm.
    Distances are returned in nm, speeds in nm/s, and directionality is dimensionless.
    """
    tracks = tracks.copy()

    # Attach cell IDs if they are not already present
    if "cell_id" not in tracks.columns:
        cell_map = stats[[coloc_col, "cell_id"]].drop_duplicates(coloc_col)
        tracks = tracks.merge(cell_map, on=coloc_col, how="left", validate="many_to_one")

    # Attach dynamic centroids (already in nm)
    tracks = tracks.merge(
        dynamic_centroids[["t", "cell_id", "center_x_nm", "center_y_nm"]],
        on=["t", "cell_id"], how="left", validate="many_to_one"
    )

    # Static centroids from SPIT statistics
    # Assumes SPIT stores these centroid coordinates in pixels
    centroid_map = {}
    for cid, g in stats.groupby(coloc_col):
        centroid = np.asarray(g["centroid"].iloc[0], dtype=float).reshape(-1, 2)[0]
        centroid_map[cid] = centroid * nm_per_pixel

    radial_cols = [
        "dist_to_center",
        "radial_component",
        "radial_fraction",
        "radial_speed",
        "delta_dist",
        "radial_speed_from_dist",
        "angle_cos"
    ]

    # Initialize output columns
    for particle in (0, 1):
        tracks[f"disp_{particle}"] = np.nan
        for reference in ("static", "dynamic"):
            for col in radial_cols:
                tracks[f"{col}_{reference}_{particle}"] = np.nan

    def _compute_metrics_arrays(x, y, t, cx, cy):
        rx = cx - x
        ry = cy - y

        dist = np.sqrt(rx**2 + ry**2)

        dx = np.diff(x)
        dy = np.diff(y)
        dt = np.diff(t)
        dt_safe = np.where(dt <= 0, np.nan, dt)

        disp = np.sqrt(dx**2 + dy**2)

        # Radial vector at the beginning of each displacement
        rnorm = np.sqrt(rx[:-1]**2 + ry[:-1]**2)
        dot = dx * rx[:-1] + dy * ry[:-1]

        radial_component = np.full_like(disp, np.nan)
        valid = rnorm > 0
        radial_component[valid] = dot[valid] / rnorm[valid]

        radial_fraction = np.full_like(disp, np.nan)
        valid = (disp > 0) & (rnorm > 0)
        radial_fraction[valid] = dot[valid] / (disp[valid] * rnorm[valid])

        radial_speed = radial_component / dt_safe

        delta_dist = np.diff(dist)
        radial_speed_from_dist = -delta_dist / dt_safe

        def pad(a):
            return np.concatenate([[np.nan], a])

        return {
            "dist_to_center": dist,
            "disp": pad(disp),
            "radial_component": pad(radial_component),
            "radial_fraction": pad(radial_fraction),
            "radial_speed": pad(radial_speed),
            "delta_dist": pad(delta_dist),
            "radial_speed_from_dist": pad(radial_speed_from_dist),
            "angle_cos": pad(radial_fraction)
        }

    # Process each colocalized track
    for cid, g in tracks.groupby(coloc_col, sort=False):
        if cid not in centroid_map:
            continue

        g = g.sort_values(t_col)
        idxs = g.index.to_numpy()
        t = g[t_col].to_numpy(float)

        cx_static, cy_static = centroid_map[cid]

        cx_dynamic = g["center_x_nm"].to_numpy(float)
        cy_dynamic = g["center_y_nm"].to_numpy(float)

        for particle in (0, 1):
            x = g[f"x_{particle}"].to_numpy(float)
            y = g[f"y_{particle}"].to_numpy(float)

            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(t)

            if valid.sum() < 2:
                continue

            # Static centroid
            metrics_static = _compute_metrics_arrays(
                x[valid], y[valid], t[valid], cx_static, cy_static
            )

            # Dynamic centroid
            metrics_dynamic = _compute_metrics_arrays(
                x[valid], y[valid], t[valid], cx_dynamic[valid], cy_dynamic[valid]
            )

            tracks.loc[idxs[valid], f"disp_{particle}"] = metrics_static["disp"]

            for col in radial_cols:
                tracks.loc[idxs[valid], f"{col}_static_{particle}"] = metrics_static[col]
                tracks.loc[idxs[valid], f"{col}_dynamic_{particle}"] = metrics_dynamic[col]

    return tracks

def compute_velocities(df):
    """
    Compute instantaneous velocities for each particle track.

    Velocities are computed per-channel ('track.id_0' and 'track.id_1')
    and for colocalized tracks ('colocID'), using the physical time
    column 'time_s'.

    The velocity is computed as frame-to-frame displacement divided by frame-to-frame
    time difference using 'time_s'.

    Parameters
    ----------
    tracks : pd.DataFrame
        Colocalizing tracks from SPIT

    Returns
    -------
    pd.DataFrame
        Copy of `df` with additional columns for each particle:
    """
    # Particle 0 velocity (per track.id_0), computed as sqrt(dx^2 + dy^2) / dt.

    df['velocity_0'] = df.groupby('track.id_0').apply(
        lambda g: np.sqrt(g['x_0'].diff()**2 + g['y_0'].diff()**2) / g['time_s'].diff()
    ).reset_index(level=0, drop=True)
    # Particle 1 velocity (per track.id_1).
    df['velocity_1'] = df.groupby('track.id_1').apply(
        lambda g: np.sqrt(g['x_1'].diff()**2 + g['y_1'].diff()**2) / g['time_s'].diff()
    ).reset_index(level=0, drop=True)
    # Colocalized track velocity (per colocID) from combined (x, y) coordinates
    df['velocity_coloc'] = df.groupby('colocID').apply(
        lambda g: np.sqrt(g['x'].diff()**2 + g['y'].diff()**2) / g['time_s'].diff()
    ).reset_index(level=0, drop=True)

    return df

def compute_intensities(df, ch0, ch1, nm2px,):
    """
    Add per-row normalized 3x3 patch intensities from image stacks.

     For each row in `df` (when coordinates exist):
      - Use frame index = int(df['t'])
      - Channel 0 (CD19): compute mean intensity in a 3x3 patch centered at (y_0, x_0)
        and normalize by the frame median.
      - Channel 1 (ZAP70): compute mean intensity in a 3x3 patch centered at (y_1, x_1)
        and normalize by the frame median.
    Parameters
    ----------
    df : pd.DataFrame
        Colocalizing tracks from SPIT
    ch0 : Image stack for channel 0 with shape (T, H, W).
    ch1 : Image stack for channel 1 with shape (T, H, W).
    nm2px : Conversion factor from nm to pixels.
    Returns
    -------
    pd.DataFrame
        Copy of `df` with added columns:
          - 'im_int_0'
          - 'im_int_1'
    """
    df = df.copy()
    # Initialize intensity columns with NaNs (will be filled where coordinates exist).
    df['im_int_0'] = np.nan
    df['im_int_1'] = np.nan

    # precompute per-frame medians once for background normalization of the image
    ch0_meds = np.array([np.median(fr) for fr in ch0], dtype=float)
    ch1_meds = np.array([np.median(fr) for fr in ch1], dtype=float)

    def patch3x3_mean(img, ys, xs):
        # vectorized 3x3 mean at multiple (y,x) locations (ys/xs are int arrays)
        return (
            img[ys-1, xs-1] + img[ys-1, xs] + img[ys-1, xs+1] +
            img[ys,   xs-1] + img[ys,   xs] + img[ys,   xs+1] +
            img[ys+1, xs-1] + img[ys+1, xs] + img[ys+1, xs+1]
        ) / 9.0

    #channel 0
    m0 = df['y_0'].notna() & df['x_0'].notna()
    if m0.any():
        # Frame indices for valid rows.
        t0 = df.loc[m0, 't'].astype(int).to_numpy()
        # Convert nm coordinates to pixel indices (integer) and clip to safe patch centers.
        y0 = (df.loc[m0, 'y_0'].to_numpy() / nm2px).astype(int)
        x0 = (df.loc[m0, 'x_0'].to_numpy() / nm2px).astype(int)
        H0, W0 = ch0[0].shape
        y0 = np.clip(y0, 1, H0 - 2)
        x0 = np.clip(x0, 1, W0 - 2)
        # Compute normalized patch mean per row, iterating per unique frame for efficiency.
        im0 = np.empty_like(t0, dtype=float)
        for fr in np.unique(t0):
            sel = (t0 == fr) # boolean mask selecting rows that belong to this frame
            frame = ch0[fr] # 2D image for this frame
            im0[sel] = patch3x3_mean(frame, y0[sel], x0[sel]) / ch0_meds[fr] #vectorized calculation of means for each localization 

        df.loc[m0, 'im_int_0'] = im0

    # channel 1
    m1 = df['y_1'].notna() & df['x_1'].notna()
    if m1.any():
        t1 = df.loc[m1, 't'].astype(int).to_numpy()
        y1 = (df.loc[m1, 'y_1'].to_numpy() / nm2px).astype(int)
        x1 = (df.loc[m1, 'x_1'].to_numpy() / nm2px).astype(int)

        H1, W1 = ch1[0].shape
        y1 = np.clip(y1, 1, H1 - 2)
        x1 = np.clip(x1, 1, W1 - 2)

        im1 = np.empty_like(t1, dtype=float)
        for fr in np.unique(t1):
            sel = (t1 == fr)
            frame = ch1[fr]
            im1[sel] = patch3x3_mean(frame, y1[sel], x1[sel]) / ch1_meds[fr]

        df.loc[m1, 'im_int_1'] = im1

    return df

def filter_and_compute_stats(tracks, stats, subdf, folder, dt, coloc_col="colocID", t_col="time_s"):
    all_results = []
    all_timepoints = []

    coloc_ids = subdf[coloc_col].unique()
    tracks_f = tracks[tracks[coloc_col].isin(coloc_ids)].copy()

    for track_id, g in tracks_f.groupby(coloc_col, sort=False):
        g = g.sort_values(t_col).reset_index(drop=True)

        st = stats.loc[stats[coloc_col] == track_id]
        if st.empty:
            continue

        cell_id = st["cell_id"].iloc[0]
        overlap_frames = np.asarray(st["overlap_t"].iloc[0], dtype=float)

        if len(overlap_frames) == 0:
            continue

        start_sec = overlap_frames[0] * dt
        end_sec = overlap_frames[-1] * dt

        time = g[t_col].to_numpy(float)

        pre = time < start_sec
        during = (time >= start_sec) & (time <= end_sec)
        post = time > end_sec

        phases = {"pre": pre, "during": during, "post": post}

        # Per-timepoint measurements
        for particle, suffix in [("CD19", "0"), ("Zap70", "1")]:
            df = pd.DataFrame({
                "run": folder,
                "cell_id": cell_id,
                "colocID": track_id,
                "particle": particle,
                "t": g["t"].to_numpy(),
                "time_s": time,
                "phase": np.where(pre, "pre", np.where(during, "during", "post")),
                "velocity": g[f"velocity_{suffix}"].to_numpy(),
                "intensity": g[f"im_int_{suffix}"].to_numpy(),
                "disp": g[f"disp_{suffix}"].to_numpy()
            })

            for reference in ("static", "dynamic"):
                for metric in ("dist_to_center", "radial_component", "radial_fraction",
                               "radial_speed", "delta_dist", "radial_speed_from_dist", "angle_cos"):
                    df[f"{metric}_{reference}"] = g[f"{metric}_{reference}_{suffix}"].to_numpy()

            all_timepoints.append(df)

        # Summary measurements for each particle and phase
        for particle, suffix in [("CD19", "0"), ("Zap70", "1")]:
            for timing, mask in phases.items():
                if not mask.any():
                    continue

                v = g[f"velocity_{suffix}"].to_numpy(float)[mask]
                inten = g[f"im_int_{suffix}"].to_numpy(float)[mask]

                row = {
                    "run": folder,
                    "cell_id": cell_id,
                    "colocID": track_id,
                    "particle": particle,
                    "timing": timing,
                    "n_frames": int(mask.sum()),
                    "avg_speed": np.nanmean(v) if np.isfinite(v).any() else np.nan,
                    "avg_intensity": np.nanmean(inten) if np.isfinite(inten).any() else np.nan,
                    "median_intensity": np.nanmedian(inten) if np.isfinite(inten).any() else np.nan
                }

                for reference in ("static", "dynamic"):
                    ang = g[f"angle_cos_{reference}_{suffix}"].to_numpy(float)[mask]
                    rs = g[f"radial_speed_from_dist_{reference}_{suffix}"].to_numpy(float)[mask]
                    projected_rs = g[f"radial_speed_{reference}_{suffix}"].to_numpy(float)[mask]
                    dist = g[f"dist_to_center_{reference}_{suffix}"].to_numpy(float)[mask]
                    tseg = time[mask]

                    ok = np.isfinite(tseg) & np.isfinite(dist)

                    slope = (
                        np.polyfit(tseg[ok], dist[ok], 1)[0]
                        if ok.sum() > 1 and len(np.unique(tseg[ok])) > 1
                        else np.nan
                    )

                    row[f"directionality_{reference}"] = np.nanmean(ang) if np.isfinite(ang).any() else np.nan
                    row[f"avg_radial_speed_{reference}"] = np.nanmean(rs) if np.isfinite(rs).any() else np.nan
                    row[f"avg_projected_radial_speed_{reference}"] = np.nanmean(projected_rs) if np.isfinite(projected_rs).any() else np.nan
                    row[f"slope_distance_{reference}"] = slope

                all_results.append(row)

    all_timepoints_df = pd.concat(all_timepoints, ignore_index=True) if all_timepoints else pd.DataFrame()

    return all_results, all_timepoints_df

def safe_cos(dx, dy, rx, ry):
    """
    Compute cosine of the angle between a displacement vector and a radial-to-center vector.
    """
    #calculate dot product of the movement vector and the distance to the center vector
    dot = dx * rx + dy * ry
    #calculate magnitude of movement vector
    D = np.hypot(dx, dy)
    #calculate magnitude of distance to the center vector
    R = np.hypot(rx, ry)
    #if the magnitudes are not 0, calculate the dot the angle between the two vectors and return them. 
    if D == 0 or R == 0:
        return np.nan, D, R
    return dot / (D * R), D, R

#%% Instantaneous speeds, intensity, directionality and phase statistics
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
tracks_to_analyze = pd.read_csv(TRACK_SELECTION_FILE)

all_results = []
all_timepoints = []
failed_runs = []

for folder, subdf in tqdm(tracks_to_analyze.groupby("folder"), desc="Analyzing Runs"):
    try:
        print(f"Analyzing {folder}")
        run = ta.Combined_analysis(folder, ch0_hint="638nm", ch1_hint="488nm")
        tracks = run.cotracks_outside_clusters.copy()
        stats = run.cotracks_outside_clusters_stats
        ch0 = run.tracked.ch0
        ch1 = run.tracked.ch1
        dt = get_time_interval(folder)

        tracks = tracks[tracks["colocID"].isin(subdf["colocID"])].copy()
        if tracks.empty:
            print("No selected tracks in this Run")
            continue

        tracks["time_s"] = tracks["t"] * dt

        tracks = compute_velocities(tracks)
        tracks = compute_intensities(tracks, ch0, ch1, nm2px=90.16)

        dynamic_centroids = get_dynamic_centroids(folder, nm_per_pixel=90.16)
        tracks = compute_radial_metrics(tracks, stats, dynamic_centroids, nm_per_pixel=90.16)

        results, timepoints = filter_and_compute_stats(tracks, stats, subdf, folder, dt)
        all_results.extend(results)

        if not timepoints.empty:
            all_timepoints.append(timepoints)

    except Exception as error:
        failed_runs.append({"run": folder, "error": str(error)})
        print(f"FAILED: {folder}: {error}")

all_results_df = pd.DataFrame(all_results)
all_timepoints_df = pd.concat(all_timepoints, ignore_index=True) if all_timepoints else pd.DataFrame()

summary_file = os.path.join(OUTPUT_FOLDER, "all_cotracks_radial_velocity_intensity_stats.csv")
timepoints_file = os.path.join(OUTPUT_FOLDER, "all_cotracks_radial_velocity_intensity_timepoints.csv")
all_results_df.to_csv(summary_file, index=False)
all_timepoints_df.to_csv(timepoints_file, index=False)
print(f"Saved {len(all_results_df)} phase summaries: {summary_file}")
print(f"Saved {len(all_timepoints_df)} timepoints: {timepoints_file}")
if failed_runs:
    pd.DataFrame(failed_runs).to_csv(os.path.join(OUTPUT_FOLDER, "failed_runs_speeds_intensity.csv"), index=False)
    print(f"Failed Runs: {len(failed_runs)} (see failed_runs_speeds_intensity.csv)")

#%% Long-term directionality between landmarks, compared to the centroid at the end. 
from itertools import combinations
def get_final_centroids(folder, n_frames=10, nm_per_pixel=90.16):
    path = os.path.join(folder, "cell_detection", "rois.npz")

    with np.load(path) as data:
        total_frames = data["rois"].shape[0]

    centroids = get_dynamic_centroids(folder, nm_per_pixel=nm_per_pixel)
    centroids = centroids[centroids["t"] >= total_frames - n_frames]

    final_centroids = centroids.groupby("cell_id", as_index=False).agg(
        center_x_nm=("center_x_nm", "mean"),
        center_y_nm=("center_y_nm", "mean"),
        n_frames_centroid=("t", "nunique")
    )

    return final_centroids

NM_PER_PIXEL = 90.16

all_results = []

for folder, subdf in tqdm(tracks_to_analyze.groupby("folder"), desc="Long-term directionality"):
    try:
        base = os.path.join(folder, "cluster_analysis_spots_filtered")
        tracks = pd.read_csv(os.path.join(base, "638nm_roi_locs_nm_trackpy_ColocsTracks.csv"))
        stats = pd.read_hdf(os.path.join(base, "638nm_roi_locs_nm_trackpy_ColocsTracks_stats.hdf"))

        final_centroids = get_final_centroids(folder, n_frames=10, nm_per_pixel=NM_PER_PIXEL)
        final_centroid_map = final_centroids.set_index("cell_id")[["center_x_nm", "center_y_nm"]].to_dict("index")

        run = ta.Combined_analysis(folder, ch0_hint="638nm", ch1_hint="488nm")
        frame_interval = get_time_interval(folder)

        for track_id in subdf["colocID"].unique():
            st = stats.loc[stats["colocID"] == track_id]
            if st.empty:
                continue

            st = st.iloc[0]
            cell_id = st["cell_id"]

            # Static centroid from ImageJ ROI (pixels -> nm)
            center_static = np.asarray(st["centroid"], dtype=float).reshape(-1, 2)[0] * NM_PER_PIXEL

            # Final centroid averaged over the last 10 video frames (already nm)
            final = final_centroid_map.get(cell_id)
            center_final = np.array([final["center_x_nm"], final["center_y_nm"]]) if final is not None else np.array([np.nan, np.nan])

            overlap = np.asarray(st["overlap_t"], dtype=int)
            if len(overlap) == 0:
                continue

            start, end = overlap[0], overlap[-1]

            tr = tracks.loc[tracks["colocID"] == track_id, ["t", "x_0", "y_0"]].dropna().copy()
            tr = tr.sort_values("t").drop_duplicates("t")

            if tr.empty:
                continue

            tr_by_t = tr.set_index("t")

            if start not in tr_by_t.index or end not in tr_by_t.index:
                continue

            # Four landmarks: start track, start coloc, end coloc, end track
            locs = {
                "loc0": (tr["x_0"].iat[0], tr["y_0"].iat[0], tr["t"].iat[0]),
                "loc1": (tr_by_t.at[start, "x_0"], tr_by_t.at[start, "y_0"], start),
                "loc2": (tr_by_t.at[end, "x_0"], tr_by_t.at[end, "y_0"], end),
                "loc3": (tr["x_0"].iat[-1], tr["y_0"].iat[-1], tr["t"].iat[-1])
            }

            for p1, p2 in combinations(locs, 2):
                x1, y1, t1 = locs[p1]
                x2, y2, t2 = locs[p2]

                dx, dy = x2 - x1, y2 - y1
                dt = (t2 - t1) * frame_interval

                result = {
                    "run": folder,
                    "cell_id": cell_id,
                    "colocID": track_id,
                    "from": p1,
                    "to": p2,
                    "moved_distance": np.hypot(dx, dy),
                    "duration_s": dt
                }

                for reference, center in [("static", center_static), ("final", center_final)]:
                    cx, cy = center
                    rx, ry = cx - x1, cy - y1

                    cos_theta, D, R = safe_cos(dx, dy, rx, ry)
                    radial_component = D * cos_theta if np.isfinite(cos_theta) else np.nan

                    result[f"dist_to_center_{reference}"] = R
                    result[f"directionality_{reference}"] = cos_theta
                    result[f"radial_component_{reference}"] = radial_component
                    result[f"radial_velocity_{reference}"] = radial_component / dt if dt > 0 else np.nan

                all_results.append(result)

    except Exception as error:
        print(f"FAILED: {folder}: {error}")

directionalities = pd.DataFrame(all_results)

# Identify consecutive landmark transitions
transition_pairs = {("loc0", "loc1"), ("loc1", "loc2"), ("loc2", "loc3")}

directionalities["transition"] = [
    f"{a}-{b}" if (a, b) in transition_pairs else pd.NA
    for a, b in zip(directionalities["from"], directionalities["to"])
]

output = r"D:\Data\Tom e\analysis\long_term_directionality.csv"
os.makedirs(os.path.dirname(output), exist_ok=True)
directionalities.to_csv(output, index=False)

print(f"Saved {len(directionalities)} measurements to {output}")