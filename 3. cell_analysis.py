#%%
import os
import pandas as pd
import settings as cfg

from postSPIT import tirf_analysis as ta
from segmentation import find_run_folders
from tqdm import tqdm

dataset = ta.Dataset_combined_analysis(cfg.FOLDER)

#%% Cluster detection

# CD19 (638 nm)
dataset.analyze_clusters_dog(ch='ch0', small_factor=cfg.CD19_SMALL_FACTOR, large_factor=cfg.CD19_LARGE_FACTOR, n_workers=cfg.CLUSTER_N_WORKERS, overwrite=cfg.CLUSTER_OVERWRITE)

# ZAP70 (488 nm)
dataset.analyze_clusters_dog(ch='ch1', small_factor=cfg.ZAP70_SMALL_FACTOR, large_factor=cfg.ZAP70_LARGE_FACTOR, n_workers=cfg.CLUSTER_N_WORKERS, overwrite=cfg.CLUSTER_OVERWRITE)

#%% Remove spots within clusters and calculate intensities

dataset.combine_spots_clusters(ch='ch0', save_videos=cfg.COMBINE_SAVE_VIDEOS, overwrite=cfg.COMBINE_OVERWRITE)
dataset.combine_spots_clusters(ch='ch1', save_videos=cfg.COMBINE_SAVE_VIDEOS, overwrite=cfg.COMBINE_OVERWRITE)

#%% Retrack filtered spots

dataset.retrack(overwrite=cfg.RETRACK_OVERWRITE)

#%% Recalculate colocalization

dataset.recoloc_tracks(overwrite=cfg.RECOLOC_OVERWRITE)

#%% Generate file with selected colocalized tracks

run_paths = find_run_folders(cfg.FOLDER)

results = []
failed_runs = []

for run in tqdm(run_paths):
    cotracks_path = os.path.join(run, "cluster_analysis_spots_filtered", "638nm_roi_locs_nm_trackpy_ColocsTracks_stats.hdf")

    if not os.path.exists(cotracks_path):
        failed_runs.append(run)
        continue

    cotracks = pd.read_hdf(cotracks_path)
    selected = cotracks.loc[cotracks["num_frames_coloc"] >= cfg.MIN_COLOC_FRAMES, ["colocID"]].copy()
    selected["folder"] = run
    results.append(selected[["folder", "colocID"]])

final_results = pd.concat(results, ignore_index=True)
final_results.to_csv(cfg.COLOC_OUTPUT, index=False)

print(f"Runs found: {len(run_paths)}")
print(f"Runs missing colocalization results: {len(failed_runs)}")
print(f"Colocalized tracks >= {cfg.MIN_COLOC_FRAMES} frames: {len(final_results)}")
print(f"Saved to: {cfg.COLOC_OUTPUT}")