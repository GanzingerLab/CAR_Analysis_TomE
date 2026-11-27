#%%
import os
from postSPIT import tirf_analysis as ta
import pandas as pd 
from tensorflow.keras.models import load_model
from segmentation import find_run_folders
from tqdm import tqdm
dataset = ta.Dataset_combined_analysis(r"D:\Data\Tom e\output")


#%% Step 3: Cluster detection
# CD19 (638 nm)
dataset.analyze_clusters_dog(ch='ch0', small_factor=2.0, large_factor=2.5, n_workers=4, overwrite=True)
# ZAP70 (488 nm)
dataset.analyze_clusters_dog(ch='ch1', small_factor=0.5, large_factor=1.5, n_workers=4, overwrite=True)

# Step 4: Remove spots within clusters and calculate intensities
dataset.combine_spots_clusters(ch='ch0', save_videos=True, overwrite=True)
dataset.combine_spots_clusters(ch='ch1', save_videos=True, overwrite=True)
#
# Step 5: Retrack filtered spots
dataset.retrack(overwrite=True)

# Step 6: Recalculate colocalization
dataset.recoloc_tracks(overwrite=True)

#%%
#Generate file with colocalization tracks longer than 10 frames
FOLDER = r"D:\Data\Tom e\output"
OUTPUT = r"D:\Data\Tom e\cotracks_longer_10frames.csv"

run_paths = find_run_folders(FOLDER)

results = []
failed_runs = []

for run in tqdm(run_paths):
    cotracks_path = os.path.join(run, "cluster_analysis_spots_filtered", "638nm_roi_locs_nm_trackpy_ColocsTracks_stats.hdf")

    if not os.path.exists(cotracks_path):
        failed_runs.append(run)
        continue

    cotracks = pd.read_hdf(cotracks_path)
    selected = cotracks.loc[cotracks["num_frames_coloc"] >= 10, ["colocID"]].copy()
    selected["folder"] = run
    results.append(selected[["folder", "colocID"]])

final_results = pd.concat(results, ignore_index=True)
final_results.to_csv(OUTPUT, index=False)

print(f"Runs found: {len(run_paths)}")
print(f"Runs missing colocalization results: {len(failed_runs)}")
print(f"Colocalized tracks >= 10 frames: {len(final_results)}")
print(f"Saved to: {OUTPUT}")

