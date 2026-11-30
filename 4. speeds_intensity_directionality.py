#%% Imports
import os
import pandas as pd
import settings as cfg
from tqdm import tqdm
from analysis import analyze_instantaneous_tracks, analyze_long_term_directionality

#%% Instantaneous speeds, intensity, directionality and phase statistics

os.makedirs(cfg.ANALYSIS_FOLDER, exist_ok=True)
tracks_to_analyze = pd.read_csv(cfg.COLOC_OUTPUT)

all_results = []
all_timepoints = []
failed_runs = []

for folder, subdf in tqdm(tracks_to_analyze.groupby("folder"), desc="Analyzing Runs"):
    try:
        results, timepoints = analyze_instantaneous_tracks(folder, subdf, nm_per_pixel=cfg.NM_PER_PIXEL)
        all_results.extend(results)

        if not timepoints.empty:
            all_timepoints.append(timepoints)

    except Exception as error:
        failed_runs.append({"run": folder, "error": str(error)})
        print(f"FAILED: {folder}: {error}")

all_results_df = pd.DataFrame(all_results)
all_timepoints_df = pd.concat(all_timepoints, ignore_index=True) if all_timepoints else pd.DataFrame()

summary_file = os.path.join(cfg.ANALYSIS_FOLDER, "all_cotracks_radial_velocity_intensity_stats.csv")
timepoints_file = os.path.join(cfg.ANALYSIS_FOLDER, "all_cotracks_radial_velocity_intensity_timepoints.csv")

all_results_df.to_csv(summary_file, index=False)
all_timepoints_df.to_csv(timepoints_file, index=False)

print(f"Saved {len(all_results_df)} phase summaries: {summary_file}")
print(f"Saved {len(all_timepoints_df)} timepoints: {timepoints_file}")

if failed_runs:
    pd.DataFrame(failed_runs).to_csv(os.path.join(cfg.ANALYSIS_FOLDER, "failed_runs_speeds_intensity.csv"), index=False)
    print(f"Failed Runs: {len(failed_runs)} (see failed_runs_speeds_intensity.csv)")

#%% Long-term directionality between landmarks

all_results = []

for folder, subdf in tqdm(tracks_to_analyze.groupby("folder"), desc="Long-term directionality"):
    try:
        all_results.extend(analyze_long_term_directionality(folder, subdf, n_frames=cfg.FINAL_CENTROID_N_FRAMES, nm_per_pixel=cfg.NM_PER_PIXEL))

    except Exception as error:
        print(f"FAILED: {folder}: {error}")

directionalities = pd.DataFrame(all_results)

# Identify consecutive landmark transitions
transition_pairs = {("loc0", "loc1"), ("loc1", "loc2"), ("loc2", "loc3")}

directionalities["transition"] = [
    f"{a}-{b}" if (a, b) in transition_pairs else pd.NA
    for a, b in zip(directionalities["from"], directionalities["to"])
]

output = os.path.join(cfg.ANALYSIS_FOLDER, "long_term_directionality.csv")
os.makedirs(os.path.dirname(output), exist_ok=True)
directionalities.to_csv(output, index=False)

print(f"Saved {len(directionalities)} measurements to {output}")