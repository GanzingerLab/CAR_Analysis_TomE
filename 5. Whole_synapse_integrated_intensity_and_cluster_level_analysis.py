#%% Imports
import os
import pandas as pd
import settings as cfg

from tqdm import tqdm
from segmentation import find_run_folders
from analysis import analyze_run_intensities

CHANNELS = {"Zap70": "488nm", "CD19": "638nm"}

run_paths = find_run_folders(cfg.FOLDER)

#%% Process all Runs

results = []
all_frames = []
failed_runs = []

for folder in tqdm(run_paths, desc="Whole-synapse intensity"):
    try:
        merged, frames = analyze_run_intensities(folder, CHANNELS, spot_area=cfg.SPOT_AREA)

        if merged is None:
            continue

        results.append(merged)
        all_frames.append(frames)

    except Exception as error:
        failed_runs.append({"run": folder, "error": str(error)})
        print(f"FAILED: {folder}: {error}")

#%% Save results

os.makedirs(cfg.ANALYSIS_FOLDER, exist_ok=True)

if not results:
    raise RuntimeError("No Runs were successfully analyzed.")

final_result = pd.concat(results, ignore_index=True)
final_frames = pd.concat(all_frames, ignore_index=True)

final_result.to_csv(os.path.join(cfg.ANALYSIS_FOLDER, "whole_synapse_integrated_intensity.csv"), index=False)
final_frames.to_csv(os.path.join(cfg.ANALYSIS_FOLDER, "whole_synapse_intensity_per_frame.csv"), index=False)

print(f"Runs analyzed: {len(results)}")
print(f"Cells analyzed: {len(final_result)}")
print(f"Cell-frame measurements: {len(final_frames)}")
print(f"Failed Runs: {len(failed_runs)}")

if failed_runs:
    pd.DataFrame(failed_runs).to_csv(os.path.join(cfg.ANALYSIS_FOLDER, "whole_synapse_failed_runs.csv"), index=False)