# CAR-T analysis tutorial

This guide explains how to execute the pipeline, what the parameters control, how measurements are calculated and where to find the results. Install the dependencies and select the SPIT Python environment first (see [README.md](README.md)).

## 1. Prepare the data and settings

It is strongly recommended to organize the experimental data in a hierarchical folder structure, separating the different experimental variables into individual subfolders. These may include CAR type, CAR expression level, CD19 density, drug treatment, experimental date or any other relevant experimental condition.

For example:

```text
D:\Data\Tom e\
├── 30072026_CAR1CAR2_High\
│   ├── CAR1\Run00001\
│   └── CAR2\Run00001\
└── output\                    # processed images and Run-level results
    └── 30072026_CAR1CAR2_High\
        └── CAR2\Run00001\
```
The exact folder hierarchy can be adapted to the experimental design. However, it is important to maintain a consistent structure across all experiments and use consistent naming conventions for each condition.

Organizing the data in this manner allows experimental metadata to be automatically extracted from the file paths, facilitating the subsequent grouping, filtering, visualization and statistical comparison of the results.

It is recommended to establish the folder structure before starting the analysis, particularly if additional experimental conditions are expected to be introduced throughout the project.

The current metadata extraction function, located in analysis/metadata.py, is adapted to the existing dataset structure. If the folder hierarchy changes or new experimental variables are introduced, this function should be updated accordingly.

The central paths in `settings.py` are:

| Setting | Example/default | Meaning |
| --- | --- | --- |
| `FOLDER` | `D:\Data\Tom e\output` | Directory containing processed Runs. |
| `ROOT_FOLDER` | `os.path.dirname(FOLDER)` | Parent of the processed directory. |
| `ANALYSIS_FOLDER` | `os.path.join(ROOT_FOLDER, "analysis")` | Dataset-level results. |
| `COLOC_OUTPUT` | `os.path.join(ROOT_FOLDER, "cotracks_longer_10frames.csv")` | Selected colocalization IDs used in script 4. |

Script 1 has its own raw-data path and microscope registration settings. If you change a threshold, rerun the dependent steps; changing a setting does not automatically regenerate existing files. Restart the interactive kernel after editing settings or imported modules, then rerun the required cells. Start with a small subset of Runs to check the results before processing the entire dataset.

## 2. Script 1 — SPIT: registration, localization and tracking

### Execution order

Run the settings cell and the affine transformation cell of `1. SPIT.py`. **Stop before localization and tracking.** Execute script 2 to generate cell ROIs, then return to script 1 and execute `localize()`, `roi()`, `link()` and `coloc_tracks()` in order.

Registration crops and aligns the channels so that CD19 and ZAP70 positions can be compared. Picasso identifies and fits spots, SPIT filters localizations to cell ROIs, links them into trajectories, and identifies spatially overlapping tracks. Initial track colocalization is recalculated in script 3 after cluster-associated spots have been excluded.

### Registration settings

| Parameter | Default/example | Description |
| --- | --- | --- |
| `registration_folder` | Existing calibration directory in script 1 | Location of transformation matrices and crop coordinates; replace with the appropriate microscope calibration. |
| `verticalROI` | `[0, 1100]` | Vertical crop limits in pixels. |
| `to_keep` | `[0, None]` | Frame range to process; all frames by default. |
| `ch_width_annapurna`, `ch_width_K2` | 640, 560 px | Channel crop widths. |
| `x_coords_annapurna`, `x_coords_K2` | Dictionaries in script 1 | Horizontal channel crop coordinates; instrument-specific. |

The TIFF-specific settings (`channels`, `microscope`, TIFF crop coordinates and gradients) apply to the alternative TIFF workflow, not necessarily the main execution blocks. Do not change calibration or camera parameters without checking the acquisition configuration.

### Localization settings

| Parameter | Default | Description |
| --- | --- | --- |
| `box` | 7 px | Picasso localization fitting box size, distinct from the 3×3 intensity measurement window. |
| `gradient488`, `gradient638` | 1500 | Net-gradient detection thresholds for the channels analysed here; larger values are more restrictive. |
| `gradient405`, `gradient561` | 200 | Thresholds for other channels. |
| `fit_method` | `lq` | Gaussian spot fitting; `com` is an alternative for spots poorly described by a Gaussian. |
| `camera_info` | Gain 1, baseline 100, sensitivity 0.6, qe 0.9 | Camera calibration settings; qe is retained for compatibility. |
| `transform` | `False` | Optional non-affine correction of localized positions. |
| `plot` | `True` | Generate localization plots. |

### Linking and colocalization settings

| Parameter | Default | Description |
| --- | --- | --- |
| `dt` | `None` | Obtain time interval from metadata; otherwise provide seconds. |
| `roi` | `True` | Filter by cell ROI. |
| `tracker` | `trackpy` | Tracking algorithm. |
| `memory` | 1 | Maximum permitted missing frames during linking. |
| `search` | 15 px | Maximum linking search range. |
| `fil_len` | 20 | Minimum track length filter in frames. |
| `fil_diff` | 0.0002 | Diffusion coefficient cutoff used by SPIT to filter immobile tracks; check SPIT's unit convention before changing. |
| `quick` | `False` | Optional reduced-size quick processing mode. |
| `ch0`, `ch1` | `638`, `488` | Reference and comparison channel identifiers. |
| `th` | 250 nm | Colocalization distance threshold. |
| `min_overlapped_frames` | 5 | Required consecutive overlapping frames for initial colocalization. |
| `min_len_track` | 5 | Minimum track length considered for colocalization. |

Other settings, such as suffixes, control SPIT file conventions. Leave them at their defaults unless needed. The initial SPIT overlap requirement is not the final selection criterion (`MIN_COLOC_FRAMES` in script 3).

### Outputs and checks

SPIT produces registered channel images, localization tables, linked tracks and colocalization results in the processed Run directories. The segmentation code expects `Pat01_488nm.tif`; if the filename differs, adapt the loader in script 2. Confirm correct channel alignment, image orientation, pixel calibration and spot detection quality before continuing. SPIT is an external dependency, so consult its documentation for its complete output schema and naming conventions.

## 3. Script 2 — Cell segmentation

Segmentation uses the registered 488 nm (ZAP70) movie. It generates two complementary masks:

- **Static mask:** the maximum projection defines the region occupied by each cell over the movie. Phansalkar adaptive thresholding, dilation/erosion, removal of small objects and grouping of nearby components are applied. Seeds from the final frame are used in a watershed to separate cells. Additional size, shape and edge-contact criteria reject unsuitable masks.
- **Dynamic mask:** each frame is thresholded and cleaned independently. Connected components are assigned to territories derived from the static mask, maintaining a common cell label over time. The final overlap filter restricts components to expanded territories and rejects components with insufficient overlap with the original static mask.

The static ROI is used by SPIT for cell-level localization filtering. The dynamic masks represent the segmented cell region at each frame and support frame-specific intensity and centroid measurements. They are fluorescence-based regions, not necessarily the entire physical cell boundary.

### Settings

| Parameter | Default | Meaning |
| --- | --- | --- |
| `SEG_RADIUS` | 100 px | Radius of the local Phansalkar thresholding neighbourhood. |
| `SEG_K` | 0.01 | Weight of local intensity standard deviation in the threshold formula. |
| `SEG_P` | 1.5 | Weight of the exponential low-intensity correction. |
| `SEG_Q` | 20.0 | Decay rate of the exponential correction. |
| `SEG_CLOSING_RADIUS` | 5 px | Dilation radius; erosion radius is two pixels smaller. |
| `SEG_MIN_OBJECT_SIZE` | 250 px² | Minimum area for detected components during cleaning. |
| `SEG_MIN_MAIN_SIZE` | 500 px² | Minimum main component area for static cell grouping. |
| `SEG_MAX_DISTANCE` | 50 px | Maximum distance used when grouping disconnected components. |
| `SEG_EXPANSION` | 15 px | Territory expansion used in the final dynamic overlap filter. |
| `SEG_MIN_OVERLAP` | 0.5 | Minimum fraction of each restricted dynamic component overlapping the original static cell mask. |
| `SEG_OVERLAY_ALPHA` | 0.3 | Overlay opacity; visualization only. |
| `SEG_N_JOBS` | -1 | Parallel worker count; -1 uses available CPUs. |

Static and dynamic segmentation share the threshold settings. An internal 5 px territory expansion is separate from `SEG_EXPANSION`. Change thresholding and cleaning parameters only after visually checking the effect on several movies. Reduce the number of workers if memory use becomes excessive.

### Outputs (per Run)

| File | Contents |
| --- | --- |
| `roi<cell_id>.roi` | ImageJ ROI for the static cell contour, stored directly in the Run folder. |
| `cell_detection/rois.npz` | Compressed copy of the mask stack, under key `rois`. |
| `cell_detection/linked_rois.hdf` | Cell features per frame, HDF key `df`. |
| `cell_detection/overlay_cells.tiff` | RGB segmentation QC movie. |

The mask array is indexed `[frame, y, x]`; 0 is background and positive integers identify cells. The feature table contains `frame`, `cell_id`, `label`, `x`, `y`, `area` and bounding-box columns `bbox_x0`, `bbox_x1`, `bbox_y0`, `bbox_y1`. Centroids and bounding boxes are in pixels, area in pixels². Convert area to µm² with `area * (NM_PER_PIXEL / 1000)**2` if the calibration is correct.

Inspect the overlay for merged cells, missed cells and unstable boundaries. **Rerunning segmentation deletes previous numbered ROI files and recreates them**, and can change cell IDs. Rerun the ROI filtering and downstream analysis after segmentation changes. Once satisfied, finish script 1.

## 4. Script 3 — Cluster detection and refined tracking

This step distinguishes localized spots (small, diffraction-limited signals) from larger detected fluorescent structures. It calls postSPIT's Difference of Gaussians (DoG) detector for each channel, combines spot and cluster results, removes spots inside detected clusters, retracks the remaining spots and recalculates colocalization. This avoids treating spots inside larger clusters as independent tracked spots in the downstream analysis.

### Settings

| Parameter | Default | Meaning |
| --- | --- | --- |
| `CD19_SMALL_FACTOR` | 2.0 | Threshold multiplier for small-scale CD19 DoG detections. |
| `CD19_LARGE_FACTOR` | 2.5 | Threshold multiplier for large-scale CD19 DoG detections. |
| `ZAP70_SMALL_FACTOR` | 0.5 | Threshold multiplier for small-scale ZAP70 DoG detections. |
| `ZAP70_LARGE_FACTOR` | 1.5 | Threshold multiplier for large-scale ZAP70 DoG detections. |
| `CLUSTER_N_WORKERS` | 4 | Number of workers for cluster detection. |
| `CLUSTER_OVERWRITE` | True | Recompute existing cluster results. |
| `COMBINE_OVERWRITE` | True | Recompute combined spot and cluster measurements. |
| `COMBINE_SAVE_VIDEOS` | True | Save combined analysis visualization movies. |
| `RETRACK_OVERWRITE` | True | Recompute refined tracks. |
| `RECOLOC_OVERWRITE` | True | Recompute refined colocalizations. |
| `MIN_COLOC_FRAMES` | 10 | Minimum number of overlapping frames for selected colocalizations (inclusive). |

Higher threshold multipliers generally make detection more restrictive. The exact Gaussian scales and other detector defaults are defined in the installed postSPIT version; they are not specified by this script. Inspect the combined visualization movies for both channels to check for over- or under-detection. The overwrite switches are independent; take care not to mix old and new results when changing detection parameters.

### Outputs

Relevant files used by subsequent steps include:

- `cluster_analysis/clusters_638nm.hdf` and `clusters_488nm.hdf`: detected cluster measurements, including `frame`, `cell_id`, `norm_sum_int`.
- `cluster_analysis_spots_filtered/638nm_roi_locs_nm.csv` and `488nm_roi_locs_nm.csv`: filtered localizations, including `t`, `cell_id`, `norm_intensity_im`.
- `cluster_analysis_spots_filtered/638nm_roi_locs_nm_trackpy_ColocsTracks.csv`: refined colocalized trajectories.
- `cluster_analysis_spots_filtered/638nm_roi_locs_nm_trackpy_ColocsTracks_stats.hdf`: statistics of refined colocalizations, including overlap frames, cell ID and colocalization ID.
- `COLOC_OUTPUT` (default `cotracks_longer_10frames.csv`): dataset-level list with `folder` and `colocID`, selected using `num_frames_coloc >= MIN_COLOC_FRAMES`.

Missing statistics files are skipped and counted. Check the printed counts; if no files can be processed, the selection step may fail rather than generate a usable table.

## 5. Script 4 — Track speeds, intensities and directionality

This analysis uses only the colocalizations selected in script 3. It reads the refined CD19 and ZAP70 trajectories, their colocalization statistics, registered movies and dynamic cell masks. The two analysis sections calculate instantaneous measurements and long-term CD19 displacement metrics, respectively.

| Setting | Default | Meaning |
| --- | --- | --- |
| `NM_PER_PIXEL` | 90.16 nm/px | Physical pixel size used for converting centroids and image coordinates. Confirm this matches the microscope and SPIT calibration. |
| `FINAL_CENTROID_N_FRAMES` | 10 | Number of final movie frames considered when averaging the final cell centroid; only frames containing that cell contribute. |

### Instantaneous measurements

Velocity is the distance between successive localized positions divided by their elapsed time (nm/s). Frame times are calculated using the time interval from metadata. The first displacement or a measurement with missing positions can be undefined. Fluorescence intensity is the mean in a 3×3 pixel window centered on the spot, divided by the median of the entire corresponding image frame in that channel. It is dimensionless and is not background-subtracted intensity or an absolute molecule count.

Radial movement is measured relative to two reference points: the static ROI centroid and the dynamic centroid of the cell in each frame. Directionality is the cosine between the displacement vector and the vector pointing from the initial spot position toward the reference center: +1 is directly inward, 0 is perpendicular and −1 is directly outward. A zero-length displacement or radial vector makes the cosine undefined. Radial speed can be calculated from either the change in distance to the center or the projection of the displacement toward the center divided by the elapsed time. These are not identical, particularly for a moving dynamic centroid.

Track measurements are divided into `pre` (before the first colocalized frame), `during` (from first to last colocalized frame, inclusive) and `post` (after the last colocalized frame). The during phase spans the overlap interval, not necessarily just the frames in which both spots were detected. Summary measurements use the available finite data; `n_frames` counts phase rows and is not necessarily the number of valid measurements for every metric.

### Long-term directionality

Four CD19 landmarks define the net displacement over longer intervals:

| Landmark | Definition |
| --- | --- |
| `loc0` | First CD19 track position. |
| `loc1` | CD19 position at the start of colocalization. |
| `loc2` | CD19 position at the end of colocalization. |
| `loc3` | Last CD19 track position. |

All six pairwise combinations are evaluated when the required landmarks exist. The consecutive transitions `loc0-loc1`, `loc1-loc2` and `loc2-loc3` correspond to before, during and after colocalization. The reference center is either the static cell centroid or the mean dynamic centroid over the last `FINAL_CENTROID_N_FRAMES` frames of the movie. Directionality uses net displacement rather than the sum of stepwise directions. A positive value indicates net displacement toward the reference centroid's initial direction; it need not imply the endpoint is closer if the displacement overshoots the centroid.

### Outputs (in `ANALYSIS_FOLDER`)

**`all_cotracks_radial_velocity_intensity_stats.csv`** — one row per selected colocalization, particle and available phase.

| Column | Meaning |
| --- | --- |
| `run`, `cell_id`, `colocID` | Run, cell and colocalization identifiers. |
| `particle` | `CD19` or `Zap70`. |
| `timing` | `pre`, `during` or `post`. |
| `n_frames` | Number of rows in the phase. |
| `avg_speed` | Mean instantaneous speed (nm/s). |
| `avg_intensity`, `median_intensity` | Mean and median normalized spot intensity. |
| `directionality_static`, `directionality_dynamic` | Mean stepwise directional cosine. |
| `avg_radial_speed_static`, `avg_radial_speed_dynamic` | Mean inward speed from changes in distance to centroid (nm/s). |
| `avg_projected_radial_speed_static`, `avg_projected_radial_speed_dynamic` | Mean displacement projected toward the centroid per second (nm/s). |
| `slope_distance_static`, `slope_distance_dynamic` | Linear fit slope of distance to center versus time (nm/s); negative indicates decreasing distance. |

**`all_cotracks_radial_velocity_intensity_timepoints.csv`** — one row per colocalization, particle and timepoint, with identifiers, `t` (frame), `time_s`, `phase`, `velocity`, `intensity`, `disp` (nm) and the following metrics for each `_static` and `_dynamic` reference:

- `dist_to_center`: distance to centroid (nm).
- `radial_component`: projected inward displacement (nm).
- `radial_fraction` / `angle_cos`: directional cosine.
- `radial_speed`: projected inward displacement per second (nm/s).
- `delta_dist`: change in distance to centroid (nm).
- `radial_speed_from_dist`: negative change in distance divided by elapsed time (nm/s).

**`long_term_directionality.csv`** — one row per colocalization and landmark pair. Includes `run`, `cell_id`, `colocID`, `from`, `to`, `transition` (consecutive pairs only), `moved_distance` (net displacement in nm), `duration_s` (elapsed seconds) and `dist_to_center`, `directionality`, `radial_component`, `radial_velocity` with `_static` and `_final` suffixes. The distance to center is evaluated at the starting landmark. `loc1-loc2` duration is elapsed time, not the number of colocalized frames times the interval.

**`failed_runs_speeds_intensity.csv`** — failed instantaneous analysis Runs and errors, written if failures occur. Inspect console output for failures in long-term directionality as well. A failed Run may contribute partially generated long-term measurements; review failures before using the combined table.

## 6. Script 5 — Whole-synapse integrated intensity

This script analyses all dynamically segmented cell frames, not only the selected colocalized tracks. It quantifies the detected fluorescence in spots and clusters separately for each channel.

| Setting | Default | Meaning |
| --- | --- | --- |
| `SPOT_AREA` | 9 px² | Area of the 3×3 spot measurement window. Must agree with the upstream spot intensity calculation; do not change independently. |

For each cell and valid frame:

1. Multiply each retained spot's normalized mean image intensity (`norm_intensity_im`) by `SPOT_AREA` and sum across spots.
2. Sum the normalized integrated intensity (`norm_sum_int`) of detected clusters.
3. Add the spot and cluster sums to obtain total detected integrated intensity.

A frame is valid if the dynamic cell mask contains that cell. If no spots or clusters are detected in a valid frame, the corresponding contribution is set to zero. Frames without the cell mask are not included. The total is a measure of **detected fluorescence**, not a direct integral of every pixel in the cell ROI. The upstream normalization and detection methods are determined by postSPIT; check that implementation before interpreting absolute signal levels.

### Outputs (in `ANALYSIS_FOLDER`)

**`whole_synapse_intensity_per_frame.csv`** — one row per cell and valid frame, with `run`, `cell_id`, `frame` and `spots_sum`, `clusters_sum`, `total_sum` columns for both channels (`_zap` and `_cd`).

**`whole_synapse_integrated_intensity.csv`** — one row per cell. For each of `spots`, `clusters` and `total`, the script reports temporal `mean`, `median` and `max`, for example `total_mean_zap`, `total_mean_cd`, `clusters_max_zap`. `n_frames_zap` and `n_frames_cd` give the number of valid frames. Columns ending in `_ratio` are the ZAP70 statistic divided by the corresponding CD19 statistic, e.g. `total_mean_ratio = total_mean_zap / total_mean_cd`. These ratios of temporal summaries are not the average of framewise ratios. Non-positive CD19 denominators produce missing ratios.

**`whole_synapse_failed_runs.csv`** — failed Run paths and error messages, if any.

## 7. Script 6 — Average tracks aligned to colocalization onset

This step uses the timepoint table from script 4 and the refined colocalization statistics from script 3. Each track pair is aligned to its first colocalized frame, so that relative frame zero is colocalization onset. Measurements after the last colocalized frame are removed.

| Setting | Default | Meaning |
| --- | --- | --- |
| `MIN_COLOC_FRAMES` | 10 | Minimum number of colocalized frames. |
| `AVG_BEFORE` | -2 | Required earliest relative frame (at least this far before onset). |
| `AVG_AFTER` | 5 | Required latest relative frame is `AVG_AFTER - 1`, i.e. +4 by default. |

The coverage filter uses the minimum and maximum relative frames across the track pair, not a requirement for complete valid observations from each particle in every frame. Relative frame is `t_corr = t - start_coloc`; relative time in seconds is `time_corr_s = t_corr * dt`. If frame intervals differ between experiments, grouping by frame is not equivalent to grouping by physical time.

The aligned timepoints are saved as **`tracks_aligned_to_colocalization.csv`** in `ANALYSIS_FOLDER`, before experimental metadata are added in the main script. The table contains the original measurements plus `start_coloc`, `end_coloc`, `t_corr` and `time_corr_s`.

The main script then adds metadata and groups by `CAR`, `expression`, `particle` and `t_corr`. The default measurement is `velocity`, summarized using the geometric mean of positive finite values. An arithmetic method is also available. The average table contains `mean`, `sem`, `ci_low`, `ci_high` and `n`. Despite their names, `ci_low` and `ci_high` represent ±1 SEM (back-transformed from log space for the geometric method), **not 95% confidence intervals**. The plotted shaded region shows these bounds. `n` counts observations contributing at each relative frame and can vary over time.

The default figure separates expression levels into panels, with a line for each CAR/particle combination. Its x-axis is relative frames, y-axis velocity in nm/s; default limits are −50 to 50 frames and 0 to 150 nm/s. Edit the measurement, grouping or axes in script 6 to explore other time-dependent quantities. The average table and figure are not automatically saved by the default plotting section.

## 8. Script 7 — Exploratory plots and statistics

Run the first cell of `7. plotting.py` to load the track summary, long-term directionality and whole-synapse intensity CSV files. Metadata are added automatically. Each subsequent `#%%` cell creates a separate figure. The plots are adapted for the current CAR and expression metadata, without assuming ligand densities, affinity labels or maturation classifications.

| Plot | Estimate and uncertainty | Statistical comparison |
| --- | --- | --- |
| Velocity before/during | Geometric mean and 95% CI | Between-CAR Welch t-test on log velocities within each expression and phase. |
| Paired velocity fold change | Geometric mean and 95% CI | One-sample t-test on log fold changes versus zero; between-CAR Welch t-test on logs. |
| Small-cluster intensity | Median and 95% bootstrap CI | Between-CAR two-sided label-permutation test of median difference. |
| Paired intensity fold change | Back-transformed log median and 95% bootstrap CI | Two-sided sign-flip test on log changes; between-CAR permutation test on logs. |
| Small-cluster ZAP70/CD19 ratio | Geometric mean and 95% CI | Between-CAR Welch t-test on log ratios. |
| Paired ratio of ratios | Geometric mean and 95% CI | One-sample and between-CAR Welch t-tests on logs, respectively. |
| Long-term directionality | Median and 95% bootstrap CI | No test in this panel. |
| Paired directionality change | Median and 95% bootstrap CI | One-sided sign-flip test for a positive change. |
| Whole-synapse integrated intensity | Boxplot and individual cells; geometric mean and 95% CI in summary table | Welch t-tests on logs, comparing expression levels within CARs and CARs within expression levels. |

The geometric confidence interval is a Student-t interval calculated in log space and exponentiated. Bootstrap intervals use 5,000 resamples; permutation tests use 10,000 permutations. The default resampling seed is 42. Log-based calculations exclude non-positive and non-finite observations. Paired comparisons require both selected phases for the same Run and colocalization ID. The small-cluster ratio uses phase-specific median intensities for the two particles, requiring a positive CD19 denominator. The whole-synapse plot additionally requires `total_mean_cd > 20` when plotting `total_mean_ratio`.

### Changing a plot

Edit the particle or measurement in the corresponding cell. Particle names are case-sensitive (`CD19`, `Zap70`); use the actual column names from the output tables. For example:

```python
particle = 'Zap70'
data = tracks[tracks.particle == particle]
fig, summary, pvals = plot_summary(data, 'avg_speed', ['pre', 'during'], ylabel='Velocity (nm/s)')
```

For a whole-synapse plot, change the measurement to `total_mean_cd`, `spots_mean_zap`, `clusters_mean_zap`, `total_mean_ratio` or another available column. For long-term directionality, choose `reference = 'static'` or `'final'`. CAR groups and expression panels are determined from the data.

The figure functions return `fig`, `summary` and `pvals`. These can be inspected in VS Code or saved explicitly, for example:

```python
fig.savefig(os.path.join(cfg.ANALYSIS_FOLDER, 'velocity.png'), dpi=300, bbox_inches='tight')
summary.to_csv(os.path.join(cfg.ANALYSIS_FOLDER, 'velocity_summary.csv'), index=False)
pvals.to_csv(os.path.join(cfg.ANALYSIS_FOLDER, 'velocity_pvalues.csv'), index=False)
```

Use a different output filename for each plot. A within-group p-value is stored in the `p_within` column of the summary table; `pvals` contains between-group comparisons and can be empty for panels without them. Annotations show numerical p-values, not significance stars.

### Statistical interpretation

These are exploratory comparisons inherited from the earlier analysis methodology (Nguyen et al. 2027). Individual track pairs or cells are treated as observations; repeated observations from the same cell, Run or experimental day are not accounted for by a hierarchical model. No multiple-comparison correction is applied. These tests are not automatically appropriate for final biological conclusions. Establish the independent experimental units, planned contrasts and correction strategy before reporting inferential statistics. The Welch tests on logs assume independent observations and approximately normal log-scale distributions; paired sign-flip tests assume symmetry of differences under the null, and between-group permutation tests require exchangeability under the null. The one-sided directionality test is appropriate only for a prespecified hypothesis of increased inward directionality.

## 9. Troubleshooting and rerunning the analysis

- **Import error:** confirm the VS Code interpreter and interactive kernel both point to the SPIT environment and the dependencies are installed there. Restart the kernel after updating editable packages.
- **No Runs found:** check `FOLDER` and that the Run directories begin with `Run`.
- **Missing image or statistics file:** check the expected filenames and completion of the preceding steps. Do not silently substitute results from a different processing version.
- **Poor segmentation or cluster detection:** inspect the overlay movies and adjust parameters on a small representative subset first.
- **Empty plots:** check the metadata labels, phase names, measurement columns and availability of valid/positive values. Paired plots require observations in both phases.
- **Unexpected sample counts:** inspect missing measurements, failed Runs and track or cell IDs. Use full paths with IDs to avoid mixing experiments.

When changing registration or localization, repeat all dependent analyses. When changing segmentation, rerun ROI filtering, tracking and colocalization before script 3. When changing cluster thresholds, rerun the dependent steps in script 3 and regenerate scripts 4–7. If only a plotting option changes, rerun the relevant figure cell. Preserve the settings and package versions used for each completed dataset to make the analysis reproducible.
