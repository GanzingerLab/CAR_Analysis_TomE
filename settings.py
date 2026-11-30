import os
#General settings
FOLDER = r"D:\Data\Tom e\output"  # Root directory containing the Run folders.
ROOT_FOLDER = os.path.dirname(FOLDER)  # Parent directory of the output folder.

#Cell segmentation
# Phansalkar thresholding
SEG_RADIUS = 100  # Radius of the local thresholding neighbourhood (pixels).
SEG_K = 0.01  # Weight of the local intensity standard deviation.
SEG_P = 1.5  # Weight of the exponential correction for low-intensity regions.
SEG_Q = 20.0  # Decay rate of the exponential intensity correction.

# Morphological cleaning
SEG_CLOSING_RADIUS = 5  # Dilation radius (pixels); erosion radius is two pixels smaller.
SEG_MIN_OBJECT_SIZE = 250  # Minimum area of detected objects (pixels²).

# Static cell segmentation
SEG_MIN_MAIN_SIZE = 500  # Minimum area to identify a main cell component (pixels²).
SEG_MAX_DISTANCE = 50  # Maximum distance for grouping disconnected cell components (pixels).

# Dynamic mask filtering
SEG_EXPANSION = 15  # Expansion of the reference cell mask for overlap filtering (pixels).
SEG_MIN_OVERLAP = 0.5  # Minimum overlap fraction required to retain a detection.

# Segmentation overlay
SEG_OVERLAY_ALPHA = 0.3  # Opacity of the segmentation overlay (0–1).

# Parallel processing
SEG_N_JOBS = -1  # Number of parallel workers for segmentation (-1 uses all available CPUs).

#Cell analysis
# CD19 cluster detection (ch0)
CD19_SMALL_FACTOR = 2.0  # Threshold factor for small cluster detection.
CD19_LARGE_FACTOR = 2.5  # Threshold factor for large cluster detection.

# ZAP70 cluster detection (ch1)
ZAP70_SMALL_FACTOR = 0.5  # Threshold factor for small cluster detection.
ZAP70_LARGE_FACTOR = 1.5  # Threshold factor for large cluster detection.

# Processing settings
CLUSTER_N_WORKERS = 4  # Number of parallel workers for cluster detection.
CLUSTER_OVERWRITE = True  # Overwrite existing cluster detection results?
COMBINE_OVERWRITE = True  # Overwrite existing combined spot and cluster results?
COMBINE_SAVE_VIDEOS = True  # Save videos of combined spots and clusters?
RETRACK_OVERWRITE = True  # Overwrite existing retracking results?
RECOLOC_OVERWRITE = True  # Overwrite existing colocalization results?

# Colocalized track filtering
MIN_COLOC_FRAMES = 10  # Minimum number of colocalized frames required.
COLOC_OUTPUT = os.path.join(ROOT_FOLDER, f"cotracks_longer_{MIN_COLOC_FRAMES}frames.csv")  # File containing selected colocalized

# Speeds, intensity and directionality
NM_PER_PIXEL = 90.16  # Physical pixel size (nm/pixel).
ANALYSIS_FOLDER = os.path.join(os.path.dirname(FOLDER), "analysis")  # Folder for analysis results.
FINAL_CENTROID_N_FRAMES = 10  # Number of final video frames used to calculate the final cell centroid.

# Whole-synapse integrated intensity
SPOT_AREA = 9  # Area used for spot intensity measurements (3x3 pixels).

# Average tracks
AVG_BEFORE = -2  # Earliest relative frame required before colocalization.
AVG_AFTER = 5  # Number of frames required from colocalization onset.