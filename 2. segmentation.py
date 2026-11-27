#%%
import os

import numpy as np
import tifffile

from picasso.io import load_movie

from segmentation import (
    find_ROIs_max,
    find_ROIs_per_frame,
    find_run_folders,
    labels_to_cell_dataframe,
    make_segmentation_summary,
    save_imagej_rois,
    filter_dynamic_masks_overlap,
)
from tqdm import tqdm
FOLDER = r"D:\Data\Tom e\output"
#%%

run_paths = find_run_folders(FOLDER)

for path_1 in tqdm(run_paths):
    image_path_488 = os.path.join(path_1, "Pat01_488nm.tif")
    image = np.array(load_movie(image_path_488)[0])

    max_mask = find_ROIs_max(image, radius=100, k=0.01, p=1.5, q=20.0, closing_radius=5, min_object_size=250, min_main_size=500, max_distance=50)
    mask = find_ROIs_per_frame(image, max_mask, k=0.01, p=1.5, q=20.0, closing_radius=5, min_object_size=250)
    # Restrict to expanded static territories and filter by overlap
    mask = filter_dynamic_masks_overlap(mask, max_mask, expansion=15, min_overlap=0.5)

    save_imagej_rois(max_mask, path_1)
    linked_df = labels_to_cell_dataframe(mask)

    output_folder = os.path.join(path_1, "cell_detection")
    os.makedirs(output_folder, exist_ok=True)

    linked_df.to_hdf(os.path.join(output_folder, "linked_rois.hdf"), key="df", mode="w", complevel=9, complib="blosc")

    frame_cells_save = mask.astype(np.uint8)
    np.save(os.path.join(output_folder, "rois.npy"), frame_cells_save)
    np.savez_compressed(os.path.join(output_folder, "rois.npz"), rois=frame_cells_save)

    summary = make_segmentation_summary(image, max_mask, mask)
    tifffile.imwrite(os.path.join(output_folder, "overlay_cells.tiff"), summary, photometric="rgb", compression="zlib", compressionargs={"level": 1})
