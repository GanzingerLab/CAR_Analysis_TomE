#%%
import os
import numpy as np
import tifffile
import settings as cfg

from picasso.io import load_movie
from tqdm import tqdm

from segmentation import (
    find_ROIs_max,
    find_ROIs_per_frame,
    find_run_folders,
    labels_to_cell_dataframe,
    make_segmentation_summary,
    save_imagej_rois,
    filter_dynamic_masks_overlap,
)

#%%
run_paths = find_run_folders(cfg.FOLDER)

for path_1 in tqdm(run_paths):
    image_path_488 = os.path.join(path_1, "Pat01_488nm.tif")
    image = np.array(load_movie(image_path_488)[0])

    max_mask = find_ROIs_max(image, radius=cfg.SEG_RADIUS, k=cfg.SEG_K, p=cfg.SEG_P, q=cfg.SEG_Q,
                             closing_radius=cfg.SEG_CLOSING_RADIUS, min_object_size=cfg.SEG_MIN_OBJECT_SIZE,
                             min_main_size=cfg.SEG_MIN_MAIN_SIZE, max_distance=cfg.SEG_MAX_DISTANCE)

    mask = find_ROIs_per_frame(image, max_mask, radius=cfg.SEG_RADIUS, k=cfg.SEG_K, p=cfg.SEG_P, q=cfg.SEG_Q,
                               closing_radius=cfg.SEG_CLOSING_RADIUS, min_object_size=cfg.SEG_MIN_OBJECT_SIZE,
                               n_jobs=cfg.SEG_N_JOBS)

    # Restrict to expanded static territories and filter by overlap
    mask = filter_dynamic_masks_overlap(mask, max_mask, expansion=cfg.SEG_EXPANSION, min_overlap=cfg.SEG_MIN_OVERLAP)

    save_imagej_rois(max_mask, path_1)
    linked_df = labels_to_cell_dataframe(mask)

    output_folder = os.path.join(path_1, "cell_detection")
    os.makedirs(output_folder, exist_ok=True)

    linked_df.to_hdf(os.path.join(output_folder, "linked_rois.hdf"), key="df", mode="w", complevel=9, complib="blosc")

    frame_cells_save = mask.astype(np.uint8)
    np.savez_compressed(os.path.join(output_folder, "rois.npz"), rois=frame_cells_save)

    summary = make_segmentation_summary(image, max_mask, mask, alpha=cfg.SEG_OVERLAY_ALPHA, n_jobs=cfg.SEG_N_JOBS)
    tifffile.imwrite(os.path.join(output_folder, "overlay_cells.tiff"), summary, photometric="rgb", compression="zlib", compressionargs={"level": 1})