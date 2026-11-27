import os
import re

import numpy as np
import pandas as pd

from roifile import ImagejRoi
from skimage.measure import find_contours, regionprops
from tqdm import tqdm
import glob

def find_run_folders(path):
    run_pattern = re.compile(r'^Run*')
    run_paths = []
    for root, dirs, files in os.walk(path):
        matching_dirs = [d for d in dirs if run_pattern.match(d)]
        for d in matching_dirs:
            run_paths.append(os.path.join(root, d))
        dirs[:] = [d for d in dirs if not run_pattern.match(d)]
    return run_paths


def save_imagej_rois(label_image, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    # Remove previous cell ROIs
    for roi_file in glob.glob(os.path.join(output_folder, "roi[0-9]*.roi")):
        os.remove(roi_file)

    height, width = label_image.shape

    for cell_id in np.unique(label_image):
        if cell_id == 0:
            continue

        mask = label_image == cell_id

        # Padding ensures closed contours, including at image boundaries
        mask_padded = np.pad(mask, pad_width=1, mode="constant", constant_values=False)

        contours = find_contours(mask_padded, 0.5)
        if not contours:
            continue

        contour = max(contours, key=len)

        # Remove padding offset and restrict coordinates to image boundaries
        points = np.column_stack((contour[:, 1] - 1, contour[:, 0] - 1))
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)

        roi = ImagejRoi.frompoints(points)
        roi.name = f"roi{cell_id}"
        roi.tofile(os.path.join(output_folder, f"roi{cell_id}.roi"))

# def save_imagej_rois(label_image, output_folder):
#     os.makedirs(output_folder, exist_ok=True)

#     # Remove previous cell ROIs
#     for roi_file in glob.glob(os.path.join(output_folder, "roi[0-9]*.roi")):
#         os.remove(roi_file)

#     for cell_id in np.unique(label_image):
#         if cell_id == 0:
#             continue
#         mask = label_image == cell_id
#         contours = find_contours(mask, 0.5)
#         if not contours:
#             continue
#         contour = max(contours, key=len)
#         points = np.column_stack((contour[:, 1], contour[:, 0]))
#         roi = ImagejRoi.frompoints(points)
#         roi.name = f"roi{cell_id}"
#         roi.tofile(os.path.join(output_folder, f"roi{cell_id}.roi"))


def labels_to_cell_dataframe(label_stack):
    rows = []

    for frame in tqdm(range(label_stack.shape[0]), desc="Extracting cell features"):
        for rp in regionprops(label_stack[frame]):
            y, x = rp.centroid
            y0, x0, y1, x1 = rp.bbox
            rows.append({
                "frame": frame, "x": float(x), "y": float(y),
                "label": int(rp.label), "cell_id": int(rp.label),
                "area": float(rp.area),
                "bbox_x0": int(x0), "bbox_x1": int(x1),
                "bbox_y0": int(y0), "bbox_y1": int(y1)
            })

    return pd.DataFrame(rows)
