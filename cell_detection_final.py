#%%
import os
import re

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from picasso.io import load_movie
from scipy.ndimage import distance_transform_edt
from skimage.measure import find_contours, label, regionprops
from skimage.morphology import (
    binary_dilation,
    binary_erosion,
    disk,
    remove_small_holes,
    remove_small_objects,
)
from skimage.segmentation import expand_labels, find_boundaries, watershed
from tqdm import tqdm
from roifile import ImagejRoi
#%%
def phansalkar_threshold(image_stack, radius=15, k=0.25, p=2.0, q=10.0):
    """
        Apply Phansalkar local thresholding per frame.
    
        Parameters
        ----------
        image_stack : np.ndarray
            2D or 3D array of images (frames, height, width).
        radius : int, optional
            Local window radius, by default 15.
        k : float, optional
            Phansalkar parameter k, by default 0.25.
        p : float, optional
            Phansalkar parameter p, by default 2.0.
        q : float, optional
            Phansalkar parameter q, by default 10.0.
    
        Returns
        -------
        np.ndarray
            Binary thresholded image or stack of same shape.
"""
    window_size = (radius * 2) + 1

    def threshold_single(image):
        image = image / np.max(image) if np.max(image) > 0 else image
        mean = cv2.blur(image, (window_size, window_size))
        mean_sq = cv2.blur(image**2, (window_size, window_size))
        std = np.sqrt(mean_sq - mean**2)
        threshold = mean * (1 + p * np.exp(-q * mean) + k * ((std / 0.5) - 1))
        return image > threshold

    if image_stack.ndim == 2:
        return threshold_single(image_stack)
    elif image_stack.ndim == 3:
        # Process each frame independently and stack results
        binary_stack = np.zeros_like(image_stack, dtype=bool)
        for i in range(image_stack.shape[0]):
            binary_stack[i] = threshold_single(image_stack[i])
        return binary_stack
    else:
        raise ValueError("Input must be 2D or 3D numpy array")

def remove_small_objects_per_frame(stack, min_size=100, connectivity=1):
    if stack.ndim == 2:
        return remove_small_objects(stack, min_size=min_size, connectivity=connectivity)
    cleaned = np.zeros_like(stack, dtype=bool)
    for i in range(stack.shape[0]):
        cleaned[i] = remove_small_objects(stack[i], min_size=min_size, connectivity=connectivity)
    return cleaned

def group_cell_components_iterative(
    mask,
    min_main_size=2000,
    max_distance=10,
):
    """
    Group disconnected components into cells using iterative nearest-neighbour growth.

    Large components are treated as initial main cell bodies.
    Smaller components can be added if they are within max_distance of the
    current cell mask. Once added, they become part of that cell and can
    recruit further nearby components.

    Returns
    -------
    cell_labels : np.ndarray
        Integer-labeled image:
        0 = background
        1 = cell 1
        2 = cell 2
        ...
    """

    component_labels = label(mask)
    props = regionprops(component_labels)

    # Split into main components and candidate small components
    main_props = [p for p in props if p.area >= min_main_size]
    candidate_props = [p for p in props if p.area < min_main_size]

    cell_labels = np.zeros_like(component_labels, dtype=int)

    # Keep track of unassigned candidate labels
    unassigned = {p.label for p in candidate_props}

    for cell_id, main in enumerate(main_props, start=1):

        # Start from the main body
        cell_mask = component_labels == main.label
        cell_labels[cell_mask] = cell_id

        changed = True

        while changed:
            changed = False

            # Distance to the CURRENT cell mask
            distance_map = distance_transform_edt(~cell_mask)

            to_add = []

            for candidate_label in unassigned:

                candidate_mask = component_labels == candidate_label

                distance = np.min(
                    distance_map[candidate_mask]
                )

                if distance <= max_distance:
                    to_add.append(candidate_label)

            # Add all components currently close enough
            for candidate_label in to_add:

                candidate_mask = component_labels == candidate_label

                cell_mask |= candidate_mask
                cell_labels[candidate_mask] = cell_id

                unassigned.remove(candidate_label)
                changed = True

    return cell_labels

def seeds_last_frame(
    image,
    radius=35,
    k=0.03,
    p=1.5,
    q=25.0,
    closing_radius=5,
    min_object_size=100,
    min_main_size=1000,
    max_distance=50,
):
    """
    Segment cells in the last frame and generate one seed per grouped cell.

    Returns
    -------
    last_cells : np.ndarray
        Integer-labeled mask of grouped cells.

    markers : np.ndarray
        Integer-labeled seed image with one seed pixel per cell.
        Seed IDs match the corresponding cell IDs in last_cells.
    """

    # Last frame
    last_image = image[-1]

    # Threshold
    b_last = phansalkar_threshold(last_image, radius=radius, k=k, p=p, q=q)

    # Remove tiny detections
    b_last = remove_small_objects(
        b_last,
        min_size=min_object_size
    )

    # Close small gaps
    b_last = binary_dilation(b_last, footprint=disk(closing_radius))
    b_last = binary_erosion(b_last, footprint=disk(closing_radius-2))

    

    # Group nearby disconnected pieces into cells
    last_cells = group_cell_components_iterative(
        b_last,
        min_main_size=min_main_size,
        max_distance=max_distance
    )

    # Make one seed per grouped cell
    markers = np.zeros_like(last_cells, dtype=int)

    for cell in regionprops(last_cells):

        cell_mask = last_cells == cell.label

        # Distance from pixels to the edge of this cell
        dist = distance_transform_edt(cell_mask)

        # Deepest pixel inside the cell
        y, x = np.unravel_index(
            np.argmax(dist),
            dist.shape
        )

        # Keep seed ID equal to cell ID
        markers[y, x] = cell.label

    return last_cells, markers
def find_ROIs_max(image,
    radius=100,
    k=0.01,
    p=1.5,
    q=20.0,
    closing_radius=5,
    min_object_size=100,
    min_main_size=500,
    max_distance=50,):
    #make max projection
    max_image = np.max(image, axis=0)
    #threshold it
    b_max = phansalkar_threshold(max_image, radius=radius, k=k, p=p, q=q)
    #close it with a kernel of 5 for dilation and only 3 for erosion
    b_closed = binary_dilation(b_max, footprint=disk(closing_radius))
    b_closed = binary_erosion(b_closed, footprint=disk(closing_radius-2))
    #remove small objects
    b_closed = remove_small_objects_per_frame(b_closed, min_size=100)
    #group closeby cells
    max_cells = group_cell_components_iterative(b_closed, min_main_size=min_main_size, max_distance=max_distance)
    #extracts cell seeds from last frame
    last_cells, markers = seeds_last_frame(image, radius=radius, k=k, p=p, q=q, closing_radius=closing_radius, min_object_size=min_object_size, min_main_size=min_main_size, max_distance=max_distance)

    # If seed is outside the max-projection mask, move it to the nearest valid foreground pixel
    _, nearest = distance_transform_edt(~max_cells,return_indices=True)
    markers_in_max = np.zeros_like(markers, dtype=int)

    for cell_id in np.unique(markers):
        if cell_id == 0:
            continue
        y, x = np.argwhere(markers == cell_id)[0]
        
        if not b_closed[y, x]:
            y = nearest[0, y, x]
            x = nearest[1, y, x]

        markers_in_max[y, x] = cell_id

    # Watershed
    distance = distance_transform_edt(max_cells)
    max_cells_split = watershed(-distance,markers=markers_in_max, mask=max_cells)

    return max_cells_split

def find_run_folders(path):
    run_pattern = re.compile(r'^Run*') #now Run folders only need to have "Run" in their name
    run_paths = []
    for root, dirs, files in os.walk(path):
        matching_dirs = [d for d in dirs if run_pattern.match(d)]
        for d in matching_dirs:
            full_path = os.path.join(root, d)
            run_paths.append(full_path)
        dirs[:] = [d for d in dirs if not run_pattern.match(d)]
    return run_paths

def assign_groups_to_territories(components, cell_territories):
    valid = (components > 0) & (cell_territories > 0)

    component_ids = components[valid]
    territory_ids = cell_territories[valid]

    lut = np.zeros(components.max() + 1, dtype=int)

    for component_id in np.unique(component_ids):
        territories = territory_ids[component_ids == component_id]
        lut[component_id] = np.bincount(territories).argmax()

    return lut[components]

def find_ROIs_per_frame(image, max_cells_split, radius=100, k=0.01, p=1.5, q=20.0, closing_radius=5, min_object_size=250):
    
    b = phansalkar_threshold(image, radius=radius, k=k, p=p, q=q)
    b = remove_small_objects_per_frame(b, min_size=min_object_size)
    b_closed = np.zeros_like(b, dtype=bool)
    for i in range(b.shape[0]):
        b_closed[i] = binary_dilation(b[i], footprint=disk(closing_radius))
        b_closed[i] = binary_erosion(b_closed[i], footprint=disk(closing_radius-2))

    cell_territories = expand_labels(max_cells_split, distance=5)
    frame_cells = np.zeros_like(b, dtype=int)
    for i in tqdm(range(b_closed.shape[0])):
        components = label(b_closed[i])
        frame_cells[i] = assign_groups_to_territories(
            components,
            cell_territories
        )

    return frame_cells

def make_segmentation_summary(image, max_cells, frame_cells, alpha=0.3):
    """RGB stack: raw image + transparent max-cell regions + frame outlines."""

    img = image.astype(float)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    summary = np.repeat((img[..., None] * 255).astype(np.uint8), 3, axis=-1)

    cmap = plt.get_cmap("tab20")

    # Transparent max-projection segmentation
    for rp in regionprops(max_cells):
        mask = max_cells == rp.label
        color = (np.array(cmap((rp.label - 1) % 20)[:3]) * 255).astype(np.uint8)

        for t in range(summary.shape[0]):
            summary[t, mask] = (
                (1 - alpha) * summary[t, mask] +
                alpha * color
            ).astype(np.uint8)

    # Per-frame segmentation outlines
    for t in range(frame_cells.shape[0]):
        for rp in regionprops(frame_cells[t]):
            y0, x0, y1, x1 = rp.bbox
            crop = frame_cells[t, y0:y1, x0:x1] == rp.label
            boundary = find_boundaries(crop, mode="outer")

            y, x = np.nonzero(boundary)
            y += y0
            x += x0

            color = (np.array(cmap((rp.label - 1) % 20)[:3]) * 255).astype(np.uint8)
            summary[t, y, x] = color

    return summary

def save_imagej_rois(label_image, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for cell_id in np.unique(label_image):
        if cell_id == 0:
            continue

        mask = label_image == cell_id
        contours = find_contours(mask, 0.5)

        if not contours:
            continue

        # Use the longest contour
        contour = max(contours, key=len)

        # find_contours gives (y, x), ImageJ wants (x, y)
        points = np.column_stack((contour[:, 1], contour[:, 0]))

        roi = ImagejRoi.frompoints(points)
        roi.name = f"cell_{cell_id}"

        roi.tofile(os.path.join(output_folder, f"cell_{cell_id}.roi"))

def labels_to_cell_dataframe(label_stack, contour_mode="outer"):
    rows = []

    for frame in range(label_stack.shape[0]):
        lab = label_stack[frame]

        for rp in regionprops(lab):
            y, x = rp.centroid
            y0, x0, y1, x1 = rp.bbox

            # Only calculate boundary inside this cell's bbox
            crop = lab[y0:y1, x0:x1] == rp.label
            perimeter = find_boundaries(crop, mode=contour_mode)

            coords = np.column_stack(np.nonzero(perimeter))
            coords[:, 0] += y0
            coords[:, 1] += x0

            rows.append({
                "frame": frame,
                "x": float(x),
                "y": float(y),
                "label": int(rp.label),
                "area": float(rp.area),
                "contour": coords,
                "bbox_x0": int(x0),
                "bbox_x1": int(x1),
                "bbox_y0": int(y0),
                "bbox_y1": int(y1),
                "cell_id": int(rp.label)
            })

    return pd.DataFrame(rows)
#%%
path = r"D:\Data\Tom e\output" #set folder to scan for data (Run folders)

run_paths = find_run_folders(path)
for path_1 in run_paths:
    image_path_488 = os.path.join(path_1,"Pat01_488nm.tif")
    image = np.array(load_movie(image_path_488)[0])
    max_mask = find_ROIs_max(image, radius=100, k=0.01, p=1.5, q=20.0, closing_radius=5, min_object_size=250, min_main_size=500, max_distance=50)
    mask = find_ROIs_per_frame(image, max_mask, k=0.01, p=1.5, q=20.0, closing_radius=5, min_object_size=250)
    save_imagej_rois(max_mask, path_1)

    #save tracked individual frames
    linked_df = labels_to_cell_dataframe(mask)
    output_folder = os.path.join(path_1, "cell_detection")
    os.makedirs(output_folder, exist_ok=True)

    out = os.path.join(output_folder, "linked_rois.hdf")
    linked_df.to_hdf(out, key="df", mode="w", complevel=9, complib="blosc")
    frame_cells_save = mask.astype(np.uint8)
    np.save(os.path.join(output_folder, "rois.npy"), frame_cells_save)
    np.savez_compressed(
        os.path.join(output_folder, "rois.npz"),
        rois=mask.astype(np.uint8)
    )
#%%
id = 250
fix, ax = plt.subplots(1,3)
ax[0].imshow(image[id])
ax[0].axis(False)
ax[1].imshow(max_mask)
ax[1].axis(False)
ax[2].imshow(mask[id])
ax[2].axis(False)

#%%
# #save video to_check
# summary = make_segmentation_summary(image, max_mask, mask, alpha=0.25)
# import tifffile
# tifffile.imwrite(
#     os.path.join(path_1,"cell_detection_overlay.tif"),
#     summary,
#     photometric="rgb"
# )
#save individual rois
save_imagej_rois(max_mask, path_1)

#save tracked individual frames
linked_df = labels_to_cell_dataframe(mask)
output_folder = os.path.join(path_1, "cell_detection")
os.makedirs(output_folder, exist_ok=True)

out = os.path.join(output_folder, "linked_rois.hdf")
linked_df.to_hdf(out, key="df", mode="w", complevel=9, complib="blosc")
frame_cells_save = mask.astype(np.uint8)
np.save(os.path.join(output_folder, "rois.npy"), frame_cells_save)
np.savez_compressed(
    os.path.join(output_folder, "rois.npz"),
    rois=mask.astype(np.uint8)
)
#%%
data = np.load(os.path.join(output_folder, "rois.npz"))
frame_cells_reloaded = data["rois"]

print(np.array_equal(frame_cells_reloaded, mask))
plt.imshow(frame_cells_reloaded[134])

#%%LEGACY
def find_ROIs_per_frame(image, max_cells_split, radius=100, k=0.01, p=1.5, q=20.0, closing_radius=5, min_object_size=100, min_main_size=700, max_distance=50):
    
    b = phansalkar_threshold(image, radius=radius, k=k, p=p, q=q)
    b = remove_small_objects_per_frame(b, min_size=min_object_size)
    b_closed = np.zeros_like(b, dtype=bool)
    for i in range(b.shape[0]):
        b_closed[i] = binary_dilation(b[i], footprint=disk(closing_radius))
        b_closed[i] = binary_erosion(b_closed[i], footprint=disk(closing_radius-2))
        
    connected = np.zeros_like(b, dtype=int)
    for i in tqdm(range(b_closed.shape[0])):
        connected[i] = group_cell_components_iterative(
            b_closed[i],
            min_main_size=min_main_size,
            max_distance=max_distance
        )

    cell_territories = expand_labels(max_cells_split, distance=5)
    frame_cells = np.where(connected, cell_territories[None, :, :], 0)
    return frame_cells
