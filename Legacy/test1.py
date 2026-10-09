#%%
import os
from postSPIT import tirf_analysis as ta
import pandas as pd 
from tensorflow.keras.models import load_model
import datetime
import os
import re

import cv2
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import trackpy as tp

from matplotlib import colormaps, markers
from picasso.io import load_movie
from scipy.ndimage import gaussian_filter, distance_transform_edt
from skimage import exposure
from skimage.draw import polygon
from skimage.feature import peak_local_max
from skimage.filters import threshold_li, threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import (
    binary_closing,
    binary_opening,
    binary_dilation,
    disk,
    h_maxima,
    remove_small_holes,
    remove_small_objects,
)
from skimage.segmentation import watershed, find_boundaries
from tifffile import imwrite, imread
from tqdm import tqdm 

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
def li_threshold(image, mode = "max"):
    """
        Apply Li global threshold to a 2D/3D image stack.
    
        Parameters
        ----------
        image : np.ndarray
            Input image stack (frames, height, width) or single frame.
        mask : np.ndarray
            Cell mask (not currently applied in global thresholding).
        mode : str, optional
            Mode for threshold calculation: 'max', 'full', 'median', 'last', by default "max".
    
        Returns
        -------
        np.ndarray
            Binary mask after thresholding and closing.
"""
    if mode == 'max':
        thresh = threshold_li(np.max(image, axis = 0))
    elif mode == 'full':
        thresh = threshold_li(np.array(image))
    elif mode == 'median':
        thresh = threshold_li(np.median(image, axis = 0))
    elif mode == 'last':
        thresh = threshold_li(image[-1])
    else:
        print("mode is not valid")
        return None
    global_mask = binary_closing((image > thresh)) #& self._create_mask(image[0].shape, mask))
    return global_mask

def otsu_threshold(image, mode = "max"):
    """
        Apply Li global threshold to a 2D/3D image stack.
    
        Parameters
        ----------
        image : np.ndarray
            Input image stack (frames, height, width) or single frame.
        mask : np.ndarray
            Cell mask (not currently applied in global thresholding).
        mode : str, optional
            Mode for threshold calculation: 'max', 'full', 'median', 'last', by default "max".
    
        Returns
        -------
        np.ndarray
            Binary mask after thresholding and closing.
"""
    if mode == 'max':
        thresh = threshold_otsu(np.max(image, axis = 0))
    elif mode == 'full':
        thresh = threshold_otsu(np.array(image))
    elif mode == 'median':
        thresh = threshold_otsu(np.median(image, axis = 0))
    elif mode == 'last':
        thresh = threshold_otsu(image[-1])
    else:
        print("mode is not valid")
        return None
    global_mask = binary_closing((image > thresh)) #& self._create_mask(image[0].shape, mask))
    return global_mask

def remove_small_objects_per_frame(stack, min_size=100, connectivity=1):
    if stack.ndim == 2:
        return remove_small_objects(stack, min_size=min_size, connectivity=connectivity)
    cleaned = np.zeros_like(stack, dtype=bool)
    for i in range(stack.shape[0]):
        cleaned[i] = remove_small_objects(stack[i], min_size=min_size, connectivity=connectivity)
    return cleaned

def remove_small_holes_per_frame(stack, min_size=100, connectivity=1):
    if stack.ndim == 2:
        return remove_small_holes(stack, area_threshold=min_size, connectivity=connectivity)
    cleaned = np.zeros_like(stack, dtype=bool)
    for i in range(stack.shape[0]):
        cleaned[i] = remove_small_holes(stack[i], area_threshold=min_size, connectivity=connectivity)
    return cleaned

def find_cells_Megan(image, radius= 100, k=0.05, p=2.0, q=10.0, mode_li = 'median'):
    steps = ["Enhancing contrast", "Local thresholding", "Global thresholding", "Combining thresholds"]
    pbar = tqdm(total=len(steps), desc="Finding cells")

    # Enhance contrast
    pbar.set_description(f'finding cells - {steps[0]}')
    # image = exposure.equalize_adapthist(image, clip_limit=0.02)
    if image.ndim == 3:
        image = np.array([exposure.equalize_adapthist(f, clip_limit=0.02) for f in image])
    else:
        image = exposure.equalize_adapthist(image, clip_limit=0.02)
    plt.imshow(image[198], cmap = 'gray')
    plt.axis(False)
    plt.show()
    pbar.update(1)

    # Local thresholding
    pbar.set_description(f'finding cells - {steps[1]}')
    b = phansalkar_threshold(image, k=k, radius=radius, p=p, q=q)
    pbar.update(1)

    # Global thresholding
    pbar.set_description(f'finding cells - {steps[2]}')
    c = li_threshold(image, mode=mode_li)
    pbar.update(1)

    # Combine thresholds and remove small objects/holes
    pbar.set_description(f'finding cells - {steps[3]}')
    d = binary_opening(remove_small_holes_per_frame(remove_small_objects_per_frame(c & b, min_size=2000, connectivity=0), min_size=50000, connectivity=0))
    pbar.update(1)

    pbar.close()
    return b, c, d
def extract_contours_per_frame(mask_sequence):
    all_data = []
    if mask_sequence.ndim == 2:
        frames = [mask_sequence]
    else:
        frames = mask_sequence


    for frame_index, frame_mask in enumerate(frames):
        labeled = label(frame_mask)
        regions = regionprops(labeled)

        for region in regions:
            y0, x0, y1, x1 = region.bbox
            y, x = region.centroid  # row, col

            perimeter = region.perimeter
            area = region.area
            circularity = (4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else np.nan

            major = float(getattr(region, "major_axis_length", np.nan))
            minor = float(getattr(region, "minor_axis_length", np.nan))
            aspect_ratio = (major / minor) if (np.isfinite(major) and np.isfinite(minor) and minor > 0) else np.nan
            ellipticity = (1.0 - (minor / major)) if (np.isfinite(major) and np.isfinite(minor) and major > 0) else np.nan

            cell_info = {
                "frame": frame_index,
                "x": float(x),
                "y": float(y),
                "label": int(region.label),
                "perimeter": float(perimeter),
                "area": float(area),
                "circularity": float(circularity),
                "eccentricity": float(getattr(region, "eccentricity", np.nan)),
                "major_axis_length": major,
                "minor_axis_length": minor,
                "aspect_ratio": float(aspect_ratio),
                "ellipticity": float(ellipticity),
                "contour": region.coords,
                "bbox_x0": int(x0),
                "bbox_x1": int(x1),
                "bbox_y0": int(y0),
                "bbox_y1": int(y1),
            }

            all_data.append(cell_info)

    return pd.DataFrame(all_data)
def contour_to_mask(contour, image_shape):
    y_coords, x_coords = contour[:, 0], contour[:, 1]
    rr, cc = polygon(y_coords, x_coords, shape=image_shape)
    mask = np.zeros(image_shape, dtype=bool)
    mask[rr, cc] = True
    return mask
def save_contours_overlay(images, tracked_df, out_path, cmap_name='tab20'):
    n_frames, h, w = images.shape
    particle_ids = tracked_df['cell_id'].unique()
    
    n = len(particle_ids)

    cmap = colormaps[cmap_name]

    # Sample n evenly spaced points in [0, 1)
    vals = np.linspace(0, 1, num=n, endpoint=False)

    color_map = {
        pid: np.array(cmap(v)[:3])  # RGB in 0..1
        for pid, v in zip(particle_ids, vals)
    }
    
    
    # cmap = colormaps[cmap_name]
    # cmap = cmap.resampled(len(particle_ids))

    # color_map = {pid: np.array(cmap(i)[:3]) for i, pid in enumerate(particle_ids)}

    overlays = []
    for frame_idx in range(n_frames):
        img = images[frame_idx].astype(float)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img_rgb = np.dstack([img, img, img])

        regions = tracked_df[tracked_df['frame'] == frame_idx]
        for _, region in regions.iterrows():
            pid = region['cell_id']
            color = color_map[pid]
            coords = region['contour']

            mask = np.zeros((h, w), dtype=bool)
            mask[coords[:, 0], coords[:, 1]] = True
            perimeter = find_boundaries(mask, mode="outer")

            img_rgb[perimeter] = color

        overlays.append((img_rgb * 255).astype(np.uint8))

    imwrite(out_path, np.array(overlays), photometric='rgb')
    print(f"Saved overlay TIFF to {out_path}")

def segment_watershed2(mask_frame, min_distance=25, h=25.0, smooth_sigma=1.0):
    dist = distance_transform_edt(mask_frame).astype(np.float32)

    # Optional: smooth the distance map to remove tiny ripples from bumps
    if smooth_sigma and smooth_sigma > 0:
        dist = gaussian_filter(dist, smooth_sigma)

    # Keep only “prominent” maxima
    maxima = h_maxima(dist, h=h)          # boolean image
    seed = label(maxima)                  # markers

    markers = watershed(-dist, seed, mask=mask_frame)
    return markers

def segment_watershed_stack(mask,
    min_distance=15):
    if mask.ndim == 2:
        mask = mask[None, ...]
    T = mask.shape[0]
    out = np.zeros_like(mask, dtype=np.int32)
    for i in range(T):
        out[i] = segment_watershed2(mask[i], min_distance)
    return out
def add_spot_counts_and_density(
    linked_df,
    markers,
    spots_df,
    count_col="n_spots",
    density_col="spot_density",
    area_col="area",
):
    """
    Adds per-(frame,cell_id) spot counts and spot density.

    linked_df must have: frame, label, cell_id, and area_col (area in pixels)
    spots_df must have: t, x, y  (x=col, y=row)
    markers: (T,H,W) int labels (0 background)
    """

    # Map (frame,label) -> cell_id
    map_df = linked_df[["frame", "label", "cell_id"]].drop_duplicates()
    key_to_cell = {(int(r.frame), int(r.label)): int(r.cell_id) for r in map_df.itertuples(index=False)}

    T, H, W = markers.shape

    s = spots_df.copy()
    if "t" not in s.columns:
        raise ValueError("spots_df must contain a 't' column (frame index).")

    # integer coords
    s["t_int"] = s["t"].astype(int)
    s["x_int"] = np.rint(s["x"].to_numpy()).astype(int)
    s["y_int"] = np.rint(s["y"].to_numpy()).astype(int)

    # in-bounds
    inb = (
        (s["t_int"] >= 0) & (s["t_int"] < T) &
        (s["x_int"] >= 0) & (s["x_int"] < W) &
        (s["y_int"] >= 0) & (s["y_int"] < H)
    )
    s = s.loc[inb].copy()

    # label lookup
    s["label"] = markers[s["t_int"].to_numpy(), s["y_int"].to_numpy(), s["x_int"].to_numpy()].astype(int)
    s = s[s["label"] > 0].copy()

    # map to tracked cell_id
    s["frame"] = s["t_int"]
    s["cell_id"] = [key_to_cell.get((int(f), int(l)), -1) for f, l in zip(s["frame"], s["label"])]
    s = s[s["cell_id"] >= 0].copy()

    # counts per (frame, cell_id)
    counts = (
        s.groupby(["frame", "cell_id"])
         .size()
         .rename(count_col)
         .reset_index()
    )

    # merge counts into linked_df
    out = linked_df.merge(counts, on=["frame", "cell_id"], how="left")
    out[count_col] = out[count_col].fillna(0).astype(int)

    # density = count / area (area is pixels unless you convert)
    out[density_col] = out[count_col] / out[area_col].replace(0, np.nan)
    out[density_col] = out[density_col].fillna(0.0)

    return out

def labels_to_trackpy_features(label_stack, contour_mode="outer"):
    """
    label_stack: (T,H,W) labeled objects (0 background)

    Returns a DataFrame with: frame, x, y, label (frame-local id), area, mass
    """
    if label_stack.ndim == 2:
        label_stack = label_stack[None, ...]
    rows = []
    T = label_stack.shape[0]

    for t in range(T):
        lab = label_stack[t]

        for rp in regionprops(lab):
            y, x = rp.centroid  # row, col
            y0, x0, y1, x1 = rp.bbox
            perim = find_boundaries(lab == rp.label, mode=contour_mode)
            coords = np.column_stack(np.nonzero(perim))  # (N,2)
            perimeter = rp.perimeter
            area = rp.area
            circularity = (4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else np.nan
            major = float(getattr(rp, "major_axis_length", np.nan))
            minor = float(getattr(rp, "minor_axis_length", np.nan))
            aspect_ratio = (major / minor) if (np.isfinite(major) and np.isfinite(minor) and minor > 0) else np.nan
            ellipticity = (1.0 - (minor / major)) if (np.isfinite(major) and np.isfinite(minor) and major > 0) else np.nan

            row = {
                "frame": t,
                "x": float(x),
                "y": float(y),
                "label": int(rp.label),     # label id within THIS frame
                "perimeter": float(perimeter),
                "area": float(area),
                "circularity": float(circularity),
                "eccentricity": float(getattr(rp, "eccentricity", np.nan)),
                "major_axis_length": major,
                "minor_axis_length": minor,
                "aspect_ratio": float(aspect_ratio),
                "ellipticity": float(ellipticity),
                "contour": coords,
                "bbox_x0": int(x0),
                "bbox_x1": int(x1),
                "bbox_y0": int(y0),
                "bbox_y1": int(y1),
            }

            rows.append(row)
    return pd.DataFrame(rows)

def save_static_mask_overlay(
    images,
    mask2d,
    out_path,
    frames=None,           # supports negatives like -1
    cmap_name="tab20",
    thickness=2,           # outline thickness in pixels
    connectivity=1,        # for connected-components labeling when mask is binary
):
    """
    Overlay a *static* 2D mask outline onto selected frames of a video and save as RGB TIFF.

    images: (T,H,W) grayscale
    mask2d: (H,W) either:
        - binary mask (0/1 or bool), OR
        - labeled mask (0..N ints, 0 background), e.g. watershed output
      If binary, it will be connected-component labeled so each object gets a different color.

    frames: None=all, else iterable of indices (supports negative indices)
    """

    T, H, W = images.shape
    if mask2d.shape != (H, W):
        raise ValueError(f"mask2d shape {mask2d.shape} must match (H,W)=({H},{W})")

    # --- Frame selection (supports negatives like Python) ---
    if frames is None:
        frames = np.arange(T, dtype=int)
    else:
        frames = np.array(list(frames), dtype=int)
        frames = frames[(frames >= -T) & (frames < T)]
        frames = frames % T
        if frames.size == 0:
            raise ValueError("No valid frame indices in `frames`.")

    # --- Ensure we have a labeled mask (so we can color objects differently) ---
    u = np.unique(mask2d)
    is_binary = (u.size <= 2) and set(u.tolist()).issubset({0, 1, False, True})
    if is_binary:
        lab2d = label(mask2d.astype(bool), connectivity=connectivity)
    else:
        lab2d = mask2d.astype(int)

    # --- Boundaries (INNER so boundary pixels belong to the object label) ---
    bdry = find_boundaries(lab2d > 0, mode="inner")
    if thickness and thickness > 1:
        bdry = binary_dilation(bdry, footprint=disk(thickness))

    # --- Colors per label ---
    labels = np.unique(lab2d)
    labels = labels[labels > 0]

    cmap = colormaps[cmap_name]
    vals = np.linspace(0, 1, num=max(len(labels), 1), endpoint=False)
    color_map = {lab: np.array(cmap(v)[:3]) for lab, v in zip(labels, vals)}

    # Precompute boundary coords + their label (static mask => compute once)
    yy, xx = np.nonzero(bdry)
    lbls = lab2d[yy, xx].astype(int)

    overlays = []
    for t in frames:
        img = images[t].astype(float)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img_rgb = np.dstack([img, img, img])

        # Color boundary pixels by object label
        for lab in labels:
            sel = (lbls == lab)
            if np.any(sel):
                img_rgb[yy[sel], xx[sel]] = color_map[lab]

        overlays.append((img_rgb * 255).astype(np.uint8))

    imwrite(out_path, np.stack(overlays, axis=0), photometric="rgb")
    print(f"Saved overlay TIFF to {out_path}  (frames: {len(frames)} of {T}, objects={len(labels)})")
#%%
path = r"D:\Data\Tom e\output" #set folder to scan for data (Run folders)
run_pattern = re.compile(r'^Run*') #now Run folders only need to have "Run" in their name
run_paths = []
for root, dirs, files in os.walk(path):
    matching_dirs = [d for d in dirs if run_pattern.match(d)]
    for d in matching_dirs:
        full_path = os.path.join(root, d)
        run_paths.append(full_path)
    dirs[:] = [d for d in dirs if not run_pattern.match(d)]
del dirs, files, root, d, full_path, matching_dirs, run_pattern

#%%
path_1 = run_paths[2]

image_path_488 = os.path.join(path_1, f'Pat01_488nm.tif')
image_488 = load_movie(image_path_488)[0]


# phan1, li1, full_mask = find_cells_Megan(np.array(image_488[:199]), radius= 50, k=0.05, p=2.0, q=10.0, mode_li = 'last')
fig, (ax, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(15, 15))
ax.imshow(image_488[198], cmap = 'gray')
ax.axis(False)
ax2.imshow(phan1[198], cmap = 'gray')
ax2.axis(False)
ax3.imshow(li1[198], cmap = 'gray')
ax3.axis(False)
ax4.imshow(full_mask[198], cmap = 'gray')
ax4.axis(False)

plt.show()
#%%
path_1 = run_paths[2]
image_path_638 = os.path.join(path_1, f'Pat01_638nm.tif')
image_638 = load_movie(image_path_638)[0]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 15))
ax.imshow(image_638[199], cmap = 'gray')
ax.axis(False)

phan1, li1, full_mask = find_cells_Megan(np.array(image_638), radius= 100, k=0.05, p=2.0, q=10.0, mode_li = 'max')
ax2.imshow(full_mask[199], cmap = 'gray')
ax2.axis(False)
plt.show()
#%%
import numpy as np

from skimage.measure import label, regionprops
from scipy.ndimage import distance_transform_edt


def group_cell_components(
    mask,
    min_main_size=2000,
    max_distance=30,
):
    """
    Group disconnected Phansalkar components into individual cells.

    Large components are treated as main cell bodies.
    Smaller components are assigned to the nearest main cell if they are
    within max_distance pixels.

    Parameters
    ----------
    mask : np.ndarray
        2D binary mask.

    min_main_size : int
        Minimum area for a component to be considered a main cell body.

    max_distance : float
        Maximum edge-to-edge distance for assigning a smaller component
        to a main cell.

    Returns
    -------
    cell_labels : np.ndarray
        Labeled image:
        0 = background
        1 = cell 1
        2 = cell 2
        ...
    """

    component_labels = label(mask)
    props = regionprops(component_labels)

    # Main cell bodies
    main_props = [
        p for p in props
        if p.area >= min_main_size
    ]

    cell_labels = np.zeros_like(component_labels, dtype=int)

    # Precompute distance maps for each main cell
    distance_maps = []

    for cell_id, main in enumerate(main_props, start=1):

        main_mask = component_labels == main.label

        cell_labels[main_mask] = cell_id

        distance_maps.append(
            distance_transform_edt(~main_mask)
        )

    # Look at smaller components
    for candidate in props:

        if candidate.area >= min_main_size:
            continue

        candidate_mask = component_labels == candidate.label

        distances = []

        for distance_map in distance_maps:
            distance = np.min(distance_map[candidate_mask])
            distances.append(distance)

        if not distances:
            continue

        nearest_cell = np.argmin(distances)
        nearest_distance = distances[nearest_cell]

        if nearest_distance <= max_distance:
            cell_labels[candidate_mask] = nearest_cell + 1

    return cell_labels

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

def group_cell_components_iterative2(
    mask,
    min_main_size=2000,
    max_distance=10,
):
    """
    Group small disconnected components with main cell bodies.

    Main components remain separate cells.
    Small components are added iteratively if they are within
    `max_distance` of the current cell.

    Newly added components extend the cell, allowing chains of
    nearby components to be recruited.

    Uses bounding boxes to avoid checking obviously distant components.
    """

    component_labels = label(mask)
    props = regionprops(component_labels)

    # Main cell bodies and smaller candidate components
    main_props = [
        p for p in props
        if p.area >= min_main_size
    ]

    candidate_props = [
        p for p in props
        if p.area < min_main_size
    ]

    cell_labels = np.zeros_like(component_labels, dtype=int)

    # Store candidate information once
    candidate_info = {
        p.label: {
            "coords": p.coords,
            "bbox": p.bbox,  # min_row, min_col, max_row, max_col
        }
        for p in candidate_props
    }

    unassigned = set(candidate_info.keys())

    height, width = mask.shape

    for cell_id, main in enumerate(main_props, start=1):

        # ---------------------------------------------------------
        # Start with main cell body
        # ---------------------------------------------------------

        cell_mask = component_labels == main.label
        cell_labels[cell_mask] = cell_id

        # Current bounding box of this cell
        min_row, min_col, max_row, max_col = main.bbox

        while True:

            # -----------------------------------------------------
            # Expand the bounding box by the allowed search distance
            # -----------------------------------------------------

            search_min_row = max(0, min_row - max_distance)
            search_min_col = max(0, min_col - max_distance)

            search_max_row = min(
                height,
                max_row + max_distance
            )

            search_max_col = min(
                width,
                max_col + max_distance
            )

            # -----------------------------------------------------
            # Cheap bbox filtering
            # -----------------------------------------------------

            possible_candidates = []

            for candidate_label in unassigned:

                cmin_row, cmin_col, cmax_row, cmax_col = (
                    candidate_info[candidate_label]["bbox"]
                )

                # Check whether candidate bbox intersects search bbox
                overlaps = (
                    cmax_row > search_min_row
                    and cmin_row < search_max_row
                    and cmax_col > search_min_col
                    and cmin_col < search_max_col
                )

                if overlaps:
                    possible_candidates.append(candidate_label)

            # Nobody even close enough to consider
            if not possible_candidates:
                break

            # -----------------------------------------------------
            # Exact distance calculation
            # -----------------------------------------------------

            distance_map = distance_transform_edt(~cell_mask)

            to_add = []

            for candidate_label in possible_candidates:

                coords = candidate_info[candidate_label]["coords"]

                distance = np.min(
                    distance_map[
                        coords[:, 0],
                        coords[:, 1]
                    ]
                )

                if distance <= max_distance:
                    to_add.append(candidate_label)

            # No more components can be reached
            if not to_add:
                break

            # -----------------------------------------------------
            # Add them to the cell
            # -----------------------------------------------------

            for candidate_label in to_add:

                info = candidate_info[candidate_label]
                coords = info["coords"]

                cell_mask[
                    coords[:, 0],
                    coords[:, 1]
                ] = True

                cell_labels[
                    coords[:, 0],
                    coords[:, 1]
                ] = cell_id

                # Expand the cell bbox to include this component
                cmin_row, cmin_col, cmax_row, cmax_col = info["bbox"]

                min_row = min(min_row, cmin_row)
                min_col = min(min_col, cmin_col)

                max_row = max(max_row, cmax_row)
                max_col = max(max_col, cmax_col)

                unassigned.remove(candidate_label)

    return cell_labels

image_path_488 = os.path.join(path_1, f'Pat01_488nm.tif')
image = np.array(load_movie(image_path_488)[0][:200])

# if image.ndim == 3:
#         image = np.array([exposure.equalize_adapthist(f, clip_limit=0.02) for f in image])
# else:
#     image = exposure.equalize_adapthist(image, clip_limit=0.02)
# print('finished equalizing')

b = phansalkar_threshold(image, radius=40, k=0.01, p=1.5, q=20.0)
connected = np.zeros_like(b, dtype=int)
b = remove_small_objects_per_frame(b, min_size=100)
b_closed = np.zeros_like(b, dtype=bool)
for i in range(b.shape[0]):
    b_closed[i] = binary_closing(
        b[i],
        footprint=disk(5)
    )

#%%
connected = np.zeros_like(b, dtype=int)
for i in tqdm(range(b_closed.shape[0])):
    connected[i] = group_cell_components_iterative2(
        b_closed[i],
        min_main_size=700,
        max_distance=50
    )
#%%
import numpy as np

from scipy.ndimage import distance_transform_edt
from skimage.measure import label, regionprops
from skimage.draw import line
from skimage.morphology import binary_dilation, disk

frame = 50

# Get centroids from grouped cell labels
props = regionprops(connected[frame])

fig, axes = plt.subplots(1, 3, figsize=(12, 5))

axes[0].imshow(image[frame], cmap="gray")
axes[0].set_title("Image")

axes[1].imshow(b[frame], cmap="gray")
axes[1].set_title("Phansalkar")

axes[2].imshow(connected[frame], cmap="nipy_spectral")
axes[2].set_title("Grouped")

# # Plot centroid of each grouped cell
for p in props:
    y, x = p.centroid

    for ax in axes:
        ax.plot(
            x, y,
            marker="o",
            markersize=6,
            markeredgewidth=2,
            color="red"
        )

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
#%%
import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import find_contours, regionprops
from skimage.draw import line, disk
import tifffile


import pandas as pd
import trackpy as tp
from skimage.measure import regionprops


# ---------------------------------------------------------
# 1. Extract centroids from every frame
# ---------------------------------------------------------

detections = []

for frame in range(connected.shape[0]):

    for p in regionprops(connected[frame]):

        y, x = p.centroid

        detections.append({
            "frame": frame,
            "x": x,
            "y": y,
            "label": p.label,   # label within this frame
        })


detections = pd.DataFrame(detections)

tracks = tp.link_df(
    detections,
    search_range=200,
    memory=3
)


tracked_cells = np.zeros_like(connected, dtype=int)

for _, row in tracks.iterrows():

    frame = int(row["frame"])
    old_label = int(row["label"])

    # +1 so that 0 remains background
    track_id = int(row["particle"]) + 1

    tracked_cells[frame][
        connected[frame] == old_label
    ] = track_id

def make_cell_overlay_stack(image, cell_labels):
    """
    Create an RGB stack with:
        - original grayscale image
        - contour colored by cell ID
        - centroid colored by cell ID

    Parameters
    ----------
    image : np.ndarray
        Image stack with shape (T, Y, X).

    cell_labels : np.ndarray
        Integer-labeled cell stack with shape (T, Y, X).
        0 = background, 1...N = cell IDs.

    Returns
    -------
    overlay_stack : np.ndarray
        RGB uint8 stack with shape (T, Y, X, 3).
    """

    # ---------------------------------------------------------
    # Normalize original image globally to 0-255
    # ---------------------------------------------------------

    img = image.astype(float)

    img_min = np.nanmin(img)
    img_max = np.nanmax(img)

    img_norm = (img - img_min) / (img_max - img_min)
    img_norm = (img_norm * 255).astype(np.uint8)

    # RGB output
    overlay_stack = np.stack(
        [img_norm, img_norm, img_norm],
        axis=-1
    )

    cmap = plt.get_cmap("nipy_spectral")

    # Use the same color for a given ID throughout the video
    max_cell_id = cell_labels.max()

    for frame in range(image.shape[0]):

        labels_frame = cell_labels[frame]

        cell_ids = np.unique(labels_frame)
        cell_ids = cell_ids[cell_ids != 0]

        # -----------------------------------------------------
        # Contours
        # -----------------------------------------------------

        for cell_id in cell_ids:

            cell_mask = labels_frame == cell_id

            color = np.array(
                cmap(cell_id / max_cell_id)[:3]
            ) * 255

            color = color.astype(np.uint8)

            contours = find_contours(
                cell_mask,
                level=0.5
            )

            for contour in contours:

                # Convert contour coordinates to integer pixels
                y = np.round(contour[:, 0]).astype(int)
                x = np.round(contour[:, 1]).astype(int)

                # Draw contour as connected line segments
                for i in range(len(x) - 1):

                    rr, cc = line(
                        y[i],
                        x[i],
                        y[i + 1],
                        x[i + 1]
                    )

                    valid = (
                        (rr >= 0)
                        & (rr < image.shape[1])
                        & (cc >= 0)
                        & (cc < image.shape[2])
                    )

                    overlay_stack[
                        frame,
                        rr[valid],
                        cc[valid]
                    ] = color

        # -----------------------------------------------------
        # Centroids
        # -----------------------------------------------------

        props = regionprops(labels_frame)

        for p in props:

            y, x = p.centroid

            color = np.array(
                cmap(p.label / max_cell_id)[:3]
            ) * 255

            color = color.astype(np.uint8)

            # Filled circle, radius = 2 pixels
            rr, cc = disk(
                (y, x),
                radius=2,
                shape=labels_frame.shape
            )

            overlay_stack[
                frame,
                rr,
                cc
            ] = color

    return overlay_stack

overlay_stack = make_cell_overlay_stack(
    image,
    tracked_cells
)

tifffile.imwrite(
    os.path.join(path_1,"cell_detection_overlay.tif"),
    overlay_stack,
    photometric="rgb"
)

#%%
import os
import numpy as np
import matplotlib.pyplot as plt

from skimage.measure import label, regionprops
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.morphology import binary_closing, disk
from skimage.segmentation import watershed


def group_cell_components_iterative(
    mask,
    min_main_size=2000,
    max_distance=10,
):
    """
    Group small disconnected components with nearby main cell bodies.

    Main components remain separate cells.

    Small components are added iteratively if they are within
    max_distance of the current cell. Newly added components
    extend the cell and can recruit further nearby components.

    Parameters
    ----------
    mask : np.ndarray
        2D binary mask.

    min_main_size : int
        Minimum area for a component to be considered a main cell body.

    max_distance : float
        Maximum edge-to-edge distance, in pixels, for attaching
        a smaller component.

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

    main_props = [
        p for p in props
        if p.area >= min_main_size
    ]

    candidate_props = [
        p for p in props
        if p.area < min_main_size
    ]

    cell_labels = np.zeros_like(
        component_labels,
        dtype=int
    )

    candidate_coords = {
        p.label: p.coords
        for p in candidate_props
    }

    unassigned = set(candidate_coords.keys())

    for cell_id, main in enumerate(main_props, start=1):

        cell_mask = component_labels == main.label
        cell_labels[cell_mask] = cell_id

        while True:

            distance_map = distance_transform_edt(
                ~cell_mask
            )

            to_add = []

            for candidate_label in unassigned:

                coords = candidate_coords[
                    candidate_label
                ]

                distance = np.min(
                    distance_map[
                        coords[:, 0],
                        coords[:, 1]
                    ]
                )

                if distance <= max_distance:
                    to_add.append(candidate_label)

            if not to_add:
                break

            for candidate_label in to_add:

                coords = candidate_coords[
                    candidate_label
                ]

                cell_mask[
                    coords[:, 0],
                    coords[:, 1]
                ] = True

                cell_labels[
                    coords[:, 0],
                    coords[:, 1]
                ] = cell_id

                unassigned.remove(
                    candidate_label
                )

    return cell_labels


# ============================================================
# LOAD IMAGE
# ============================================================

path_1 = run_paths[2]

image_path_488 = os.path.join(
    path_1,
    "Pat01_488nm.tif"
)

image = np.array(
    load_movie(image_path_488)[0]
)


# ============================================================
# 1. MAX PROJECTION
# ============================================================

max_image = np.max(
    image,
    axis=0
)


# ============================================================
# 2. PHANSALKAR THRESHOLD
# ============================================================

b_max = phansalkar_threshold(
    max_image,
    radius=50,
    k=0.01,
    p=1.5,
    q=20.0
)


# ============================================================
# 3. CLOSE SMALL GAPS
# ============================================================

b_closed = binary_closing(
    b_max,
    footprint=disk(5)
)

b_closed = remove_small_objects_per_frame(b_closed, min_size=100)
# ============================================================
# 4. GROUP DISCONNECTED COMPONENTS
# ============================================================

max_cells = group_cell_components_iterative(
    b_closed,
    min_main_size=1000,
    max_distance=50
)

# ============================================================
# 5. MAKE SEEDS FROM LAST FRAME
# ============================================================

last_cells, markers = seeds_last_frame(
    image,
    radius=35,
    k=0.01,
    p=1.5,
    q=25.0,
    closing_radius=5,
    min_object_size=100,
    min_main_size=500,
    max_distance=50,
)


# ============================================================
# 6. MAKE SURE SEEDS FALL INSIDE MAX-PROJECTION MASK
# ============================================================

_, nearest = distance_transform_edt(
    ~b_closed,
    return_indices=True
)

markers_in_max = np.zeros_like(markers, dtype=int)

for cell_id in np.unique(markers):

    if cell_id == 0:
        continue

    y, x = np.argwhere(markers == cell_id)[0]

    # If seed is outside the max-projection mask,
    # move it to the nearest valid foreground pixel
    if not b_closed[y, x]:
        y = nearest[0, y, x]
        x = nearest[1, y, x]

    markers_in_max[y, x] = cell_id


# ============================================================
# 7. WATERSHED MAX-PROJECTION MASK
# ============================================================

distance = distance_transform_edt(b_closed)

max_cells_split = watershed(
    -distance,
    markers=markers_in_max,
    mask=b_closed
)

fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(max_image, cmap="gray")
axes[0].set_title("Max projection")

axes[1].imshow(b_closed, cmap="gray")
axes[1].set_title("Max mask")

axes[2].imshow(last_cells, cmap="gray")
axes[2].set_title("Last-frame seeds")

seed_y, seed_x = np.nonzero(markers_in_max)

axes[2].plot(
    seed_x,
    seed_y,
    "o",
    color="red",
    markersize=4
)

axes[3].imshow(max_cells_split, cmap="nipy_spectral")
axes[3].set_title("Watershed")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

#%%
def seeds_last_frame(
    image,
    radius=35,
    k=0.03,
    p=1.5,
    q=25.0,
    closing_radius=5,
    min_object_size=50,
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
    b_last = phansalkar_threshold(
        last_image,
        radius=radius,
        k=k,
        p=p,
        q=q
    )

    # Close small gaps
    b_last = binary_closing(
        b_last,
        footprint=disk(closing_radius)
    )

    # Remove tiny detections
    b_last = remove_small_objects(
        b_last,
        min_size=min_object_size
    )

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