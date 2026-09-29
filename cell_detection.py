#%%
import os
from postSPIT import tirf_analysis as ta
import pandas as pd 
from tensorflow.keras.models import load_model
import datetime
import os
import re
import os
import numpy as np
import matplotlib.pyplot as plt

from skimage.measure import label, regionprops
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.morphology import binary_closing, disk
from skimage.segmentation import watershed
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
    binary_erosion,
    disk,
    h_maxima,
    remove_small_holes,
    remove_small_objects,
)
from skimage.segmentation import watershed, find_boundaries
from tifffile import imwrite, imread
from tqdm import tqdm 
from skimage.segmentation import expand_labels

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
    b_last = phansalkar_threshold(
        last_image,
        radius=radius,
        k=k,
        p=p,
        q=q
    )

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
    last_cells, markers = seeds_last_frame(max_cells, radius=radius, k=k, p=p, q=q, closing_radius=closing_radius, min_object_size=min_object_size, min_main_size=min_main_size, max_distance=max_distance)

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
print(path_1)

#%%
path_1 = run_paths[2]
# path_1 = r"D:\Data\Tom e\output\13082026_CAR1CAR2_Low\CAR2\Run00002"

image_path_488 = os.path.join(path_1,"Pat01_488nm.tif")
image = np.array(load_movie(image_path_488)[0])
#make max projection
max_image = np.max(image, axis=0)
#threshold it
b_max = phansalkar_threshold(max_image, radius=100, k=0.01, p=1.5, q=20.0)
#close it with a kernel fo 5
# b_closed = binary_closing(b_max, footprint=disk(5))
b_closed = binary_dilation(b_max, footprint=disk(5))
b_closed = binary_erosion(b_closed, footprint=disk(3))
#remove small objects
b_closed = remove_small_objects_per_frame(b_closed, min_size=100)
#group closeby cells
max_cells = group_cell_components_iterative(b_closed, min_main_size=1000, max_distance=50)
#extracts cell seeds from last frame
last_cells, markers = seeds_last_frame(image, radius=100, k=0.01, p=1.5, q=20.0, closing_radius=5, min_object_size=100, min_main_size=500, max_distance=50)

# move seeds to withing a cells in the amx projection

_, nearest = distance_transform_edt(~max_cells,return_indices=True)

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


# Watershed

distance = distance_transform_edt(max_cells)

max_cells_split = watershed(-distance,markers=markers_in_max, mask=max_cells)


#show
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

# def assign_groups_to_territories(grouped, cell_territories):
#     assigned = np.zeros_like(grouped, dtype=int)

#     for group_id in np.unique(grouped):
#         if group_id == 0:
#             continue

#         group_mask = grouped == group_id
#         components = label(group_mask)

#         ids, sizes = np.unique(components[components > 0], return_counts=True)
#         main_body = components == ids[np.argmax(sizes)]

#         overlap = cell_territories[main_body]
#         overlap = overlap[overlap > 0]

#         if overlap.size:
#             cell_id = np.bincount(overlap).argmax()
#             assigned[group_mask] = cell_id

#     return assigned

def assign_groups_to_territories(connected, cell_territories):
    valid = (connected > 0) & (cell_territories > 0)

    group_ids = connected[valid]
    territory_ids = cell_territories[valid]

    lut = np.zeros(connected.max() + 1, dtype=int)

    for group_id in np.unique(group_ids):
        territories = territory_ids[group_ids == group_id]
        lut[group_id] = np.bincount(territories).argmax()

    return lut[connected]

b = phansalkar_threshold(image, radius=100, k=0.01, p=1.5, q=20.0)
b = remove_small_objects_per_frame(b, min_size=100)

b_closed = np.zeros_like(b, dtype=bool)
for i in range(b.shape[0]):
    b_closed[i] = binary_dilation(b[i], footprint=disk(5))
    b_closed[i] = binary_erosion(b_closed[i], footprint=disk(3))

cell_territories = expand_labels(max_cells_split, distance=5)
frame_cells = np.zeros_like(b, dtype=int)
for i in tqdm(range(b_closed.shape[0])):
    connected = group_cell_components_iterative(
        b_closed[i],
        min_main_size=700,
        max_distance=50
    )

    frame_cells[i] = assign_groups_to_territories(
        connected,
        cell_territories
    )
#%%
def assign_groups_to_territories(components, cell_territories):
    valid = (components > 0) & (cell_territories > 0)

    component_ids = components[valid]
    territory_ids = cell_territories[valid]

    lut = np.zeros(components.max() + 1, dtype=int)

    for component_id in np.unique(component_ids):
        territories = territory_ids[component_ids == component_id]
        lut[component_id] = np.bincount(territories).argmax()

    return lut[components]


b = phansalkar_threshold(image, radius=100, k=0.01, p=1.5, q=20.0)
b = remove_small_objects_per_frame(b, min_size=250)

b_closed = np.zeros_like(b, dtype=bool)
for i in range(b.shape[0]):
    b_closed[i] = binary_dilation(b[i], footprint=disk(5))
    b_closed[i] = binary_erosion(b_closed[i], footprint=disk(3))
#%%
cell_territories = expand_labels(max_cells_split, distance=5)
frame_cells = np.zeros_like(b, dtype=int)

for i in tqdm(range(b_closed.shape[0])):
    components = label(b_closed[i])


    frame_cells[i] = assign_groups_to_territories(
        components,
        cell_territories
    )

#%%
# cell_territories = expand_labels(max_cells_split, distance=5)
# frame_cells = np.where(b, cell_territories[None, :, :], 0)
# fix, ax = plt.subplots(1,2)
# ax[0].imshow(max_cells_split)
# ax[0].axis(False)
# ax[1].imshow(cell_territories)
# ax[1].axis(False)
#%%
id = 138
fix, ax = plt.subplots(1,2)
ax[0].imshow(assign_groups_to_territories(group_cell_components_iterative(
        b_closed[id],
        min_main_size=700,
        max_distance=50
    ), cell_territories))
ax[0].axis(False)
ax[1].imshow(frame_cells[id])
ax[1].axis(False)
#%%
plt.imshow(cell_territories)
#%%
def plot_label_over_time(frame_cells, label_id, start_frame=130, end_frame=145, nrows=5, ncols=3):
    frames = np.linspace(start_frame, end_frame, nrows*ncols, dtype=int)
    fig, axes = plt.subplots(nrows, ncols, figsize=(9, 12))

    for ax, frame in zip(axes.ravel(), frames):
        ax.imshow(frame_cells[frame] == label_id, cmap="gray")
        ax.set_title(f"Frame {frame}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

plot_label_over_time(frame_cells, label_id=10)
#%%
import pandas as pd
from skimage.measure import label, regionprops

def spot_sizes_per_frame(frame_cells, label_id):
    rows = []

    for frame in range(frame_cells.shape[0]):
        mask = frame_cells[frame] == label_id
        spots = label(mask)

        for spot in regionprops(spots):
            rows.append({
                "frame": frame,
                "spot_id": spot.label,
                "size": spot.area
            })

    return pd.DataFrame(rows)

spot_sizes = spot_sizes_per_frame(frame_cells, label_id=5)
# plt.figure(figsize=(10, 5))
# plt.scatter(spot_sizes["frame"], spot_sizes["size"], s=10)
# plt.xlabel("Frame")
# plt.ylabel("Spot size (pixels)")
# plt.ylim(0, 250)
# plt.xlim(0, 150)
# plt.show()
plt.imshow(frame_cells[135])
plt.imshow(cell_territories, alpha= 0.5)
#%%
plt.imshow(b_closed[135])
#%%
import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries


def make_segmentation_summary(image, max_cells, frame_cells, dot_spacing=4):
    """RGB stack: raw image + solid max-cell outlines + dotted frame outlines."""

    img = image.astype(float)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    summary = np.repeat((img[..., None] * 255).astype(np.uint8), 3, axis=-1)

    cmap = plt.get_cmap("tab20")
    max_id = max_cells.max()

    # Calculate max-projection boundaries ONCE
    max_boundaries = []

    for rp in regionprops(max_cells):
        y0, x0, y1, x1 = rp.bbox
        crop = max_cells[y0:y1, x0:x1] == rp.label
        boundary = find_boundaries(crop, mode="outer")
        y, x = np.nonzero(boundary)
        y += y0
        x += x0

        color = (np.array(cmap((rp.label - 1) % 20)[:3]) * 255).astype(np.uint8)
        max_boundaries.append((y, x, color))

    # Per-frame boundaries
    for t in range(frame_cells.shape[0]):

        # Solid max-projection outlines
        for y, x, color in max_boundaries:
            summary[t, y, x] = color

        # Dotted per-frame outlines
        for rp in regionprops(frame_cells[t]):
            y0, x0, y1, x1 = rp.bbox
            crop = frame_cells[t, y0:y1, x0:x1] == rp.label
            boundary = find_boundaries(crop, mode="outer")

            y, x = np.nonzero(boundary)
            y += y0
            x += x0

            keep = ((x + y) % dot_spacing) == 0
            y, x = y[keep], x[keep]

            color = (np.array(cmap((rp.label - 1) % 20)[:3]) * 255).astype(np.uint8)
            summary[t, y, x] = color

    return summary

summary = make_segmentation_summary(image, max_cells_split, frame_cells, dot_spacing = 3)
import tifffile
tifffile.imwrite(
    os.path.join(path_1,"cell_detection_overlay.tif"),
    summary,
    photometric="rgb"
)
#%%
from skimage.measure import find_contours
from roifile import ImagejRoi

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


save_imagej_rois(max_cells_split, path_1)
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

linked_df = labels_to_cell_dataframe(frame_cells)
output_folder = os.path.join(path_1, "cell_detection")
os.makedirs(output_folder, exist_ok=True)

out = os.path.join(output_folder, "linked_rois.hdf")
linked_df.to_hdf(out, key="df", mode="w", complevel=9, complib="blosc")
frame_cells_save = frame_cells.astype(np.uint8)
np.save(os.path.join(output_folder, "rois.npy"), frame_cells_save)
np.savez_compressed(
    os.path.join(output_folder, "rois.npz"),
    rois=frame_cells.astype(np.uint8)
)
#%%
reload = pd.read_hdf(out)
cont = reload.iloc[-7, 5]
print(cont.shape)
plt.imshow(image[-1])
plt.scatter(cont[:,1], cont[:,0], s = 0.5)
plt.axis(False)

#%%
data = np.load(os.path.join(output_folder, "rois.npz"))
frame_cells_reloaded = data["rois"]

print(np.array_equal(frame_cells_reloaded, frame_cells))