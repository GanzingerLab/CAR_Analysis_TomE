import numpy as np

from joblib import Parallel, delayed
from scipy.ndimage import distance_transform_edt
from skimage.measure import label, regionprops
from skimage.morphology import binary_dilation, binary_erosion, disk, remove_small_objects
from skimage.segmentation import expand_labels, watershed
from tqdm import tqdm

from .thresholding import phansalkar_threshold, phansalkar_threshold_parallel, remove_small_objects_per_frame


def group_cell_components_iterative(mask, min_main_size=2000, max_distance=10):
    """Group disconnected components into cells using iterative nearest-neighbour growth."""
    component_labels = label(mask)
    props = regionprops(component_labels)
    main_props = [p for p in props if p.area >= min_main_size]
    candidate_props = [p for p in props if p.area < min_main_size]
    cell_labels = np.zeros_like(component_labels, dtype=int)
    unassigned = {p.label for p in candidate_props}

    for cell_id, main in enumerate(main_props, start=1):
        cell_mask = component_labels == main.label
        cell_labels[cell_mask] = cell_id
        changed = True

        while changed:
            changed = False
            distance_map = distance_transform_edt(~cell_mask)
            to_add = []

            for candidate_label in unassigned:
                candidate_mask = component_labels == candidate_label
                distance = np.min(distance_map[candidate_mask])
                if distance <= max_distance:
                    to_add.append(candidate_label)

            for candidate_label in to_add:
                candidate_mask = component_labels == candidate_label
                cell_mask |= candidate_mask
                cell_labels[candidate_mask] = cell_id
                unassigned.remove(candidate_label)
                changed = True

    return cell_labels


def seeds_last_frame(image, radius=35, k=0.03, p=1.5, q=25.0, closing_radius=5, min_object_size=100, min_main_size=1000, max_distance=50):
    """Segment cells in the last frame and generate one seed per grouped cell."""
    last_image = image[-1]
    b_last = phansalkar_threshold(last_image, radius=radius, k=k, p=p, q=q)
    b_last = remove_small_objects_per_frame(b_last, min_size=min_object_size)
    b_last = binary_dilation(b_last, footprint=disk(closing_radius))
    b_last = binary_erosion(b_last, footprint=disk(closing_radius - 2))
    last_cells = group_cell_components_iterative(b_last, min_main_size=min_main_size, max_distance=max_distance)
    markers = np.zeros_like(last_cells, dtype=int)

    for cell in regionprops(last_cells):
        cell_mask = last_cells == cell.label
        dist = distance_transform_edt(cell_mask)
        y, x = np.unravel_index(np.argmax(dist), dist.shape)
        markers[y, x] = cell.label

    return last_cells, markers


def find_ROIs_max(image, radius=100, k=0.01, p=1.5, q=20.0, closing_radius=5, min_object_size=100, min_main_size=500, max_distance=50):
    max_image = np.max(image, axis=0)
    b_max = phansalkar_threshold(max_image, radius=radius, k=k, p=p, q=q)
    b_closed = binary_dilation(b_max, footprint=disk(closing_radius))
    b_closed = binary_erosion(b_closed, footprint=disk(closing_radius - 2))
    b_closed = remove_small_objects_per_frame(b_closed, min_size=100)
    max_cells = group_cell_components_iterative(b_closed, min_main_size=min_main_size, max_distance=max_distance)
    _, markers = seeds_last_frame(image, radius=radius, k=k, p=p, q=q, closing_radius=closing_radius, min_object_size=min_object_size, min_main_size=min_main_size, max_distance=max_distance)

    _, nearest = distance_transform_edt(~max_cells, return_indices=True)
    markers_in_max = np.zeros_like(markers, dtype=int)

    for cell_id in np.unique(markers):
        if cell_id == 0:
            continue
        y, x = np.argwhere(markers == cell_id)[0]
        if not b_closed[y, x]:
            y = nearest[0, y, x]
            x = nearest[1, y, x]
        markers_in_max[y, x] = cell_id

    distance = distance_transform_edt(max_cells)
    return watershed(-distance, markers=markers_in_max, mask=max_cells)


def assign_groups_to_territories(components, cell_territories):
    valid = (components > 0) & (cell_territories > 0)
    component_ids = components[valid]
    territory_ids = cell_territories[valid]
    lut = np.zeros(components.max() + 1, dtype=int)

    for component_id in np.unique(component_ids):
        territories = territory_ids[component_ids == component_id]
        lut[component_id] = np.bincount(territories).argmax()

    return lut[components]


def clean_frame_mask(frame, dilation_footprint, erosion_footprint):
    frame = binary_dilation(frame, footprint=dilation_footprint)
    return binary_erosion(frame, footprint=erosion_footprint)


def find_ROIs_per_frame(image, max_cells_split, radius=100, k=0.01, p=1.5, q=20.0, closing_radius=5, min_object_size=250, n_jobs=-1):
    b = phansalkar_threshold_parallel(image, radius=radius, k=k, p=p, q=q)
    b = remove_small_objects_per_frame(b, min_size=min_object_size)
    dilation_footprint = disk(closing_radius)
    erosion_footprint = disk(closing_radius - 2)

    b_closed = np.stack(Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(clean_frame_mask)(frame, dilation_footprint, erosion_footprint) for frame in b
    ))

    cell_territories = expand_labels(max_cells_split, distance=5)
    frame_cells = np.zeros_like(b, dtype=int)

    for i in tqdm(range(b_closed.shape[0])):
        components = label(b_closed[i])
        frame_cells[i] = assign_groups_to_territories(components, cell_territories)

    return frame_cells
