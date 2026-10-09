import matplotlib.pyplot as plt
import numpy as np

from joblib import Parallel, delayed
from skimage.segmentation import find_boundaries


def process_frame_boundary(t, frame, colors):
    if not np.any(frame):
        return t, None, None
    boundary = find_boundaries(frame, mode="inner")
    if not np.any(boundary):
        return t, None, None
    return t, boundary, colors[frame[boundary]]


def make_segmentation_summary(image, max_cells, frame_cells, alpha=0.3, n_jobs=-1):
    """RGB overlay using static territory colours and threaded per-frame boundaries."""
    if image.shape != frame_cells.shape or image.shape[1:] != max_cells.shape:
        raise ValueError("Image, max projection and frame-cell labels must have matching dimensions")

    img_min, img_max = image.min(), image.max()
    scale = 255.0 / ((img_max - img_min) if img_max != img_min else 1.0)
    summary = np.empty((*image.shape, 3), dtype=np.uint8)
    img_uint8 = np.clip((image - img_min) * scale, 0, 255).astype(np.uint8)
    summary[..., 0] = img_uint8
    summary[..., 1] = img_uint8
    summary[..., 2] = img_uint8
    del img_uint8

    max_label = int(max(max_cells.max(), frame_cells.max()))
    cmap = plt.get_cmap("tab20")
    colors = np.zeros((max_label + 1, 3), dtype=np.uint8)
    for label_id in range(1, max_label + 1):
        colors[label_id] = (np.array(cmap((label_id - 1) % 20)[:3]) * 255).astype(np.uint8)

    max_mask = max_cells > 0
    if np.any(max_mask):
        inv_alpha_q8 = int(round((1.0 - alpha) * 256))
        alpha_q8 = int(round(alpha * 256))
        max_rgb_flat = colors[max_cells[max_mask]]
        summary[:, max_mask] = ((summary[:, max_mask].astype(np.uint16) * inv_alpha_q8 +
                                 max_rgb_flat.astype(np.uint16) * alpha_q8) >> 8).astype(np.uint8)

    results = Parallel(n_jobs=n_jobs, prefer="threads", batch_size=32)(
        delayed(process_frame_boundary)(t, frame_cells[t], colors) for t in range(frame_cells.shape[0])
    )
    for t, boundary, boundary_colors in results:
        if boundary is not None:
            summary[t][boundary] = boundary_colors

    return summary
