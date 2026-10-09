import cv2
import numpy as np

from joblib import Parallel, delayed
from skimage.morphology import remove_small_objects


def phansalkar_threshold(image_stack, radius=15, k=0.25, p=2.0, q=10.0):
    """Apply Phansalkar local thresholding per frame."""
    window_size = radius * 2 + 1

    def threshold_single(image):
        max_val = np.max(image)
        image = image / max_val if max_val > 0 else image
        mean = cv2.blur(image, (window_size, window_size))
        mean_sq = cv2.blur(image**2, (window_size, window_size))
        std = np.sqrt(mean_sq - mean**2)
        threshold = mean * (1 + p * np.exp(-q * mean) + k * ((std / 0.5) - 1))
        return image > threshold

    if image_stack.ndim == 2:
        return threshold_single(image_stack)
    if image_stack.ndim == 3:
        binary_stack = np.zeros_like(image_stack, dtype=bool)
        for i in range(image_stack.shape[0]):
            binary_stack[i] = threshold_single(image_stack[i])
        return binary_stack
    raise ValueError("Input must be 2D or 3D numpy array")


def phansalkar_threshold_parallel(image_stack, radius=15, k=0.25, p=2.0, q=10.0, n_jobs=-1):
    """Parallel Phansalkar thresholding with identical calculations."""
    window_size = radius * 2 + 1

    def threshold_single(image):
        max_val = np.max(image)
        image = image / max_val if max_val > 0 else image
        mean = cv2.blur(image, (window_size, window_size))
        mean_sq = cv2.blur(image**2, (window_size, window_size))
        std = np.sqrt(mean_sq - mean**2)
        threshold = mean * (1 + p * np.exp(-q * mean) + k * ((std / 0.5) - 1))
        return image > threshold

    if image_stack.ndim == 2:
        return threshold_single(image_stack)
    if image_stack.ndim == 3:
        return np.stack(Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(threshold_single)(frame) for frame in image_stack
        ))
    raise ValueError("Input must be 2D or 3D numpy array")


def remove_small_objects_per_frame(stack, min_size=100, connectivity=1):
    if stack.ndim == 2:
        return remove_small_objects(stack, min_size=min_size, connectivity=connectivity)
    cleaned = np.zeros_like(stack, dtype=bool)
    for i in range(stack.shape[0]):
        cleaned[i] = remove_small_objects(stack[i], min_size=min_size, connectivity=connectivity)
    return cleaned
