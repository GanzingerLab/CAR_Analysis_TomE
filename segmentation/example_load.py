import os

import matplotlib.pyplot as plt
import numpy as np
from picasso.io import load_movie


output_folder = r"D:\Data\Tom e\output\13082026_CAR1CAR2_Low\CAR2\Run00001\cell_detection"
data = np.load(os.path.join(output_folder, "rois.npz"))
frame_cells_reloaded = data["rois"]

path_1 = r"D:\Data\Tom e\output\13082026_CAR1CAR2_Low\CAR2\Run00001"
image_path_488 = os.path.join(path_1, "Pat01_488nm.tif")
image = np.array(load_movie(image_path_488)[0])

frame_id = 200
plt.imshow(image[frame_id])
plt.imshow(frame_cells_reloaded[frame_id], alpha=0.2)
plt.show()
