import os
import numpy as np
from process_red_sea_data import *

window_center = 1847
center_longitudes = np.load("data/center_longitudes.npy")
center_latitudes = np.load("data/center_latitudes.npy")
cell_size = .1
n = 20
window_matrix = return_window_matrix(window_center, center_longitudes, center_latitudes, cell_size, n)
location_indices = ((window_matrix[:,:,2]).reshape((n**2))).astype("int")

for location_index in location_indices:
    location_folder = ("evaluation/data/location_index_" + str(location_index))
    if not os.path.exists(location_folder):
        os.makedirs(location_folder)