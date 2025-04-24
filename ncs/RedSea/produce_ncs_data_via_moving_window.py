import numpy as np
import torch
from collect_ncs_images import *
from append_directories import *
from process_red_sea_data import *
from helper_functions import *


def moving_window_method(center_location):

    n = 20
    RS_folder = append_directory(2)
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    cell_size = .1
    center_window_matrix = return_window_matrix(center_location, center_longitudes, center_latitudes, cell_size, n)
    moving_ncs_window = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = int(center_window_matrix[i,j,2])
            if(location_index != -1):
                ncs_images = collect_ncs_images(location_index)
                if ncs_images is None:
                    pass
                else:
                    ncs_images = collect_ncs_images_with_indices(location_index, [0,20,30], nrep)
                    ncs_centers = ncs_images[:,:,10,10]
                    moving_ncs_window[i,j] = ncs_centers
    return moving_ncs_window

center_location = 1847
mv_ncs = moving_window_method(center_location)
print(mv_ncs)