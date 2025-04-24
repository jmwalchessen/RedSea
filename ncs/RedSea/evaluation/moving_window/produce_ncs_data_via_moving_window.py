import numpy as np
import torch
import sys
from append_directories import *
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from collect_ncs_images import *
from process_red_sea_data import *



def moving_window_method(center_location):

    n = 20
    padded_n = 24
    nrep_per_call = 50
    nrep = 500
    batch_indices = [0,20,25,30,35,40,45,50,55,60]
    RS_folder = append_directory(3)
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    cell_size = .1
    center_window_matrix = return_window_matrix(center_location, center_longitudes, center_latitudes, cell_size, n)
    moving_ncs_window = np.zeros((nrep,n,n))
    for i in range(n):
        for j in range(n):
            location_index = int(center_window_matrix[i,j,2])
            if(location_index != -1):
                ncs_images = collect_ncs_images_via_indices(location_index, batch_indices, "ncs_model2_mean_nl", padded_n, n)
                if ncs_images is None:
                    pass
                else:
                    ncs_centers = (ncs_images[:,:,10,10]).reshape((nrep))
                    moving_ncs_window[:,i,j] = ncs_centers
    return moving_ncs_window

