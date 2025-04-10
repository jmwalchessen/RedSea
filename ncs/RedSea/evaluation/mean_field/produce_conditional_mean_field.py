import numpy as np
import torch as th
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
import os
import sys
from append_directories import *
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from collect_ncs_images import *
from process_red_sea_data import *

RS_folder = append_directory(3)

def collect_location_indices():

    location_indices = os.listdir((eval_folder + "/data"))
    location_indices = [int(((location_indices[i]).split("_index_"))[1]) for i in range(len(location_indices))]
    return location_indices

#global mask is (1000,4379)
def apply_global_mask(window_matrix, global_mask, all_boundary_masks, n):
    
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = window_matrix[i,j,2]
            if(location_index != -1):
                mask[i,j] = float(int(global_mask[int(location_index)]) & int(all_boundary_masks[int(location_index),int(n/2),int(n/2)]))

    return mask

def produce_conditional_mean_field_per_location(location_index, ref_image, ncs_images, mask, boundary_mask, n,
                                                      year_index):

    nrep = ncs_images.shape[0]
    fig, axes = plt.subplots(ncols = 3, nrows = 1, figsize = (10,4))
    axes[0].imshow(ref_image, alpha = boundary_mask, vmin = -2, vmax = 6)
    axes[1].imshow(ref_image, alpha = mask, vmin = -2, vmax = 6)
    axes[2].imshow((np.mean(ncs_images, axis = 0)).reshape((n,n)), vmin = -2, vmax = 6, alpha = boundary_mask)
    axes[2].set_title(("nrep " + str(nrep)))
    figname = "figures/conditional_mean_field/conditional_mean_field_location_" + str(location_index) + "_year_" + str(year_index) + ".png"
    plt.savefig(figname)


    

def produce_conditional_mean_fields_with_variables():

    year_index = 0
    location_indices = collect_location_indices()
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    cell_size = .1
    n = 20
    residuals_type = "residuals2"
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))

    for location_index in location_indices:
        maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                         center_latitudes, cell_size, n,
                                                                                         residuals_type)
        maxima = maxima_and_mask[0]
        mask = maxima_and_mask[1]
        ncs_images = collect_ncs_images(location_index)
        window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
        mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
        boundary_mask = all_boundary_masks[location_index,:,:]
        produce_conditional_mean_field_per_location(location_index, np.log(maxima[:,:,year_index]), ncs_images,
                                                    mask, boundary_mask, n, year_index)


produce_conditional_mean_fields_with_variables()