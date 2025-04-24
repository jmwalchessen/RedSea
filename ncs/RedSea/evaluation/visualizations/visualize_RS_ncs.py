import numpy as np
import matplotlib.pyplot as plt
from append_directories import *
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from process_red_sea_data import *
import os


#global mask is (1000,4379)
def apply_global_mask(window_matrix, global_mask, all_boundary_masks, n):
    
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = window_matrix[i,j,2]
            if(location_index != -1):
                mask[i,j] = float(int(global_mask[int(location_index)]) & int(all_boundary_masks[int(location_index),int(n/2),int(n/2)]))

    return mask


def visualize_maxima_and_ncs_image(location_index, irep):

    cell_size = .1
    n = 20
    padded_n = 24
    year_index = 0
    residuals_type = "residuals2"
    model_version = "model2"
    NCS_RS_folder = append_directory(3)
    center_longitudes = np.load((NCS_RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((NCS_RS_folder + "/data/center_latitudes.npy"))
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    all_boundary_masks = np.load((NCS_RS_folder + "/data/all_boundary_masks.npy"))
    global_mask = np.load((NCS_RS_folder + "/data/global_mask_0.05.npy"))
    global_boundary_mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    eval_folder = append_directory(2)
    location_folder = (eval_folder + "/data/location_index_" + str(location_index))
    ncs_images = np.load((location_folder + "/ncs_" + model_version + "_mean_nl_0_50.npy"))
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                            center_latitudes, cell_size, n,
                                                                            residuals_type)
    maxima = (maxima_and_mask[0])[:,:,year_index]
    mask = maxima_and_mask[1]
    fig, ax = plt.subplots(ncols = 3, figsize = (10,4))

    ax[0].imshow(np.log(maxima), vmin = -2, vmax = 6)
    ax[1].imshow(np.log(maxima), vmin = -2, vmax = 6, alpha = global_boundary_mask)
    ax[2].imshow(ncs_images[irep,:,2:(n+2),2:(n+2)].reshape((n,n)), vmin = -2, vmax = 6, alpha = all_boundary_masks[location_index,:,:])
    location_folder = ("figures/location_" + str(location_index))
    if not os.path.exists(location_folder):
        os.makedirs(location_folder)

    plt.savefig((location_folder + "/maxima_and_ncs_location_" + str(location_index) + "_" + str(irep) + ".png"))


def visualize_maxima_and_moving_window_ncs_image(location_index, year_index, irep):

    cell_size = .1
    n = 20
    nrep = 500
    NCS_RS_folder = append_directory(3)
    eval_folder = append_directory(2)
    center_longitudes = np.load((NCS_RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((NCS_RS_folder + "/data/center_latitudes.npy"))
    all_boundary_masks = np.load((NCS_RS_folder + "/data/all_boundary_masks.npy"))
    global_mask = np.load((NCS_RS_folder + "/data/global_mask_0.05.npy"))
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    global_boundary_mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    residuals_type = "residuals2"
    ncs_images = np.load((eval_folder + "/moving_window/data/location_index_" + str(location_index) + 
                          "/moving_window_ncs_model2_" + str(location_index) + "_year_" + str(year_index) + "_" +str(nrep) + ".npy"))
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                            center_latitudes, cell_size, n,
                                                                            residuals_type)
    maxima = (maxima_and_mask[0])[:,:,year_index]
    fig, ax = plt.subplots(ncols = 3, figsize = (10,4))

    ax[0].imshow(np.log(maxima), vmin = -2, vmax = 6)
    ax[1].imshow(np.log(maxima), vmin = -2, vmax = 6, alpha = global_boundary_mask)
    ax[2].imshow(ncs_images[irep,:,:].reshape((n,n)), vmin = -2, vmax = 6, alpha = all_boundary_masks[location_index,:,:])
    figname = ((eval_folder + "/moving_window/figures/location_index_" + str(location_index) + "/moving_window_ncs_" + str(location_index) + "_" + str(irep) + ".png"))
    plt.savefig(figname)

location_index = 1847
year_index = 0
for irep in range(0,500,10):
    visualize_maxima_and_moving_window_ncs_image(location_index, year_index, irep)