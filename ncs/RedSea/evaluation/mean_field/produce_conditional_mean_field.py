import numpy as np
import torch as th
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
from mpl_toolkits.axes_grid1 import make_axes_locatable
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
        

def produce_moving_window_conditional_mean_field(center_location):

    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    cell_size = .1
    n = 20
    center_window_matrix = return_window_matrix(center_location, center_longitudes, center_latitudes, cell_size, n)
    mask = apply_global_mask(center_window_matrix, global_mask, all_boundary_masks, n)
    ncs_mean = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = int(center_window_matrix[i,j,2])
            if(location_index != -1):
                ncs_images = collect_ncs_images(location_index)
                if ncs_images is None:
                    pass
                else:
                    ncs_mean[i,j] = np.mean(ncs_images[:,:,10,10])
    return ncs_mean

def visualize_moving_window_conditional_mean_field(center_location, year_index):

    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    cell_size = .1
    n = 20
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    center_window_matrix = return_window_matrix(center_location, center_longitudes, center_latitudes, cell_size, n)
    mask = apply_global_mask(center_window_matrix, global_mask, all_boundary_masks, n)
    residuals_type = "residuals2"
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(center_location, center_longitudes,
                                                                                         center_latitudes, cell_size, n,
                                                                                         residuals_type)
    maxima = maxima_and_mask[0]
    ncs_mean = produce_moving_window_conditional_mean_field(center_location)
    fig, ax = plt.subplots(ncols = 3, nrows = 1, figsize = (10,4))
    ax[0].imshow(np.log(maxima[:,:,year_index]), alpha = mask, vmin = -2, vmax = 6)
    ax[1].imshow(np.log(maxima[:,:,year_index]), vmin = -2, vmax = 6)
    ax[2].imshow(ncs_mean, vmin = -2, vmax = 6)
    figname = "figures/conditional_mean_field/moving_window/conditional_mean_field_location_" + str(center_location) + "_year_" + str(year_index) + ".png"
    plt.savefig(figname)


def conditional_mean_squared_error_full_field(ref_image, ncs_images, mask, n, boundary_mask):
    
    ncs_mean = np.mean(ncs_images, axis = 0)
    ncs_mean = (np.multiply(ncs_mean, (1-mask))).reshape((n,n))
    ncs_mean = np.multiply(ncs_mean, boundary_mask)
    ref_image = np.multiply(ref_image, (1-mask)).reshape((n,n))
    ref_image[np.isnan(ref_image)] = 0.
    noncoastal_count = np.sum(boundary_mask)
    observed_number = np.sum(mask)
    unobserved_number = noncoastal_count - observed_number
    conditional_mse = (1/unobserved_number)*np.mean(np.square(np.subtract(ncs_mean, ref_image)))
    return conditional_mse


def conditional_mean_squared_error(ref_image, ncs_images):

    ncs_center = ncs_images[:,:,10,10]
    n = ncs_center.shape[0]
    ref_center = (np.repeat(ref_image[10,10], n)).reshape((n,1))
    conditional_mse = np.mean(np.square(np.subtract(ncs_center, ref_center)))
    return conditional_mse



def produce_conditional_mean_squared_error_with_variables(center_location):

    year_index = 0
    location_indices = collect_location_indices()
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    cell_size = .1
    n = 20
    residuals_type = "residuals2"
    center_window_matrix = return_window_matrix(center_location, center_longitudes, center_latitudes, cell_size, n)
    mse_field = np.zeros((n,n))
    for i in range(n):
        for j in range(n):

            location_index = int(center_window_matrix[i,j,2])
            if(location_index != -1):
                maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                         center_latitudes, cell_size, n,
                                                                                         residuals_type)
                maxima = maxima_and_mask[0]
                mask = maxima_and_mask[1]
                ncs_images = collect_ncs_images(location_index)
                if ncs_images is None:
                    pass
                else:
                    mse = conditional_mean_squared_error(np.log(maxima[:,:,year_index]), ncs_images)
                    #center is 10,10 for n = 20
                    mse_field[i,j] = mse
    return mse_field


def visualize_mse_field(center_location, year_index):

    mse_field = produce_conditional_mean_squared_error_with_variables(center_location)
    fig, ax = plt.subplots(figsize = (10,10))
    im = ax.imshow(mse_field, vmin = -3, vmax = 3)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical')
    figname = "figures/conditional_mean_field/moving_window/conditional_mse_location_" + str(center_location) + "_year_" + str(year_index) + ".png"
    plt.savefig(figname)


def produce_lcs_mean_field(center_location, year_index, nrep):

    lcs_folder = (append_directory(2) + "/lcs")
    lcs_images = np.load((lcs_folder + "/data/univariate/full_mean/location_index_" + str(center_location) + "/univariate_lcs_images_nugget_1e5_" + str(nrep) + ".npy"))
    print(lcs_images[lcs_images < - 2.])
    lcs_mean = np.nanmean(lcs_images, axis = 0)
    return lcs_mean


def visualize_lcs_mean_field(location_index, year_index):

    NCS_RS_folder = append_directory(3)
    center_longitudes = np.load((NCS_RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((NCS_RS_folder + "/data/center_latitudes.npy"))
    cell_size = .1
    n = 20
    nrep = 500
    residuals_type = "residuals2"
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                            center_latitudes, cell_size, n, residuals_type)
    maxima = maxima_and_mask[0]
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    lcs_mean = produce_lcs_mean_field(location_index, year_index, nrep)
    fig, ax = plt.subplots(ncols = 3, nrows = 1, figsize = (10,4))
    ax[0].imshow(np.log(maxima[:,:,year_index]), alpha = mask, vmin = -2, vmax = 6)
    ax[1].imshow(np.log(maxima[:,:,year_index]), vmin = -2, vmax = 6)
    ax[2].imshow(lcs_mean, vmin = -2, vmax = 6)
    figname = "figures/conditional_mean_field/lcs_mean_field_location_" + str(location_index) + "_year_" + str(year_index) + ".png"
    plt.savefig(figname)


def visualize_lcs_and_ncs_mean_field(location_index, year_index):

    NCS_RS_folder = append_directory(3)
    center_longitudes = np.load((NCS_RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((NCS_RS_folder + "/data/center_latitudes.npy"))
    cell_size = .1
    n = 20
    nrep = 500
    residuals_type = "residuals2"
    ncs_images = collect_ncs_images(location_index)
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                            center_latitudes, cell_size, n, residuals_type)
    maxima = maxima_and_mask[0]
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    lcs_mean = produce_lcs_mean_field(location_index, year_index, nrep)
    print(ncs_images.shape)
    ncs_mean = (np.mean(ncs_images, axis = 0)).reshape((n,n))
    fig, ax = plt.subplots(ncols = 4, nrows = 1, figsize = (10,4))
    ax[0].imshow(np.log(maxima[:,:,year_index]), alpha = mask, vmin = -2, vmax = 6)
    ax[1].imshow(np.log(maxima[:,:,year_index]), vmin = -2, vmax = 6)
    ax[2].imshow(lcs_mean, vmin = -2, vmax = 6)
    ax[2].set_title("LCS")
    ax[3].imshow(ncs_mean, vmin = -2, vmax = 6)
    ax[3].set_title("NCS")
    figname = "figures/conditional_mean_field/lcs_and_ncs_mean_field_location_" + str(location_index) + "_year_" + str(year_index) + ".png"
    plt.savefig(figname)

location_index = 1847
year_index = 0
visualize_lcs_and_ncs_mean_field(location_index, year_index)