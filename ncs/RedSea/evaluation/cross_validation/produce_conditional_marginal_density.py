import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches as mpatches
import pandas as pd
import seaborn as sns
import sys
from append_directories import *
RS_folder = append_directory(3)
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from process_red_sea_data import *
from collect_ncs_images import *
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

#index is assumed to be in i*n+j form where (i,j) is index of matrix
def index_to_spatial_location(minX, maxX, minY, maxY, n, index):

    # create one-dimensional arrays for x and y
    x = np.linspace(minX, maxX, n)
    y = np.linspace(minY, maxY, n)
    # create the mesh based on these arrays
    X, Y = np.meshgrid(x, y)
    X = X.reshape((np.prod(X.shape),1))
    Y = Y.reshape((np.prod(Y.shape),1))
    
    xlocation = (X[index])[0]
    ylocation = (Y[index])[0]
    return (xlocation, ylocation)


def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))

def produce_conditional_ncs_marginal_density(mask, n, missing_index,
                                             ncs_images, ref_image,
                                             figname, boundary_mask):

    nrep = ncs_images.shape[0]
    matrix_missing_index = index_to_matrix_index(missing_index, n)
    generated_marginal_density = ncs_images[:,:,int(matrix_missing_index[0]),int(matrix_missing_index[1])]
    #fig, ax = plt.subplots(1)
    #ax.hist(marginal_disalsotribution, density = True, histtype = 'step', bins = 100)
    fig, axs = plt.subplots(ncols = 3, figsize = (10,4))
    generated_pdd = pd.DataFrame(generated_marginal_density,
                                    columns = None)

    #partially_observed_field = np.multiply(mask.astype(bool), observed_vector.reshape((n,n)))
    mask = mask.astype(float).reshape((n,n))
    axs[0].imshow(ref_image.reshape((n,n)), alpha = mask, vmin = -2, vmax = 6)
    axs[0].plot(matrix_missing_index[1], matrix_missing_index[0], "r+")
    axs[1].imshow(ref_image.reshape((n,n)), alpha = boundary_mask, vmin = -2, vmax = 6)
    axs[1].plot(matrix_missing_index[1], matrix_missing_index[0], "r+")
    sns.kdeplot(data = generated_pdd, palette = ["orange"], ax = axs[2])
    plt.axvline(ref_image[int(matrix_missing_index[0]),int(matrix_missing_index[1])], 
                color='red', linestyle = 'dashed')
    print(ref_image[int(matrix_missing_index[0]),int(matrix_missing_index[1])])
    axs[2].set_title(("Marginal (" + str(nrep) + ")"))
    axs[2].set_xlim(-4,8)
    axs[2].set_ylim(0,1.5)
    #location = index_to_spatial_location(minX, maxX, minY, maxY, n, missing_true_index)
    #rlocation = (round(location[0],2), round(location[1],2))
    #axs[1].set_xlabel("location: " + str(rlocation))
    axs[2].legend(labels = ['NCS'])
    plt.savefig(figname)
    plt.clf()


def produce_conditional_ncs_marginal_densities_across_locations(cell_size, large_cell_size, residuals_type,
                                                                nl_type):


    large_coords = return_all_large_scale_centers(cell_size, large_cell_size, residuals_type)
    large_center_longitudes = large_coords[0]
    large_center_latitudes = large_coords[1]
    n = 20
    call = 0
    missing_index = 210
    number_of_locations = large_center_longitudes.shape[0]
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    near_far_mask = np.load(("data/near_0.02_far_0.05_mask.npy"))
    for location_index in range(number_of_locations):
        boundary_mask = all_boundary_masks[location_index,:,:]
        mask = np.logical_and(near_far_mask, all_boundary_masks[location_index,:,:])
        ncs_images = np.load("data/" + nl_type + "/location_index_" + str(location_index) + "/ncs_images_year_"
                             + str(year_index) + "_" + str(nrep) + "_" + str(call) + ".npy")
        maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(location_index, center_longitudes, center_latitudes,
                                                                               large_center_longitudes, large_center_latitudes,
                                                                               cell_size, n, residuals_type)
        maxima = maxima_and_mask[0]
        mask = maxima_and_mask[1]
        ref_image = np.log(maxima[:,:,year_index])
        produce_conditional_ncs_marginal_density(mask, n, missing_index,
                                             ncs_images, ref_image,
                                             figname, boundary_mask)