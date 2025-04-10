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


def produce_conditional_ncs_marginal_density_with_variables():


    n = 20
    year_index = 0
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    residuals_type = "residuals2"
    cell_size = .1
    location_indices = collect_location_indices()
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
        missing_indices = np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1))
        missing_indices = missing_indices[np.random.randint(0, missing_indices.shape[0],20)]
        for missing_index in missing_indices:
            folder_name = "figures/marginal/location_" + str(location_index)
            if(os.path.exists(folder_name)== False):
                os.makedirs(folder_name)
            figname = (folder_name + "/conditional_marginal_density_center_location_" + 
                       str(location_index) + "_missing_location_" + str(missing_index[0]) + ".png")
            produce_conditional_ncs_marginal_density(mask, n, missing_index,
                                                     ncs_images, np.log(maxima[:,:,year_index]),
                                                     figname, boundary_mask)
            

def produce_conditional_ncs_bivariate_density(mask, n, missing_index1,
                                              missing_index2, ncs_images,
                                              ref_image, figname, boundary_mask):

    nrep = ncs_images.shape[0]
    fig, axs = plt.subplots(ncols = 3, figsize = (10,4))
    mask_reshaped = (mask.reshape((n,n))).astype(float)
    matrix_index1 = index_to_matrix_index(missing_index1, n)
    matrix_index2 = index_to_matrix_index(missing_index2, n)
    ncs_bivariate_density = np.concatenate([(ncs_images[:,:,int(matrix_index1[0]),int(matrix_index1[1])]).reshape((nrep,1)),
                                                   (ncs_images[:,:,int(matrix_index2[0]),int(matrix_index2[1])]).reshape((nrep,1))],
                                                   axis = 1)
    axs[0].imshow(ref_image.reshape((n,n)), alpha = mask_reshaped, vmin = -2, vmax = 6)
    axs[0].plot(matrix_index1[1], matrix_index1[0], "r+")
    axs[0].plot(matrix_index2[1], matrix_index2[0], "r+")
    axs[1].imshow(ref_image.reshape((n,n)), alpha = boundary_mask, vmin = -2, vmax = 6)
    sns.kdeplot(x = ncs_bivariate_density[:,0], y = ncs_bivariate_density[:,1],
                ax = axs[2], color = "orange")
    #kde2 = sns.kdeplot(x = generated_bivariate_density[:,0], y = generated_bivariate_density[:,1],
                #ax = axs[1], color = 'orange', levels = 5, label = "generated")
    #blue_patch = mpatches.Patch(color='blue')
    orange_patch = mpatches.Patch(color='orange')
    plt.axvline(ref_image[int(matrix_index1[0]),int(matrix_index1[1])], color='red', linestyle = 'dashed')
    plt.axhline(ref_image[int(matrix_index2[0]),int(matrix_index2[1])], color='red', linestyle = 'dashed')
    plt.xlim(-2,6)
    plt.ylim(-2,6)
    axs[2].set_title(("Bivariate (" + str(nrep) + ")"))
    axs[2].legend(handles = [orange_patch],labels = ['NCS'])
    plt.savefig(figname)
    plt.clf()


def produce_conditional_bivariate_density_with_extremal_coefficient(mask, n, missing_index1,
                                                                    missing_index2, ncs_images,
                                                                    ref_image, figname, boundary_mask):
    pass


def produce_conditional_ncs_bivariate_density_with_variables():


    n = 20
    year_index = 0
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    residuals_type = "residuals2"
    cell_size = .1
    location_indices = collect_location_indices()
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
        missing_indices = np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1))
        missing_indices1 = missing_indices[np.random.randint(0, missing_indices.shape[0],20)]
        missing_indices2 = missing_indices[np.random.randint(0, missing_indices.shape[0],20)]
        for i,missing_index1 in enumerate(missing_indices1):
                missing_index2 = missing_indices2[i]
                folder_name = "figures/bivariate/location_" + str(location_index)
                if(os.path.exists(folder_name)== False):
                    os.makedirs(folder_name)
                figname = (folder_name + "/conditional_marginal_density_center_location_" + 
                        str(location_index) + "_missing_location_" + str(missing_index1[0]) + "_"
                         + str(missing_index2[0]) + ".png")
                produce_conditional_ncs_bivariate_density(mask, n, missing_index1, missing_index2,
                                                        ncs_images, np.log(maxima[:,:,year_index]),
                                                        figname, boundary_mask)

            

produce_conditional_ncs_bivariate_density_with_variables()