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

def process_ncs_images(ncs_images, n, padded_n):

    pad_size = int((padded_n-n)/2)
    ncs_images = ncs_images[:,:,pad_size:(n+pad_size),pad_size:(n+pad_size)]
    return ncs_images

def extract_location(location_file):

    return int(location_file.split("_")[2])

def collect_locations(large_cell_size, nl_type, alpha = None, mask_number = None, mask_type = None):

    locations = []
    if alpha is None:
        if mask_number is not None:
            location_files = os.listdir(("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type))
        else:
            location_files = os.listdir(("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type))

    else:
        if mask_number is not None:
            location_files = os.listdir(("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type
                                         + "/alpha_" + str(alpha)))
        else:
            location_files = os.listdir(("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha)))

    for location_file in location_files:
        if ".png" in location_file:
            pass
        else:
            locations.append(extract_location(location_file))

    return locations


#global mask is (1000,4379)
def apply_global_mask(window_matrix, global_mask, all_boundary_masks, n):
    
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = window_matrix[i,j,2]
            if(location_index != -1):
                mask[i,j] = float(int(global_mask[int(location_index)]) & int(all_boundary_masks[int(location_index),int(n/2),int(n/2)]))

    return mask

def convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes):
    
    long = large_center_longitudes[large_location_index]
    lat = large_center_latitudes[large_location_index]
    long_tf = np.array(np.abs(np.array(center_longitudes) - long) < .01)
    lat_tf = np.array(np.abs(np.array(center_latitudes)- lat) < .01)
    value_sum = np.sum(np.logical_and(long_tf,lat_tf))
    values = np.arange(len(center_longitudes))[np.logical_and(long_tf,lat_tf)]
    if(value_sum != 0):
        return int(values)
    else:
        return -1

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


def produce_conditional_ncs_and_lcs_marginal_density(mask, n, missing_index,
                                             ncs_images, lcs_values, ref_image,
                                             figname, boundary_mask):

    nrep = ncs_images.shape[0]
    matrix_missing_index = index_to_matrix_index(missing_index, n)
    generated_marginal_density = (ncs_images.reshape((nrep,n**2)))[:,missing_index]
    #fig, ax = plt.subplots(1)
    #ax.hist(marginal_disalsotribution, density = True, histtype = 'step', bins = 100)
    fig, axs = plt.subplots(ncols = 3, figsize = (10,4))
    generated_pdd = pd.DataFrame(generated_marginal_density,
                                    columns = None)
    lcs_pdd = pd.DataFrame(np.log(lcs_values), columns = None)
    #partially_observed_field = np.multiply(mask.astype(bool), observed_vector.reshape((n,n)))
    mask = mask.astype(float).reshape((n,n))
    #axs[0].imshow(ref_image.reshape((n,n)), alpha = mask, vmin = -2, vmax = 6)
    #axs[0].plot(matrix_missing_index[1], matrix_missing_index[0], "r+")
    axs[0].imshow(ref_image.reshape((n,n)), alpha = mask, vmin = -2, vmax = 6)
    axs[0].plot(matrix_missing_index[1], matrix_missing_index[0], "r+")
    axs[1].imshow(ref_image.reshape((n,n)), alpha = boundary_mask, vmin = -2, vmax = 6)
    axs[1].plot(matrix_missing_index[1], matrix_missing_index[0], "r+")
    sns.kdeplot(data = generated_pdd, palette = ["orange"], ax = axs[2])
    sns.kdeplot(data = lcs_pdd, palette = ["purple"], ax = axs[2])
    plt.axvline(ref_image[int(matrix_missing_index[0]),int(matrix_missing_index[1])], 
                color='red', linestyle = 'dashed')
    print(ref_image[int(matrix_missing_index[0]),int(matrix_missing_index[1])])
    axs[2].set_title(("Marginal (" + str(nrep) + ")"))
    axs[2].set_xlim(-4,8)
    axs[2].set_ylim(0,1.5)
    #location = index_to_spatial_location(minX, maxX, minY, maxY, n, missing_true_index)
    #rlocation = (round(location[0],2), round(location[1],2))
    #axs[1].set_xlabel("location: " + str(rlocation))
    axs[2].legend(labels = ['NCS', 'LCS'])
    plt.savefig(figname)
    plt.clf()


def produce_conditional_lcs_marginal_density(mask, n, missing_index,
                                             lcs_values, ref_image,
                                             figname, boundary_mask):

    nrep = lcs_values.shape[0]
    matrix_missing_index = index_to_matrix_index(missing_index, n)
    #fig, ax = plt.subplots(1)
    #ax.hist(marginal_disalsotribution, density = True, histtype = 'step', bins = 100)
    fig, axs = plt.subplots(ncols = 3, figsize = (10,4))
    lcs_pdd = pd.DataFrame(np.log(lcs_values), columns = None)
    #partially_observed_field = np.multiply(mask.astype(bool), observed_vector.reshape((n,n)))
    mask = mask.astype(float).reshape((n,n))
    axs[0].imshow(ref_image.reshape((n,n)), alpha = mask, vmin = -2, vmax = 6)
    axs[0].plot(matrix_missing_index[1], matrix_missing_index[0], "r+")
    axs[1].imshow(ref_image.reshape((n,n)), alpha = boundary_mask, vmin = -2, vmax = 6)
    axs[1].plot(matrix_missing_index[1], matrix_missing_index[0], "r+")
    sns.kdeplot(data = lcs_pdd, palette = ["purple"], ax = axs[2])
    plt.axvline(ref_image[int(matrix_missing_index[0]),int(matrix_missing_index[1])], 
                color='red', linestyle = 'dashed')
    print(ref_image[int(matrix_missing_index[0]),int(matrix_missing_index[1])])
    axs[2].set_title(("Marginal (" + str(nrep) + ")"))
    axs[2].set_xlim(-4,8)
    axs[2].set_ylim(0,1.5)
    #location = index_to_spatial_location(minX, maxX, minY, maxY, n, missing_true_index)
    #rlocation = (round(location[0],2), round(location[1],2))
    #axs[1].set_xlabel("location: " + str(rlocation))
    axs[2].legend(labels = ['LCS'])
    plt.savefig(figname)
    plt.clf()


def produce_conditional_lcs_marginal_density_via_mask_type(n, missing_index,
                                                           lcs_values, ref_image,
                                                           figname, boundary_mask):

    nrep = lcs_values.shape[0]
    matrix_missing_index = index_to_matrix_index(missing_index, n)
    #fig, ax = plt.subplots(1)
    #ax.hist(marginal_disalsotribution, density = True, histtype = 'step', bins = 100)
    fig, axs = plt.subplots(ncols = 2, figsize = (10,4))
    lcs_pdd = pd.DataFrame(np.log(lcs_values), columns = None)
    #partially_observed_field = np.multiply(mask.astype(bool), observed_vector.reshape((n,n)))
    axs[0].imshow(ref_image.reshape((n,n)), alpha = boundary_mask, vmin = -2, vmax = 6)
    axs[0].plot(matrix_missing_index[1], matrix_missing_index[0], "r+")
    sns.kdeplot(data = lcs_pdd, palette = ["purple"], ax = axs[1])
    plt.axvline(ref_image[int(matrix_missing_index[0]),int(matrix_missing_index[1])], 
                color='red', linestyle = 'dashed')
    print(ref_image[int(matrix_missing_index[0]),int(matrix_missing_index[1])])
    axs[1].set_title(("Marginal (" + str(nrep) + ")"))
    axs[1].set_xlim(-4,8)
    axs[1].set_ylim(0,1.5)
    #location = index_to_spatial_location(minX, maxX, minY, maxY, n, missing_true_index)
    #rlocation = (round(location[0],2), round(location[1],2))
    #axs[1].set_xlabel("location: " + str(rlocation))
    axs[1].legend(labels = ['LCS'])
    plt.savefig(figname)
    plt.clf()



def produce_conditional_ncs_marginal_densities_across_locations(nl_type, mask_number, large_cell_size,
                                                                p_near, p_far, alpha = None):

    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_locations = collect_locations(large_cell_size, nl_type, alpha, mask_number)
    n = 20
    cell_size = .1
    residuals_type = "residuals2"
    nrep = 500
    call = 0
    year_index = 0
    missing_index = 210
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    near_far_mask = np.load(("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/near_" + str(p_near) + "_far_" + str(p_far) + "_mask.npy"))
    for large_location_index in large_locations:
        small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
        boundary_mask = all_boundary_masks[small_location_index,:,:]
        mask = np.logical_and(near_far_mask, all_boundary_masks[small_location_index,:,:])
        if alpha is None:
            ncs_images = np.load("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/location_index_" + str(large_location_index) + "/ncs_images_year_"
                             + str(year_index) + "_" + str(nrep) + "_" + str(call) + ".npy")
        else:
            ncs_images = np.load("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_location_index) + "/ncs_images_year_"
                             + str(year_index) + "_" + str(nrep) + "_" + str(call) + ".npy")
        maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                               large_center_longitudes, large_center_latitudes,
                                                                               cell_size, n, residuals_type)
        maxima = maxima_and_mask[0]
        mask = np.logical_and(near_far_mask, boundary_mask)
        ref_image = np.log(maxima[:,:,year_index])
        if alpha is None:
            figname = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/location_index_" + str(large_location_index)
                  + "/conditional_marginal.png")
        else:
            figname = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_location_index)
                  + "/conditional_marginal.png")
        produce_conditional_ncs_marginal_density(mask, n, missing_index,
                                             ncs_images, ref_image,
                                             figname, boundary_mask)
        

def produce_conditional_ncs_and_lcs_marginal_densities_across_locations(nl_type, mask_type, large_cell_size, p, alpha = None):

    RS_folder = append_directory(3)
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    nlocations = (np.load((RS_folder + "/data/center_longitudes_0.3_cell_size.npy"))).shape[0]
    n = 20
    padded_n = 24
    cell_size = .1
    residuals_type = "residuals2"
    nrep = 250
    call = 0
    year_index = 0
    missing_index = 210
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    location_matrix = np.load(("data/cell_size_0.3/NCS_CV_sampled_locations.npy"))

    for i in range(location_matrix.shape[0]):
        print(i)
        large_location_index = int(location_matrix[i,0])
        small_location_index = int(location_matrix[i,1])
        if(small_location_index != -1):

            boundary_mask = all_boundary_masks[small_location_index,:,:]
            if alpha is None:
                folder_name = ("data/cell_size_" + str(large_cell_size) + "/" + str(mask_type) + "/" + nl_type + "/location_index_" + str(large_location_index))
            else:
                folder_name = ("data/cell_size_" + str(large_cell_size) + "/" + str(mask_type) + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" 
                                    + str(large_location_index))
            ncs_file = (folder_name + "/ncs_images_year_"
                                + str(year_index) + "_" + str(p) + "_" + str(nrep) + "_" + str(call) + ".npy")
            print(ncs_file)
            lcs_file = (folder_name + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index) + "_211.npy")
            print(lcs_file)
            if(os.path.exists(lcs_file) & os.path.exists(ncs_file)):
                lcs_values = np.load(lcs_file)
                ncs_images = np.load(ncs_file)
                ncs_images = process_ncs_images(ncs_images, n, padded_n)
                if(lcs_values.size > 1):
                    print(lcs_values)
                    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                                large_center_longitudes, large_center_latitudes,
                                                                                cell_size, n, residuals_type)
                    maxima = maxima_and_mask[0]
                    mask_file = folder_name + "/mask_year_" + str(year_index) + "_.npy"
                    mask = np.load(mask_file)
                    mask = np.logical_and(mask, all_boundary_masks[small_location_index,:,:])
                    ref_image = np.log(maxima[:,:,year_index])
                    if alpha is None:
                        figname = ("data/cell_size_" + str(large_cell_size) + "/" + str(mask_type) + "/" + nl_type +
                                "/location_index_" + str(large_location_index) + "/conditional_lcs_and_ncs_year_"
                                + str(year_index) + "_marginal.png")
                    else:
                        figname = ("data/cell_size_" + str(large_cell_size) + "/" + str(mask_type) + "/"
                                + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_location_index)
                                + "/conditional_lcs_and_ncs_year_" + str(year_index) + "_marginal.png")
                    produce_conditional_ncs_and_lcs_marginal_density(mask, n, missing_index,
                                                ncs_images, lcs_values, ref_image,
                                                figname, boundary_mask)
        

def produce_conditional_lcs_marginal_densities_across_locations_via_mask_number(nl_type, mask_number, large_cell_size,
                                                                p_near, p_far, alpha = None):

    RS_folder = append_directory(3)
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_locations = collect_locations(large_cell_size, nl_type, alpha, mask_number)
    n = 20
    cell_size = .1
    residuals_type = "residuals2"
    year_index = 0
    missing_index = 210
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    near_far_mask = np.load(("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/near_" + str(p_near) + "_far_" + str(p_far) + "_mask.npy"))
    for large_location_index in large_locations:
        small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
        boundary_mask = all_boundary_masks[small_location_index,:,:]
        mask = np.logical_and(near_far_mask, all_boundary_masks[small_location_index,:,:])
        if alpha is None:
            lcs_file = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/location_index_" 
                                 + str(large_location_index) + "/univariate_lcs_nugget_1e1_500_" + str(missing_index+1) + ".npy")

        else:
            lcs_file = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_"
                        + str(alpha) + "/location_index_" + str(large_location_index) + 
                        "/univariate_lcs_nugget_1e1_500_" + str(missing_index+1) + ".npy")
        if(os.path.exists(lcs_file)):
            lcs_values = np.load(lcs_file)
            if(lcs_values.size > 1):
                maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                                    large_center_longitudes, large_center_latitudes,
                                                                                    cell_size, n, residuals_type)
                maxima = maxima_and_mask[0]
                mask = np.logical_and(near_far_mask, boundary_mask)
                ref_image = np.log(maxima[:,:,year_index])
                if alpha is None:
                    figname = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/location_index_" + str(large_location_index)
                        + "/lcs_conditional_marginal.png")
                else:
                    figname = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_location_index)
                        + "/lcs_conditional_marginal.png")
                produce_conditional_lcs_marginal_density(mask, n, missing_index,
                                                    lcs_values, ref_image,
                                                    figname, boundary_mask)
                

def produce_conditional_lcs_marginal_densities_across_locations_via_mask_type(nl_type, mask_type, large_cell_size, year_index,
                                                                              alpha = None):

    RS_folder = append_directory(3)
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_locations = collect_locations(large_cell_size, nl_type, alpha = alpha, mask_type = mask_type)
    n = 20
    cell_size = .1
    residuals_type = "residuals2"
    nrep = 500
    call = 0
    missing_index = 210
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))

    for large_location_index in large_locations:
        print(large_location_index)
        small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
        boundary_mask = all_boundary_masks[small_location_index,:,:]
        if alpha is None:
            lcs_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/location_index_" 
                                 + str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index) 
                                 + "_" + str(missing_index+1) + ".npy")

        else:
            lcs_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_"
                        + str(alpha) + "/location_index_" + str(large_location_index) + 
                        "/univariate_lcs_nugget_1e1_500_year_" + str(year_index) + "_" + str(missing_index+1) + ".npy")
        print(lcs_file)
        if(os.path.exists(lcs_file)):
            lcs_values = np.load(lcs_file)
            if(lcs_values.size > 1):
                maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                                    large_center_longitudes, large_center_latitudes,
                                                                                    cell_size, n, residuals_type)
                maxima = maxima_and_mask[0]
                ref_image = np.log(maxima[:,:,year_index])
                if alpha is None:
                    figname = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/location_index_" + str(large_location_index)
                        + "/lcs_conditional_marginal_year_" + str(year_index) + ".png")
                else:
                    figname = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_location_index)
                        + "/lcs_conditional_marginal_year_" + str(year_index) + ".png")
                produce_conditional_lcs_marginal_density_via_mask_type(n, missing_index,
                                                    lcs_values, ref_image,
                                                    figname, boundary_mask)
        
nl_type = "fixed"
alpha = 1.8
large_cell_size = .3
mask_type = "sparse"
year_index = 0
p = .01
produce_conditional_ncs_and_lcs_marginal_densities_across_locations(nl_type, mask_type, large_cell_size, p, alpha)