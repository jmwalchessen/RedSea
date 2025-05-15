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
from mpl_toolkits.axes_grid1 import ImageGrid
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


def produce_conditional_ncs_and_lcs_marginal_density(mask, n, missing_index,
                                             ncs_images, lcs_values, ref_image,
                                             figname, boundary_mask):

    nrep = ncs_images.shape[0]
    matrix_missing_index = index_to_matrix_index(missing_index, n)
    generated_marginal_density = ncs_images[:,:,int(matrix_missing_index[0]),int(matrix_missing_index[1])]
    lcs_marginal_density = lcs_values
    #fig, ax = plt.subplots(1)
    #ax.hist(marginal_disalsotribution, density = True, histtype = 'step', bins = 100)
    fig, axs = plt.subplots(ncols = 3, figsize = (10,4))
    generated_pdd = pd.DataFrame(generated_marginal_density,
                                    columns = None)
    lcs_pdd = pd.DataFrame(lcs_marginal_density, columns = None)
    #partially_observed_field = np.multiply(mask.astype(bool), observed_vector.reshape((n,n)))
    mask = mask.astype(float).reshape((n,n))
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
    axs[2].set_xlim(-2,6)
    axs[2].set_ylim(0,1.5)
    #location = index_to_spatial_location(minX, maxX, minY, maxY, n, missing_true_index)
    #rlocation = (round(location[0],2), round(location[1],2))
    #axs[1].set_xlabel("location: " + str(rlocation))
    axs[2].legend(labels = ['NCS', 'LCS'])
    plt.savefig(figname)
    plt.clf()


def produce_conditional_ncs_marginal_density_with_variables():


    n = 20
    year_index = 0
    RS_folder = append_directory(3)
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
            

def produce_conditional_ncs_and_lcs_marginal_density_with_variables():


    n = 20
    year_index = 0
    RS_folder = append_directory(3)
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    residuals_type = "residuals2"
    cell_size = .1
    nrep = 500
    location_indices = [1847]
    for location_index in location_indices:
        maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                     center_latitudes, cell_size, n,
                                                                                     residuals_type)
        maxima = maxima_and_mask[0]
        mask = maxima_and_mask[1]
        ncs_images = collect_ncs_images(location_index)
        #lcs_images = np.load((RS_folder + "/evaluation/lcs/data/univariate/full_mean/location_index_" + str(location_index) + "/univariate_lcs_images_year_"
                              #+ str(year_index) + "_nugget_1e5_500.npy"))
        window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
        mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
        boundary_mask = all_boundary_masks[location_index,:,:]
        missing_indices = np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1))
        for missing_index in missing_indices:
            folder_name = "figures/marginal/location_" + str(location_index)
            if os.path.exists((RS_folder + "/evaluation/lcs/data/univariate/full_mean/location_index_" + str(location_index) + "/univariate_lcs_nugget_1e5_" + str(nrep) + "_" + str(int(missing_index+1)) + ".npy")):
                lcs_values = np.load((RS_folder + "/evaluation/lcs/data/univariate/full_mean/location_index_" + str(location_index) + "/univariate_lcs_nugget_1e5_" + str(nrep) + "_" + str(int(missing_index+1)) + ".npy"))
                if(lcs_values.size > 1):
                    print(lcs_values.size)
                    lcs_values = np.log(lcs_values)
                    if(os.path.exists(folder_name)== False):
                        os.makedirs(folder_name)
                    figname = (folder_name + "/lcs_and_ncs_conditional_marginal_density_center_location_" + 
                        str(location_index) + "_missing_location_" + str(missing_index) + ".png")
                    produce_conditional_ncs_and_lcs_marginal_density(mask, n, missing_index,
                                                        ncs_images, lcs_values, np.log(maxima[:,:,year_index]),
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


def produce_conditional_ncs_and_lcs_bivariate_density(mask, n, missing_index1,
                                              missing_index2, ncs_images,
                                              lcs_values, ref_image, figname,
                                              boundary_mask, minbound):

    nrep = ncs_images.shape[0]
    fig, axs = plt.subplots(ncols = 3, figsize = (10,4))
    mask_reshaped = (mask.reshape((n,n))).astype(float)
    matrix_index1 = index_to_matrix_index(missing_index1, n)
    matrix_index2 = index_to_matrix_index(missing_index2, n)
    print(lcs_values.shape)
    ncs_bivariate_density = np.concatenate([(ncs_images[:,:,int(matrix_index1[0]),int(matrix_index1[1])]).reshape((nrep,1)),
                                                   (ncs_images[:,:,int(matrix_index2[0]),int(matrix_index2[1])]).reshape((nrep,1))],
                                                   axis = 1)
    axs[0].imshow(ref_image.reshape((n,n)), alpha = mask_reshaped, vmin = -2, vmax = 6)
    axs[0].plot(matrix_index1[1], matrix_index1[0], "r+")
    axs[0].plot(matrix_index2[1], matrix_index2[0], "r+")
    sns.kdeplot(x = lcs_values[:,0], y = lcs_values[:,1], 
                ax = axs[2], color = "purple")
    axs[1].imshow(ref_image.reshape((n,n)), alpha = boundary_mask, vmin = -2, vmax = 6)
    sns.kdeplot(x = ncs_bivariate_density[:,0], y = ncs_bivariate_density[:,1],
                ax = axs[2], color = "orange")
    #kde2 = sns.kdeplot(x = generated_bivariate_density[:,0], y = generated_bivariate_density[:,1],
                #ax = axs[1], color = 'orange', levels = 5, label = "generated")
    purple_patch = mpatches.Patch(color='purple')
    orange_patch = mpatches.Patch(color='orange')
    plt.axvline(ref_image[int(matrix_index1[0]),int(matrix_index1[1])], color='red', linestyle = 'dashed')
    plt.axhline(ref_image[int(matrix_index2[0]),int(matrix_index2[1])], color='red', linestyle = 'dashed')
    plt.xlim(minbound,6)
    plt.ylim(minbound,6)
    axs[2].set_title(("Bivariate (" + str(nrep) + ")"))
    axs[2].legend(handles = [orange_patch, purple_patch],labels = ['NCS', 'LCS'])
    plt.savefig(figname)
    plt.clf()

def return_bivariate_indices(bivariate_file):

    biv_index = ((bivariate_file.split(".np")[0]).split("_"))[-2:]
    ms1 = int(biv_index[0])
    ms2 = int(biv_index[1])
    return [ms1,ms2]

def collect_lcs_bivariate_numbers(location_index):

    eval_folder = append_directory(2)
    biv_files = os.listdir((eval_folder + "/lcs/data/bivariate/full_mean/location_index_" + str(location_index)))
    ms1 = [return_bivariate_indices(biv_files[i])[0] for i in range(len(biv_files))]
    ms2 = [return_bivariate_indices(biv_files[i])[1] for i in range(len(biv_files))]
    return [ms1,ms2]


def produce_conditional_lcs_and_ncs_bivariate_density_with_variables():


    n = 20
    year_index = 0
    RS_folder = append_directory(3)
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    residuals_type = "residuals2"
    cell_size = .1
    nrep = 500
    location_indices = [1847]
    for location_index in location_indices:
        maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                     center_latitudes, cell_size, n,
                                                                                     residuals_type)
        maxima = maxima_and_mask[0]
        mask = maxima_and_mask[1]
        ncs_images = collect_ncs_images(location_index)
        #lcs_images = np.load((RS_folder + "/evaluation/lcs/data/univariate/full_mean/location_index_" + str(location_index) + "/univariate_lcs_images_year_"
                              #+ str(year_index) + "_nugget_1e5_500.npy"))
        window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
        mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
        boundary_mask = all_boundary_masks[location_index,:,:]
        missing_indices = np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1))
        missing_indices_list = collect_lcs_bivariate_numbers(location_index)
        missing_indices1 = missing_indices_list[0]
        missing_indices2 = missing_indices_list[1]
        for i,missing_index1 in enumerate(missing_indices1):
            missing_index2 = missing_indices2[i]
            folder_name = "figures/bivariate/location_" + str(location_index)
            print(missing_index1)
            print(missing_index2)
            if os.path.exists((RS_folder + "/evaluation/lcs/data/bivariate/full_mean/location_index_" + str(location_index) +
                                "/bivariate_lcs_nugget_1e5_" + str(nrep) + "_" + str(int(missing_index1)) + "_" +
                                 str(int(missing_index2)) + ".npy")):
                lcs_values = np.load((RS_folder + "/evaluation/lcs/data/bivariate/full_mean/location_index_" + str(location_index)
                                       + "/bivariate_lcs_nugget_1e5_" + str(nrep) + "_" + str(int(missing_index1)) + "_" +
                                       str(missing_index2) + ".npy"))
                print(lcs_values.size)
                if(lcs_values.size > 1):
                    lcs_values = np.log(lcs_values)
                    if((np.quantile(lcs_values, [.1]))[0] < -5.):
                        minbound = -30.
                    else:
                        minbound = -2
                    if(os.path.exists(folder_name)== False):
                        os.makedirs(folder_name)
                    figname = (folder_name + "/lcs_and_ncs_conditional_bivariate_density_center_location_" + 
                        str(location_index) + "_missing_location_" + str(missing_index1) + "_" + str(missing_index2) + ".png")
                    produce_conditional_ncs_and_lcs_bivariate_density(mask, n, missing_index1, missing_index2,
                                                        ncs_images, lcs_values, np.log(maxima[:,:,year_index]),
                                                        figname, boundary_mask, minbound)


def produce_conditional_ncs_bivariate_density_with_extremal_coefficient(mask, n, missing_index1,
                                                                    missing_index2, ncs_images,
                                                                    ref_image, figname, boundary_mask,
                                                                    RS_extremal_matrix, true_extremal_matrix):
    nrep = ncs_images.shape[0]
    fig, axs = plt.subplots(ncols = 4, figsize = (10,3))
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
    axs[2].axvline(ref_image[int(matrix_index1[0]),int(matrix_index1[1])], color='red', linestyle = 'dashed')
    axs[2].axhline(ref_image[int(matrix_index2[0]),int(matrix_index2[1])], color='red', linestyle = 'dashed')
    plt.xlim(-2,6)
    plt.ylim(-2,6)
    axs[2].set_title(("Bivariate (" + str(nrep) + ")"))
    axs[2].legend(handles = [orange_patch],labels = ['NCS'])
    h = RS_extremal_matrix[:,0]
    real_ext_coeff = 2-RS_extremal_matrix[:,2]
    axs[3].plot(h, real_ext_coeff, "red")
    axs[3].set_xlim(0,5.5)
    axs[3].set_ylim(0,1)
    axs[3].set_xlabel("Distance Lag (h)")
    axs[3].set_ylabel("2-Extremal Coefficient")
    h = true_extremal_matrix[:,0]
    true_ext_coeff = 2-true_extremal_matrix[:,2]
    axs[3].plot(h, true_ext_coeff, "blue")
    axs[3].set_xlim(0,2.5)
    axs[3].set_ylim(0,1)
    axs[3].set_xlabel("Distance Lag (h)")
    axs[3].set_ylabel("2-Extremal Coefficient")
    plt.savefig(figname)
    plt.clf()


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

            

def produce_conditional_ncs_bivariate_density_with_extremal_coefficient_and_variables():


    n = 20
    bins = 50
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
        RS_extremal_matrix = np.load((RS_folder + "/evaluation/extremal_coefficient/data/one_tenth/20_by_20/model2/RedSea/RS_extremal_coefficient_mean_aggregate_location_" + str(location_index) + ".npy"))
        true_extremal_matrix = np.zeros((5,(bins+1),3))
        for i in range(1,6):
            true_extremal_matrix[i,:,:] = np.load((RS_folder + "/evaluation/extremal_coefficient/data/one_tenth/20_by_20/model2/true/true_extremal_coefficient_mean_aggregate_location_" + str(location_index) + "_"
                                        + str(i) + ".npy"))
        for i,missing_index1 in enumerate(missing_indices1):
                missing_index2 = missing_indices2[i]
                folder_name = "figures/extremal_bivariate/location_" + str(location_index)
                if(os.path.exists(folder_name)== False):
                    os.makedirs(folder_name)
                figname = (folder_name + "/conditional_bivariate_density_center_location_" + 
                        str(location_index) + "_missing_location_" + str(missing_index1[0]) + "_"
                         + str(missing_index2[0]) + ".png")
                produce_conditional_ncs_bivariate_density_with_extremal_coefficient(mask, n, missing_index1,
                                                                    missing_index2, ncs_images,
                                                                    np.log(maxima[:,:,year_index]), figname,
                                                                    boundary_mask, RS_extremal_matrix,
                                                                    true_extremal_matrix)
                

def produce_conditional_ncs_marginal_and_bivariate_density_with_extremal_coefficient(mask, n,
                                                                    missing_index1,
                                                                    missing_index2, ncs_images,
                                                                    ref_image, figname, boundary_mask,
                                                                    RS_extremal_matrix, true_extremal_matrix):
    nrep = ncs_images.shape[0]
    fig, axs = plt.subplots(ncols = 3, nrows = 2, figsize = (10,6))
    mask_reshaped = (mask.reshape((n,n))).astype(float)
    matrix_index1 = index_to_matrix_index(missing_index1, n)
    matrix_index2 = index_to_matrix_index(missing_index2, n)
    ncs_bivariate_density = np.concatenate([(ncs_images[:,:,int(matrix_index1[0]),int(matrix_index1[1])]).reshape((nrep,1)),
                                                   (ncs_images[:,:,int(matrix_index2[0]),int(matrix_index2[1])]).reshape((nrep,1))],
                                                   axis = 1)
    axs[0,0].imshow(ref_image.reshape((n,n)), alpha = mask_reshaped, vmin = -2, vmax = 6)
    axs[0,0].plot(matrix_index1[1], matrix_index1[0], "r+")
    axs[0,0].plot(matrix_index2[1], matrix_index2[0], "r+")
    axs[0,1].imshow(ref_image.reshape((n,n)), alpha = boundary_mask, vmin = -2, vmax = 6)
    axs[0,1].plot(matrix_index1[1], matrix_index1[0], "r+")
    axs[0,1].plot(matrix_index2[1], matrix_index2[0], "r+")
    sns.kdeplot(x = ncs_bivariate_density[:,0], y = ncs_bivariate_density[:,1],
                ax = axs[0,2], color = "orange", levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99])
    #kde2 = sns.kdeplot(x = generated_bivariate_density[:,0], y = generated_bivariate_density[:,1],
                #ax = axs[1], color = 'orange', levels = 5, label = "generated")
    #blue_patch = mpatches.Patch(color='blue')
    orange_patch = mpatches.Patch(color='orange')
    axs[0,2].axvline(ref_image[int(matrix_index1[0]),int(matrix_index1[1])], color='red', linestyle = 'dashed')
    axs[0,2].axhline(ref_image[int(matrix_index2[0]),int(matrix_index2[1])], color='red', linestyle = 'dashed')
    axs[0,2].set_xlim(-2,6)
    axs[0,2].set_ylim(-2,6)
    axs[0,2].set_title(("Bivariate (" + str(nrep) + ")"))
    axs[0,2].legend(handles = [orange_patch],labels = ['NCS'])
    h = RS_extremal_matrix[:,0]
    real_ext_coeff = 2-RS_extremal_matrix[:,2]
    axs[1,0].plot(h, real_ext_coeff, "red")
    axs[1,0].set_xlim(0,5.5)
    axs[1,0].set_ylim(0,1)
    axs[1,0].set_xlabel("Distance Lag (h)")
    axs[1,0].set_ylabel("2-Extremal Coefficient")
    for i in range(5):
        h = true_extremal_matrix[0,:,0]
        true_ext_coeff = 2-true_extremal_matrix[i,:,2]
        axs[1,0].plot(h, true_ext_coeff, "blue")
    axs[1,0].set_xlim(0,2.5)
    axs[1,0].set_ylim(0,1)
    axs[1,0].set_xlabel("Distance Lag (h)")
    axs[1,0].set_ylabel("2-Extremal Coefficient")
    ncs_marginal_density = ncs_images[:,:,int(matrix_index1[0]),int(matrix_index1[1])]
    ncs_pdd = pd.DataFrame(ncs_marginal_density,
                                    columns = None)
    sns.kdeplot(data = ncs_pdd, palette = ["orange"], ax = axs[1,1], levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99])
    axs[1,1].axvline(ref_image[int(matrix_index1[0]),int(matrix_index1[1])], 
                color='red', linestyle = 'dashed')
    axs[1,1].set_title(("Marginal (" + str(nrep) + ")"))
    axs[1,1].set_xlim(-4,8)
    axs[1,1].set_ylim(0,1.5)
    #location = index_to_spatial_location(minX, maxX, minY, maxY, n, missing_true_index)
    #rlocation = (round(location[0],2), round(location[1],2))
    #axs[1].set_xlabel("location: " + str(rlocation))
    axs[1,1].legend(labels = ['NCS'])

    ncs_marginal_density = ncs_images[:,:,int(matrix_index2[0]),int(matrix_index2[1])]
    ncs_pdd = pd.DataFrame(ncs_marginal_density,
                                    columns = None)
    sns.kdeplot(data = ncs_pdd, palette = ["orange"], ax = axs[1,2], levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99])
    axs[1,2].axvline(ref_image[int(matrix_index2[0]),int(matrix_index2[1])], 
                color='red', linestyle = 'dashed')
    axs[1,2].set_title(("Marginal (" + str(nrep) + ")"))
    axs[1,2].set_xlim(-4,8)
    axs[1,2].set_ylim(0,1.5)
    #location = index_to_spatial_location(minX, maxX, minY, maxY, n, missing_true_index)
    #rlocation = (round(location[0],2), round(location[1],2))
    #axs[1].set_xlabel("location: " + str(rlocation))
    axs[1,2].legend(labels = ['NCS'])

    plt.savefig(figname)
    plt.clf()


                
def produce_conditional_ncs_marginal_bivariate_density_with_extremal_coefficient_and_variables():


    n = 20
    year_index = 0
    bins = 50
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
        RS_extremal_matrix = np.load((RS_folder + "/evaluation/extremal_coefficient/data/one_tenth/20_by_20/model2/RedSea/RS_extremal_coefficient_mean_aggregate_location_" + str(location_index) + ".npy"))
        true_extremal_matrix = np.zeros((5,(bins+1),3))
        for j in range(5):
            true_extremal_matrix[j,:,:] = np.load((RS_folder + "/evaluation/extremal_coefficient/data/one_tenth/20_by_20/model2/true/true_extremal_coefficient_mean_aggregate_location_" + str(location_index) + "_" 
                                        + str(j+1) + ".npy"))
        for i,missing_index1 in enumerate(missing_indices1):
                missing_index2 = missing_indices2[i]
                folder_name = "figures/extremal_marginal_bivariate/location_" + str(location_index)
                if(os.path.exists(folder_name)== False):
                    os.makedirs(folder_name)
                figname = (folder_name + "/conditional_marginal_bivariate_density_center_location_" + 
                        str(location_index) + "_missing_location_" + str(missing_index1[0]) + "_"
                         + str(missing_index2[0]) + ".png")
                produce_conditional_ncs_marginal_and_bivariate_density_with_extremal_coefficient(mask, n,
                                                                    missing_index1,
                                                                    missing_index2, ncs_images,
                                                                    np.log(maxima[:,:,year_index]), figname,
                                                                    boundary_mask, RS_extremal_matrix,
                                                                    true_extremal_matrix)
                

def produce_moving_window_conditional_ncs_marginal_density(mask, n, ncs_centers, ref_value, ref_image,
                                                           figname, boundary_mask, matrix_index):

    fig, axs = plt.subplots(ncols = 3, figsize = (10,4))
    generated_pdd = pd.DataFrame(ncs_centers,
                                    columns = None)
    nrep = ncs_centers.shape[0]
    #partially_observed_field = np.multiply(mask.astype(bool), observed_vector.reshape((n,n)))
    mask = mask.astype(float).reshape((n,n))
    axs[0].imshow(ref_image.reshape((n,n)), alpha = mask, vmin = -2, vmax = 6)
    axs[0].plot(matrix_index[1], matrix_index[0], "r+")
    axs[1].imshow(ref_image.reshape((n,n)), alpha = boundary_mask, vmin = -2, vmax = 6)
    axs[1].plot(matrix_index[1], matrix_index[0], "r+")
    sns.kdeplot(data = generated_pdd, palette = ["orange"], ax = axs[2])
    plt.axvline(ref_value, 
                color='red', linestyle = 'dashed')
    print(ref_value)
    axs[2].set_title(("Marginal (" + str(nrep) + ")"))
    axs[2].set_xlim(-4,8)
    axs[2].set_ylim(0,1.5)
    #location = index_to_spatial_location(minX, maxX, minY, maxY, n, missing_true_index)
    #rlocation = (round(location[0],2), round(location[1],2))
    #axs[1].set_xlabel("location: " + str(rlocation))
    axs[2].legend(labels = ['NCS'])
    plt.savefig(figname)
    plt.clf()

def produce_moving_window_conditional_ncs_marginal_density_with_variables(center_location):

    n = 20
    year_index = 0
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    boundary_mask = all_boundary_masks[center_location,:,:]
    residuals_type = "residuals2"
    cell_size = .1
    center_window_matrix = return_window_matrix(center_location, center_longitudes, center_latitudes, cell_size, n)
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(center_location, center_longitudes,
                                                                                     center_latitudes, cell_size, n,
                                                                                     residuals_type)
    mask = apply_global_mask(center_window_matrix, global_mask, all_boundary_masks, n)
    maxima = maxima_and_mask[0]
    ref_image = np.log(maxima[:,:,year_index])
    for i in range(10,20):
        for j in range(n):
            location_index = int(center_window_matrix[i,j,2])
            if(location_index != -1):
                ncs_images = collect_ncs_images(location_index)
                if ncs_images is None:
                    pass
                else:
                    ncs_images = collect_ncs_images(location_index)
                    ncs_centers = ncs_images[:,:,10,10]
                    folder_name = "figures/marginal/moving_window/center_" + str(center_location)
                    if(os.path.exists(folder_name)== False):
                        os.makedirs(folder_name)
                    figname = (folder_name + "/conditional_marginal_density_location_" + 
                                str(location_index) + ".png")
                    matrix_index = [i,j]
                    produce_moving_window_conditional_ncs_marginal_density(mask, n,
                                                                ncs_centers, ref_image[i,j], ref_image,
                                                                figname, boundary_mask, matrix_index)
                    

def produce_moving_window_conditional_ncs_marginal_bivariate_extremal_with_variables(location_index, year_index):


    nrep = 500
    NCS_RS_folder = append_directory(3)
    eval_folder = append_directory(2)
    n = 20
    bins = 50
    cell_size = .1
    center_longitudes = np.load((NCS_RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((NCS_RS_folder + "/data/center_latitudes.npy"))
    all_boundary_masks = np.load((NCS_RS_folder + "/data/all_boundary_masks.npy"))
    global_mask = np.load((NCS_RS_folder + "/data/global_mask_0.05.npy"))
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    residuals_type = "residuals2"
    ncs_images = (np.load((eval_folder + "/moving_window/data/location_index_" + str(location_index) + 
                          "/moving_window_ncs_model2_" + str(location_index) + "_year_" + str(year_index)
                            + "_" +str(nrep) + ".npy"))).reshape((nrep,1,n,n))
    missing_indices = np.argwhere((mask.flatten() == 0))
    missing_indices1 = missing_indices[np.random.randint(0, missing_indices.shape[0],20)]
    missing_indices2 = missing_indices[np.random.randint(0, missing_indices.shape[0],20)]
    RS_extremal_matrix = np.load((RS_folder + "/evaluation/extremal_coefficient/data/one_tenth/20_by_20/model2/RedSea/RS_extremal_coefficient_mean_aggregate_location_" + str(location_index) + ".npy"))
    true_extremal_matrix = np.zeros((5,(bins+1),3))
    for j in range(5):
        true_extremal_matrix[j,:,:] = np.load((RS_folder + "/evaluation/extremal_coefficient/data/one_tenth/20_by_20/model2/true/true_extremal_coefficient_mean_aggregate_location_" + str(location_index) + "_" 
                                    + str(j+1) + ".npy"))
    boundary_mask = all_boundary_masks[location_index,:,:]
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                            center_latitudes, cell_size, n,
                                                                            residuals_type)
    maxima = maxima_and_mask[0]
    for i,missing_index1 in enumerate(missing_indices1):
        missing_index2 = missing_indices2[i]
        folder_name = "figures/extremal_marginal_bivariate/moving_window/center_" + str(location_index)
        if(os.path.exists(folder_name)== False):
            os.makedirs(folder_name)
        figname = (folder_name + "/conditional_marginal_bivariate_density_center_location_" + 
                str(location_index) + "_missing_location_" + str(missing_index1[0]) + "_"
                    + str(missing_index2[0]) + ".png")
        produce_conditional_ncs_marginal_and_bivariate_density_with_extremal_coefficient(mask, n,
                                                                    missing_index1,
                                                                    missing_index2, ncs_images,
                                                                    np.log(maxima[:,:,year_index]), figname, boundary_mask,
                                                                    RS_extremal_matrix, true_extremal_matrix)
    

produce_conditional_lcs_and_ncs_bivariate_density_with_variables()