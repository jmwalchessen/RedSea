import numpy as np
import torch as th
import subprocess
import os
from append_directories import *
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from process_red_sea_data import *

#global mask is (1000,4379)
def apply_global_mask(window_matrix, global_mask, all_boundary_masks, n):
    
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = window_matrix[i,j,2]
            if(location_index != -1):
                mask[i,j] = float(int(global_mask[int(location_index)]) & int(all_boundary_masks[int(location_index),int(n/2),int(n/2)]))

    return mask

def extract_integer(filename):

    return (int(filename.split('.')[0].split('_')[-1]))

def concatenate_lcs_files(location_index, year_index, nrep, n):

    RS_NCS_folder = append_directory(3)
    eval_folder = append_directory(2)
    lcs_folder = (eval_folder + "/data/location_index_" + str(location_index))
    center_longitudes = np.load((RS_NCS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_NCS_folder + "/data/center_latitudes.npy"))
    all_boundary_masks = np.load((RS_NCS_folder + "/data/all_boundary_masks.npy"))
    residuals_type = "residuals2"
    cell_size = .1
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                     center_latitudes, cell_size, n,
                                                                                     residuals_type)
    maxima = maxima_and_mask[0]
    ref_image = np.log(maxima[:,:,year_index])
    boundary_mask = maxima_and_mask[1]
    global_mask = np.load((RS_NCS_folder + "/data/global_mask_0.05.npy"))
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size,
                                         n)
    mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    missing_indices =  np.squeeze(np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1)))
    print(missing_indices)
    filenames = [f for f in os.listdir(lcs_folder) if os.path.isfile(os.path.join(lcs_folder, f))]
    filenames = sorted(filenames, key = extract_integer)
    lcs_samples = np.zeros((nrep,0))
    lcs_mask = np.ones((n**2))
    lcs_images = -5*np.ones((nrep,n**2))
    lcs_images[:,mask.flatten() == 1] = (np.tile(ref_image.reshape(1,n**2), reps = (nrep,1)))[:,mask.flatten()==1]
    for i,f in enumerate(filenames):
        print(f)
        missing_index = (extract_integer(f)-1)
        print(missing_index)
        current_lcs_samples = np.load((lcs_folder + "/" + f))
        print(current_lcs_samples.shape)
        if(current_lcs_samples.size == nrep):
            print("enter")
            current_lcs_samples = np.log(current_lcs_samples)
            print(current_lcs_samples[0:10])
            print(np.mean(current_lcs_samples))
            lcs_samples = np.concatenate([lcs_samples, current_lcs_samples.reshape((nrep,1))],
                                          axis = 1)
            if(missing_index < len(missing_indices)):
                lcs_mask[missing_index] = 0
            else:
                lcs_mask[missing_index] = -1
            lcs_images[:,missing_index] = current_lcs_samples

    #lcs_images[:,lcs_mask == 0] = lcs_samples
    lcs_images = lcs_images.reshape((nrep,n,n))
    lcs_mask = lcs_mask.reshape((n,n))
    return lcs_images, lcs_mask


def extract_location(location_file):

    return int(location_file.split("_")[2])

def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))

def collect_locations(large_cell_size, nl_type, alpha = None, mask_number = None, mask_type = None):

    locations = []
    eval_folder = append_directory(2)
    if alpha is None:
        if mask_number is not None:
            location_files = os.listdir((eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type))
        else:
            location_files = os.listdir((eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type))

    else:
        if mask_number is not None:
            location_files = os.listdir((eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type
                                         + "/alpha_" + str(alpha)))
        else:
            location_files = os.listdir((eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha)))

    for location_file in location_files:
        if ".png" in location_file:
            pass
        else:
            locations.append(extract_location(location_file))

    return locations

def remove_files():

    eval_folder = append_directory(2)
    nl_type = "fixed"
    mask_type = "sparse"
    large_cell_size = .3
    alpha = 1.8
    mask_number = None
    locations = collect_locations(large_cell_size, nl_type, alpha = alpha, mask_number = mask_number, mask_type = mask_type)
    for large_location_index in locations:
        if alpha is None:
            location_folder = (eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/"
                                + mask_type + "/" + nl_type + "/location_index_" + str(large_location_index))
        else:
            location_folder = (eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/"
                                + mask_type + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_location_index))
        file_names = os.listdir(location_folder)
        for file_name in file_names:
            if((file_name == "univariate_lcs_nugget_1e1_500_year_9_211.npy") | (file_name == "univariate_lcs_nugget_1e1_500_211.npy") |
               (file_name == "lcs_conditional_marginal_year_0.png") | (file_name == "lcs_conditional_marginal_year_9.png")
               | (file_name == "mask_year_9_.npy") | (file_name == "mask_year_1_.npy") | (file_name == "lcs_conditional_marginal.png")
               | (file_name == "univariate_lcs_nugget_1e1_500_year_10_211.npy")):
            
                os.remove(location_folder + "/" + file_name)

location_index = 2325
year_index = 0
nrep = 500
n = 20
lcs_images_and_mask = concatenate_lcs_files(location_index, year_index, nrep, n)
eval_folder = append_directory(2)
np.save((eval_folder + "/data/location_index_" + str(location_index) + "/univariate_lcs_images_4000_mean_nl_year_" + str(year_index) + ".npy"), lcs_images_and_mask[0])

location_index = 578
year_index = 0
nrep = 500
n = 20
lcs_images_and_mask = concatenate_lcs_files(location_index, year_index, nrep, n)
eval_folder = append_directory(2)
np.save((eval_folder + "/data/location_index_" + str(location_index) + "/univariate_lcs_images_4000_mean_nl_year_" + str(year_index) + ".npy"), lcs_images_and_mask[0])

location_index = 3773
year_index = 0
nrep = 500
n = 20
lcs_images_and_mask = concatenate_lcs_files(location_index, year_index, nrep, n)
eval_folder = append_directory(2)
np.save((eval_folder + "/data/location_index_" + str(location_index) + "/univariate_lcs_images_4000_mean_nl_year_" + str(year_index) + ".npy"), lcs_images_and_mask[0])