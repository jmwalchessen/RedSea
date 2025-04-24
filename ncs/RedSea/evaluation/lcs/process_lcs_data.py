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
    lcs_folder = ("data/univariate/full_mean/location_index_" + str(location_index))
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
    lcs_images = np.zeros((nrep,n**2))
    lcs_images = np.tile(ref_image.reshape(1,n**2), reps = (nrep,1))
    for i,f in enumerate(filenames):
        missing_index = (extract_integer(f)-1)
        current_lcs_samples = np.load((lcs_folder + "/" + f))
        if(current_lcs_samples.size == nrep):
            current_lcs_samples = np.log(current_lcs_samples)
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

location_index = 1847
year_index = 0
nrep = 500
n = 20 
lcs_images_and_mask = concatenate_lcs_files(location_index, year_index, nrep, n)
np.save("data/univariate/full_mean/location_index_1847/univariate_lcs_images_nugget_1e5_500.npy", lcs_images_and_mask[0])
np.save("data/univariate/full_mean/location_index_1847/univariate_lcs_mask_nugget_1e5_500.npy", lcs_images_and_mask[1])