import numpy as np
import torch as th
import matplotlib.pyplot as plt
from append_directories import *
eval_folder = append_directory(2)
RS_folder = append_directory(3)
sys.path.append(eval_folder)
from process_red_sea_data import *
from collect_ncs_images import *

def collect_location_indices():

    location_indices = os.listdir((eval_folder + "/data"))
    location_indices = [int(((location_indices[i]).split("_index_"))[1]) for i in range(len(location_indices))]
    return location_indices

def apply_global_mask(window_matrix, global_mask, all_boundary_masks, n):
    
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = window_matrix[i,j,2]
            if(location_index != -1):
                mask[i,j] = float(int(global_mask[int(location_index)]) & int(all_boundary_masks[int(location_index),int(n/2),int(n/2)]))

    return mask

def is_exceedance(location_index, global_mask, center_longitudes, center_latitudes, residuals_type,
                  cell_size, n, all_boundary_masks, year_index, exceedance_level):
    

    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                     center_latitudes, cell_size, n,
                                                                                     residuals_type)
    maxima = (maxima_and_mask[0])[:,:,year_index]

    mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)

    partially_obs_field = np.multiply(np.log(maxima), mask)
    if(np.any(partially_obs_field.flatten() > exceedance_level)):
        return True
    else:
        return False
    

def return_exceedance_regions_per_location(location_index, global_mask, center_longitudes, center_latitudes, residuals_type,
                  cell_size, n, all_boundary_masks, year_index, exceedance_level):
    
    file_indices = [0,20,25,30,35,40,45,50,55,60]
    padded_n = 24
    ncs_file = "ncs_model2_mean_nl"
    
    exceedance_value = is_exceedance(location_index, global_mask, center_longitudes, center_latitudes, residuals_type,
                  cell_size, n, all_boundary_masks, year_index, exceedance_level)
    if(exceedance_value == True):
        ncs_images = collect_ncs_images_via_indices(location_index, file_indices, ncs_file, padded_n, n)
        exceedance_regions = (ncs_images > exceedance_level)
        return exceedance_regions
    else:
        return None


def produce_exceedance_regions_with_variables(exceedance_level):


    location_indices = collect_location_indices()
    n = 20
    nrep = 500
    number_of_locations = 4397
    cell_size = .1
    residuals_type = "residuals2"
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    year_index = 0
    exceedance_regions = np.zeros((number_of_locations,nrep,1,n,n))
    for location_index in location_indices:


        ex_region = return_exceedance_regions_per_location(location_index, global_mask, center_longitudes,
                                                           center_latitudes, residuals_type, cell_size, n,
                                                           all_boundary_masks, year_index, exceedance_level)
        print(type(ex_region))
        if(type(ex_region) == 'numpy.ndarray'):
            exceedance_regions[location_index,:,:,:] = ex_region
            print(location_index)
    
    return exceedance_regions



produce_exceedance_regions_with_variables(5)