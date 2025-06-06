import numpy as np
from append_directories import *
RS_folder = append_directory(3)
eval_folder = append_directory(2)
sys.path.append(eval_folder)
import matplotlib.pyplot as plt
import seaborn as sns
from process_red_sea_data import *
from collect_ncs_images import *


def extract_location(location_file):

    return int(location_file.split("_")[2])

def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))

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


def produce_mse_per_mask_nl_type(year_index, mask_type, nl_type, p, alpha = None):

    large_cell_size = .3
    RS_folder = append_directory(3)
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_locations = collect_locations(large_cell_size, nl_type, alpha = alpha, mask_type = mask_type)
    n = 20
    cell_size = .1
    residuals_type = "residuals2"
    nrep = 250
    call = 0
    missing_index = 210
    number_of_locations = large_center_longitudes.shape[0]
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    empirical_values = -1*np.ones((len(large_locations),2))
    ncs_mses = np.zeros((0,1))
    for i, large_location_index in enumerate(large_locations):
        small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
        if alpha is None:
            location_folder = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type
                              + "/" + nl_type +"/location_index_" + str(large_location_index))
        else:
            location_folder = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type
                              + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_location_index))
        boundary_mask = all_boundary_masks[small_location_index,:,:]
        mask_file = (location_folder + "/mask_year_" + str(year_index) + "_.npy")
        if os.path.exists(mask_file):
            mask = np.load(mask_file)
            mask = np.logical_and(mask, all_boundary_masks[small_location_index,:,:])
            if alpha is None:
                ncs_file = (location_folder + "/ncs_images_year_"
                                + str(year_index) + "_" + str(p) + "_" + str(nrep) + "_"  + str(call) + ".npy")
            else:
                ncs_file = (location_folder + "/ncs_images_year_"
                                + str(year_index) + "_" + str(p) + "_" + str(nrep) + "_" + str(call) + ".npy")
            if(os.path.exists(ncs_file)):
                ncs_images = np.load(ncs_file)
                ncs_images = (ncs_images[:,:,2:22,2:22]).reshape((nrep,n,n))
                maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                                    large_center_longitudes, large_center_latitudes,
                                                                                    cell_size, n, residuals_type)
                maxima = maxima_and_mask[0]
                mask = np.logical_and(mask, boundary_mask)
                ref_image = np.log(maxima[:,:,year_index])
                missing_index = 210
                matrix_index = index_to_matrix_index(missing_index, n)
                ref_value = ref_image[matrix_index[0],matrix_index[1]]
                ncs_values = (ncs_images[:,matrix_index[0],matrix_index[1]]).reshape((nrep))
                ref_values = np.tile((ref_value.reshape((1,1))), reps = (nrep,1))
                mse = np.nanmean(np.square(np.subtract(ref_values,ncs_values)))
                ncs_mses = np.concatenate([ncs_mses, np.array([[mse]])], axis = 0)

    return np.mean(ncs_mses)


def produce_lcs_mse_per_mask_nl_type(year_index, mask_type, nl_type, p, alpha = None):

    large_cell_size = .3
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
    lcs_mses = np.zeros((0,1))
    for i, large_location_index in enumerate(large_locations):
        small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
        boundary_mask = all_boundary_masks[small_location_index,:,:]
        if alpha is None:
            lcs_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
        else:

            lcs_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type +  "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
            
        if(os.path.exists(lcs_file)):
            lcs_values = np.load(lcs_file)
            if(lcs_values.size > 1):
                maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                               large_center_longitudes, large_center_latitudes,
                                                                               cell_size, n, residuals_type)
                maxima = maxima_and_mask[0]
                ref_image = np.log(maxima[:,:,year_index])
                missing_index = 210
                matrix_index = index_to_matrix_index(missing_index, n)
                ref_value = ref_image[matrix_index[0],matrix_index[1]]
                ref_values = np.tile((ref_value.reshape((1,1))), reps = (nrep,1))
                mse = np.nanmean(np.square(np.subtract(ref_values,np.log(lcs_values))))
                if(mse!= np.inf):
                    lcs_mses = np.concatenate([lcs_mses, np.array([[mse]])], axis = 0)
    return np.mean(lcs_mses)


def produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None):

    year_indices = [0,4,9,14,19,24,29]
    lcs_mses = np.zeros((0,1))
    for year_index in year_indices:
        lcs_mse = produce_lcs_mse_per_mask_nl_type(year_index, mask_type, nl_type, p, alpha)
        lcs_mses = np.concatenate([lcs_mses, np.array([[lcs_mse]])], axis = 0)
    return np.mean(lcs_mses)        


def produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None):

    year_indices = [0,4,9,14,19,24,29]
    ncs_mses = np.zeros((0,1))
    for year_index in year_indices:
        ncs_mse = produce_mse_per_mask_nl_type(year_index, mask_type, nl_type, p, alpha)
        ncs_mses = np.concatenate([ncs_mses, np.array([[ncs_mse]])], axis = 0)
    return np.mean(ncs_mses)  



"""
mask_type = "sparse"
p = .01
nl_type = "global_mean"
alpha = None
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None)
print("lcs global sparse ")
print(lcs_mse)
print("ncs global sparse ")
print(ncs_mse)


year_index = 0
mask_type = "dense"
p = .1
nl_type = "global_mean"
alpha = None
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None)
print("lcs global dense")
print(lcs_mse)
print("ncs global dense")
print(ncs_mse)


year_index = 0
mask_type = "sparse"
p = .01
nl_type = "mean"
alpha = None
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None)
print("lcs mean sparse")
print(lcs_mse)
print("ncs mean sparse")
print(ncs_mse)


year_index = 0
mask_type = "dense"
p = .1
nl_type = "mean"
alpha = None
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None)
print("lcs mean dense")
print(lcs_mse)
print("ncs mean dense")
print(ncs_mse)

year_index = 0
mask_type = "sparse"
p = .01
nl_type = "mean"
alpha = None
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha = None)
print("lcs mean sparse")
print(lcs_mse)
print("ncs mean sparse")
print(ncs_mse)


year_index = 0
mask_type = "dense"
p = .1
nl_type = "fixed"
alpha = 1.
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
print("lcs fixed 1 dense")
print(lcs_mse)
print("ncs fixed 1 dense")
print(ncs_mse)

year_index = 0
mask_type = "sparse"
p = .01
nl_type = "fixed"
alpha = 1.
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
print("lcs fixed 1 sparse")
print(lcs_mse)
print("ncs fixed 1 sparse")
print(ncs_mse)


year_index = 0
mask_type = "dense"
p = .1
nl_type = "fixed"
alpha = 1.5
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
print("lcs fixed 1.5 dense")
print(lcs_mse)
print("ncs fixed 1.5 dense")
print(ncs_mse)

year_index = 0
mask_type = "sparse"
p = .01
nl_type = "fixed"
alpha = 1.5
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
print("lcs fixed 1.5 sparse")
print(lcs_mse)
print("ncs fixed 1.5 sparse")
print(ncs_mse)

year_index = 0
mask_type = "dense"
p = .1
nl_type = "fixed"
alpha = 1.8
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
print("lcs fixed 1.8 dense")
print(lcs_mse)
print("ncs fixed 1.8 dense")
print(ncs_mse)

year_index = 0
mask_type = "sparse"
p = .01
nl_type = "fixed"
alpha = 1.8
lcs_mse = produce_lcs_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
ncs_mse = produce_mse_per_mask_nl_type_across_years(mask_type, nl_type, p, alpha)
print("lcs fixed 1.8 sparse")
print(lcs_mse)
print("ncs fixed 1.8 sparse")
print(ncs_mse)"""