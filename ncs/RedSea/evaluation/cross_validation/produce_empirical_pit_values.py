import numpy as np
from append_directories import *
RS_folder = append_directory(3)
eval_folder = append_directory(2)
sys.path.append(eval_folder)
import matplotlib.pyplot as plt
import seaborn as sns
from process_red_sea_data import *
from collect_ncs_images import *
import geopandas as gdp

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
    

def produce_empirical_value(mask, boundary_mask, ref_image, ncs_images, n, nrep):

    missing_index = 210
    matrix_index = index_to_matrix_index(missing_index, n)
    ncs_images = ncs_images[:,:,2:22,2:22]
    ncs_values = (ncs_images[:,:,matrix_index[0],matrix_index[1]]).reshape((nrep))
    ref_value = ref_image[matrix_index[0],matrix_index[1]]
    mask_value = mask[matrix_index[0],matrix_index[1]]
    boundary_value = boundary_mask[matrix_index[0],matrix_index[1]]
    if((mask_value == 0.) & (boundary_value == 1.)):
        empirical_pit = np.mean(np.where(ncs_values < ref_value, 1., 0.))
    else:
        empirical_pit = -1.
    return empirical_pit

def produce_empirical_value_without_mask(boundary_mask, ref_image, ncs_images, n, nrep):

    missing_index = 210
    matrix_index = index_to_matrix_index(missing_index, n)
    ncs_values = (ncs_images[:,:,matrix_index[0],matrix_index[1]]).reshape((nrep))
    ref_value = ref_image[matrix_index[0],matrix_index[1]]
    boundary_value = boundary_mask[matrix_index[0],matrix_index[1]]
    if((boundary_value == 1.)):
        empirical_pit = np.mean(np.where(ncs_values < ref_value, 1., 0.))
    else:
        empirical_pit = -1.
    return empirical_pit



def produce_lcs_empirical_value(mask, boundary_mask, ref_image, lcs_values, n, nrep):

    missing_index = 210
    matrix_index = index_to_matrix_index(missing_index, n)
    ref_value = ref_image[matrix_index[0],matrix_index[1]]
    mask_value = mask[matrix_index[0],matrix_index[1]]
    boundary_value = boundary_mask[matrix_index[0],matrix_index[1]]
    if((mask_value == 0.) & (boundary_value == 1.)):
        empirical_pit = np.mean(np.where(np.log(lcs_values) < ref_value, 1., 0.))
    else:
        empirical_pit = -1.
    return empirical_pit


def produce_lcs_empirical_value_without_mask(boundary_mask, ref_image, lcs_values, n, nrep):

    missing_index = 210
    matrix_index = index_to_matrix_index(missing_index, n)
    ref_value = ref_image[matrix_index[0],matrix_index[1]]
    boundary_value = boundary_mask[matrix_index[0],matrix_index[1]]
    if((boundary_value == 1.)):
        empirical_pit = np.mean(np.where(np.log(lcs_values) < ref_value, 1., 0.))
    else:
        empirical_pit = -1.
    return empirical_pit


def return_locations_with_boundary_empirical_pits(center_longitudes, center_latitudes, large_center_longitudes, 
                                                  large_center_latitudes, all_boundary_masks, large_cell_size, nl_type,
                                                  alpha = None, mask_number = None, mask_type = None):
    
    location_indices = []
    large_locations = collect_locations(large_cell_size, nl_type, alpha = alpha, mask_number = mask_number, mask_type = mask_type)
    missing_index = 210  
    n = 20
    nrep = 500

    for i, large_location_index in enumerate(large_locations):
        small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
        boundary_mask = all_boundary_masks[small_location_index,:,:]
        residuals_type = "residuals2"
        maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                               large_center_longitudes, large_center_latitudes,
                                                                               large_cell_size, n, residuals_type)
        maxima = maxima_and_mask[0]

        if mask_type is None:
            if alpha is None:
                lcs_file = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
            else:

                lcs_file = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
        else:
            if alpha is None:
                lcs_file = ("data/cell_size_" + str(large_cell_size) + "/" + str(mask_type) + "/" + nl_type + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
            else:

                lcs_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
                
        if(os.path.exists(lcs_file)):
            lcs_values = np.load(lcs_file)
            if(lcs_values.size > 1):
                ref_image = np.log(maxima[:,:,year_index])
                pit = produce_lcs_empirical_value_without_mask(boundary_mask, ref_image, lcs_values, n, nrep)
                if((pit <= 0.) & (pit >= 1.)):
                    location_indices.append(large_location_index)
    return location_indices

def return_locations_with_boundary_empirical_pits_with_variables(large_cell_size, nl_type, alpha = None,
                                                                 mask_number = None, mask_type = None):

    RS_folder = append_directory(3)
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    location_indices = return_locations_with_boundary_empirical_pits(center_longitudes, center_latitudes, large_center_longitudes, 
                                                  large_center_latitudes, all_boundary_masks, large_cell_size, nl_type,
                                                  alpha = alpha, mask_number = mask_number, mask_type = mask_type)
    return location_indices



def produce_empirical_pit_values_via_number(large_cell_size, nl_type, mask_number, alpha = None):

    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_locations = collect_locations(large_cell_size, nl_type, alpha = alpha, mask_number = mask_number)
    n = 20
    cell_size = .1
    residuals_type = "residuals2"
    nrep = 500
    call = 0
    year_index = 0
    missing_index = 210
    number_of_locations = large_center_longitudes.shape[0]
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    near_far_mask = np.load(("data/mask1/near_0.02_far_0.05_mask.npy"))
    empirical_values = -1*np.ones((len(large_locations),2))
    for i, large_location_index in enumerate(large_locations):
        small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
        boundary_mask = all_boundary_masks[small_location_index,:,:]
        mask = np.logical_and(near_far_mask, all_boundary_masks[small_location_index,:,:])
        if alpha is None:
            ncs_images = np.load("data/mask" + str(mask_number) + "/" + nl_type + "/location_index_" + str(large_location_index) + "/ncs_images_year_"
                             + str(year_index) + "_" + str(nrep) + "_" + str(call) + ".npy")
        else:
            ncs_images = np.load("data/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_location_index) + "/ncs_images_year_"
                             + str(year_index) + "_" + str(nrep) + "_" + str(call) + ".npy")
        maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                               large_center_longitudes, large_center_latitudes,
                                                                               cell_size, n, residuals_type)
        maxima = maxima_and_mask[0]
        mask = np.logical_and(near_far_mask, boundary_mask)
        ref_image = np.log(maxima[:,:,year_index])
        empirical_values[i,0] = large_location_index
        empirical_values[i,1] = produce_empirical_value(mask, boundary_mask, ref_image, ncs_images, n, nrep)

    empirical_values[empirical_values != -1.]
    return empirical_values


def produce_empirical_pit_values_via_mask(year_index, large_cell_size, nl_type, p, mask_type, alpha = None):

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
                maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                                    large_center_longitudes, large_center_latitudes,
                                                                                    cell_size, n, residuals_type)
                maxima = maxima_and_mask[0]
                mask = np.logical_and(mask, boundary_mask)
                ref_image = np.log(maxima[:,:,year_index])
                empirical_values[i,0] = large_location_index
                empirical_values[i,1] = produce_empirical_value(mask, boundary_mask, ref_image, ncs_images, n, nrep)
    print(empirical_values.shape)
    empirical_values = empirical_values[empirical_values[:,1] != -1,:]
    print(empirical_values.shape)
    return empirical_values


def produce_averaged_empirical_pit_values_via_mask(large_cell_size, nl_type, p, mask_type, alpha = None):

    year_indices = [0,4,9,14,]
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
                maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                                    large_center_longitudes, large_center_latitudes,
                                                                                    cell_size, n, residuals_type)
                maxima = maxima_and_mask[0]
                mask = np.logical_and(mask, boundary_mask)
                ref_image = np.log(maxima[:,:,year_index])
                empirical_values[i,0] = large_location_index
                empirical_values[i,1] = produce_empirical_value(mask, boundary_mask, ref_image, ncs_images, n, nrep)
    print(empirical_values.shape)
    empirical_values = empirical_values[empirical_values[:,1] != -1,:]
    print(empirical_values.shape)
    return empirical_values



def produce_empirical_lcs_pit_values_via_number(large_cell_size, nl_type, mask_number, year_index, alpha = None):

    RS_folder = append_directory(3)
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_locations = collect_locations(large_cell_size, nl_type, alpha = alpha, mask_number = mask_number)
    n = 20
    cell_size = .1
    residuals_type = "residuals2"
    nrep = 500
    call = 0
    missing_index = 210
    number_of_locations = large_center_longitudes.shape[0]
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    near_far_mask = np.load(("data/mask" + str(mask_number) + "/near_0.02_far_0.05_mask.npy"))
    empirical_values = -1*np.ones((len(large_locations),2))
    for i, large_location_index in enumerate(large_locations):
        small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
        boundary_mask = all_boundary_masks[small_location_index,:,:]
        if alpha is None:
            lcs_file = ("data/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
        else:

            lcs_file = ("data/mask" + str(mask_number) + "/" + nl_type + "/location_index_" + 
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
                ref_value = ref_image.flatten()[missing_index]
                empirical_values[i,0] = large_location_index
                empirical_values[i,1] = produce_lcs_empirical_value_without_mask(boundary_mask, ref_value, lcs_values, n, nrep)

    empirical_values = empirical_values[empirical_values[:,1] != -1.]
    return empirical_values


def produce_empirical_lcs_pit_values_via_mask_type(large_cell_size, nl_type, mask_type, year_index, alpha = None):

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
    empirical_values = -1*np.ones((len(large_locations),2))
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
                empirical_values[i,0] = large_location_index
                empirical_values[i,1] = produce_lcs_empirical_value_without_mask(boundary_mask, ref_image, lcs_values, n, nrep)

    empirical_values = empirical_values[empirical_values[:,1] != -1.]
    return empirical_values


def produce_lcs_empirical_pit_distribution(large_cell_size, nl_type, year_index, alpha = None,
                                           mask_number = None, mask_type = None):
    
    if mask_number is not None:
        if alpha is None:
            figname = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/"
            + nl_type + "/empirical_pit_year_" + str(year_index) + ".png")
        else:
            figname = ("data/cell_size_" +str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) 
            + "/empirical_pit_year_" + str(year_index) + ".png")
        empirical_values = produce_empirical_lcs_pit_values_via_number(large_cell_size, nl_type, mask_number, year_index, alpha)

    else:
        if alpha is None:
            figname = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/"
                        + nl_type + "/lcs_empirical_pit_year_" + str(year_index) + ".png")
        else:
            figname = ("data/cell_size_" +str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) 
            + "/lcs_empirical_pit_year_" + str(year_index) + ".png")
        empirical_values = produce_empirical_lcs_pit_values_via_mask_type(large_cell_size, nl_type, mask_type, year_index, alpha)

    
    fig, ax = plt.subplots(nrows = 1, ncols = 1)
    df = pd.DataFrame(empirical_values[:,1], columns = None)
    ax.hist(empirical_values[:,1], bins = 20, color = "purple")
    ax.set_ylim(0,60)
    ax.legend(labels = ['LCS'])
    plt.savefig(figname)



def produce_empirical_pit_distribution(year_index, nl_type, large_cell_size, p, alpha = None, mask_type = None):


    if alpha is None:
        figname = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/ncs_empirical_pit_"
                    + str(year_index) + ".png")
    else:
        figname = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" +
                    nl_type + "/alpha_" + str(alpha) + "/ncs_empirical_pit_year_" + str(year_index) + ".png")
    print(figname)
    empirical_values = produce_empirical_pit_values_via_mask(year_index, large_cell_size, nl_type, p, mask_type, alpha)
    fig, ax = plt.subplots(nrows = 1, ncols = 1)
    df = pd.DataFrame(empirical_values, columns = None)
    ax.hist(empirical_values[:,1], bins = 10, color = "orange")
    ax.set_ylim(0,20)
    ax.legend(labels = ['NCS'])
    ax.set_title(("reps " + str(empirical_values.shape[0])))
    plt.savefig(figname)

def produce_empirical_pit_distribution_across_years(year_indices, nl_type, large_cell_size, p, alpha = None, mask_type = None):

    if alpha is None:
        figname = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/ncs_empirical_pit.png")
    else:
        figname = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" +
                    nl_type + "/alpha_" + str(alpha) + "/ncs_empirical_pit.png")
    empirical_values = np.zeros((0,2))
    for year_index in year_indices:
        print(year_index)
        values = produce_empirical_pit_values_via_mask(year_index, large_cell_size, nl_type, p, mask_type, alpha)
        print(values.shape)
        empirical_values = np.concatenate([empirical_values, values], axis = 0)
    fig, ax = plt.subplots(nrows = 1, ncols = 1)
    df = pd.DataFrame(empirical_values, columns = None)
    ax.hist(empirical_values[:,1], bins = 10, color = "orange")
    ax.legend(labels = ['NCS'])
    ax.set_title(("reps " + str(empirical_values.shape[0])))
    plt.savefig(figname)


def produce_lcs_empirical_pit_distribution_across_years(year_indices, nl_type, large_cell_size, p, alpha = None, mask_type = None):

    if alpha is None:
        figname = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/lcs_empirical_pit.png")
    else:
        figname = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" +
                    nl_type + "/alpha_" + str(alpha) + "/lcs_empirical_pit.png")
    empirical_values = np.zeros((0,2))
    for year_index in year_indices:
        values = produce_empirical_lcs_pit_values_via_mask_type(large_cell_size, nl_type, mask_type, year_index, alpha)
        empirical_values = np.concatenate([empirical_values, values], axis = 0)
    fig, ax = plt.subplots(nrows = 1, ncols = 1)
    df = pd.DataFrame(empirical_values, columns = None)
    ax.hist(empirical_values[:,1], bins = 10, color = "orange")
    ax.legend(labels = ['LCS'])
    ax.set_title(("reps " + str(empirical_values.shape[0])))
    plt.savefig(figname)

def return_cv_longitudes_and_latitudes(empirical_pits):

    RS_folder = append_directory(3)
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    cv_indices = (empirical_pits[:,0]).tolist()
    cv_locations = np.zeros((len(cv_indices),2))
    for i,large_location_index in enumerate(cv_indices):
        cv_locations[i,0] = large_center_longitudes[int(large_location_index)]
        cv_locations[i,1] = large_center_latitudes[int(large_location_index)]

    return cv_locations

def create_cv_geopandas_dataframe(empirical_pits):
   
    data = empirical_pits[:,1]
    cv_locations = return_cv_longitudes_and_latitudes(empirical_pits)
    gdf = gpd.GeoDataFrame(
    ((data).T), geometry=gpd.points_from_xy(cv_locations[:,0], cv_locations[:,1]), crs="EPSG:4326")
    gdf.columns = ["pit", "geometry"]
    return gdf


def produce_lcs_empirical_pit_map(figname, large_cell_size, nl_type, year_index, 
                                  alpha = None, mask_number = None, mask_type = None):

    if mask_type is not None:
        empirical_pits = produce_empirical_lcs_pit_values_via_mask_type(large_cell_size, nl_type, mask_type, 
                                                                        year_index, alpha = alpha)
    else:
        empirical_pits = produce_empirical_lcs_pit_values_via_number(large_cell_size, nl_type, mask_type, 
                                                                        year_index, alpha = alpha)
    cv_gdf = create_cv_geopandas_dataframe(empirical_pits)
    ax = cv_gdf.plot(column = "pit", figsize = (16,24), markersize = 200., cmap = "viridis")
    #plt.autoscale(False)
    #world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
    #world.to_crs(cv_gdf.crs).plot(ax=ax, color='none', edgecolor='black')
    #ax.axis("off")
    fig_folder = ("data/cell_size_" + str(large_cell_size) + "/maps")
    plt.savefig((fig_folder + "/" + figname))
    plt.clf()


def produce_ncs_empirical_pit_map(figname, large_cell_size, nl_type, year_index, p, 
                                  alpha = None, mask_type = None):

    empirical_pits = produce_empirical_pit_values_via_mask(year_index, large_cell_size, nl_type, p, mask_type, 
                                                            alpha = alpha)
    cv_gdf = create_cv_geopandas_dataframe(empirical_pits)
    ax = cv_gdf.plot(column = "pit", figsize = (16,24), markersize = 200., cmap = "viridis")
    #plt.autoscale(False)
    #world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
    #world.to_crs(cv_gdf.crs).plot(ax=ax, color='none', edgecolor='black')
    #ax.axis("off")
    fig_folder = ("data/cell_size_" + str(large_cell_size) + "/maps")
    plt.savefig((fig_folder + "/" + figname))
    plt.clf()


def produce_averaged_ncs_empirical_pit_map(figname, large_cell_size, nl_type, p, 
                                  alpha = None, mask_type = None):
    year_indices = [0,4,9,14,19,24,29]
    empirical_pits = np.zeros((0,2))
    for year_index in year_indices:
        current_empirical_pits = produce_empirical_pit_values_via_mask(year_index, large_cell_size, nl_type, p, mask_type, 
                                                            alpha = alpha)
        empirical_pits = np.concatenate([empirical_pits,current_empirical_pits], axis = 0)
    cv_gdf = create_cv_geopandas_dataframe(empirical_pits)
    ax = cv_gdf.plot(column = "pit", figsize = (16,24), markersize = 200., cmap = "viridis")
    #plt.autoscale(False)
    #world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
    #world.to_crs(cv_gdf.crs).plot(ax=ax, color='none', edgecolor='black')
    #ax.axis("off")
    fig_folder = ("data/cell_size_" + str(large_cell_size) + "/maps")
    plt.savefig((fig_folder + "/" + figname))
    plt.clf()

nl_type = 'mean'
mask_number = None
alpha = None
large_cell_size = .3
mask_type = "dense"
year_indices = [0,9,29,4,14,19,24]
p = .1
"""
for year_index in year_indices:
    if alpha is None:
        lcs_figname = "lcs_pit_red_sea_" + mask_type + "_" + nl_type + "_year_" + str(year_index) + ".png"
        ncs_figname = "ncs_pit_red_sea_" + mask_type + "_" + nl_type + "_year_" + str(year_index) + ".png"
    else:
        lcs_figname = "lcs_pit_red_sea_" + mask_type + "_" + nl_type + "_alpha_" + str(alpha) + "_year_" + str(year_index) + ".png"
        ncs_figname = "ncs_pit_red_sea_" + mask_type + "_" + nl_type + "_alpha_" + str(alpha) + "_year_" + str(year_index) + ".png"
    produce_lcs_empirical_pit_distribution(large_cell_size, nl_type, year_index, alpha = alpha,
                                            mask_number = mask_number, mask_type = mask_type)
    produce_empirical_pit_distribution(year_index, nl_type, large_cell_size, p, alpha = alpha, mask_type = mask_type)
    produce_lcs_empirical_pit_map(lcs_figname, large_cell_size, nl_type, year_index, alpha = alpha,
                                       mask_number = mask_number, mask_type = mask_type)
    #produce_ncs_empirical_pit_map(ncs_figname, large_cell_size, nl_type, year_index, 
                                  #p, alpha = alpha, mask_type = mask_type)"""
produce_empirical_pit_distribution_across_years(year_indices, nl_type, large_cell_size, p, alpha, mask_type)
produce_lcs_empirical_pit_distribution_across_years(year_indices, nl_type, large_cell_size, p, alpha = alpha, mask_type = mask_type)
figname = "averaged_ncs_pit_red_sea_dense_fixed_alpha_" + str(alpha) + ".png"
produce_averaged_ncs_empirical_pit_map(figname, large_cell_size, nl_type, p, 
                                  alpha = alpha, mask_type = mask_type)
