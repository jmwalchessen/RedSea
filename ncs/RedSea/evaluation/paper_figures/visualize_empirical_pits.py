import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from append_directories import *
RS_folder = append_directory(3)
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from process_red_sea_data import *


def extract_location(location_file):

    return int(location_file.split("_")[2])

def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))

def collect_locations(large_cell_size, nl_type, alpha = None, mask_number = None, mask_type = None):

    locations = []
    if alpha is None:
        if mask_number is not None:
            location_files = os.listdir((eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type))
        else:
            location_files = os.listdir((eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type))

    else:
        if mask_number is not None:
            location_files = os.listdir((eval_folder + "/cross_validaiton/data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type
                                         + "/alpha_" + str(alpha)))
        else:
            location_files = os.listdir((eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha)))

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
            lcs_file = (eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
        else:

            lcs_file = (eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/" + mask_type +  "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + 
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

def produce_empirical_lcs_pit_values_across_years(large_cell_size, nl_type, mask_type, year_indices, alpha):

    empirical_values = np.zeros((0,2))
    for year_index in year_indices:
        values = produce_empirical_lcs_pit_values_via_mask_type(large_cell_size, nl_type, mask_type, year_index, alpha)
        empirical_values = np.concatenate([empirical_values, values], axis = 0)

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


def produce_empirical_pit_values_across_years(large_cell_size, nl_type, mask_type, year_indices, alpha, p):
    empirical_values = np.zeros((0,2))
    for year_index in year_indices:
        values = produce_empirical_pit_values_via_mask(year_index, large_cell_size, nl_type, p, mask_type, alpha)
        empirical_values = np.concatenate([empirical_values, values], axis = 0)
    return empirical_values

def qq_plot_uniform(data1, data2):

    fig, ax = plt.subplots()
    (osm, osr), (slope, intercept, r) = stats.probplot(data1, dist="uniform")
    ax.plot(osm, osr, color = 'green')
    ax.plot(osm, slope * np.array(osm) + intercept, '-')
    (osm, osr), (slope, intercept, r) = stats.probplot(data2, dist="uniform")
    ax.plot(osm, osr, color = 'blue')
    ax.plot(osm, slope * np.array(osm) + intercept, '-', color = "blue")
    #stats.probplot(data, dist="uniform", plot=ax)

    #plt.title('QQ Plot with Scipy')
    plt.show()

large_cell_size = .3
nl_type = "mean"
alpha = None
year_index = 0
mask_type = "dense"
year_indices = [0,4,9,14,19,24,29]
p = .1
lcs_empirical_values = produce_empirical_lcs_pit_values_across_years(large_cell_size, nl_type, mask_type, year_indices, alpha)
ncs_empirical_values = produce_empirical_pit_values_across_years(large_cell_size, nl_type, mask_type, year_indices, alpha, p)
print(lcs_empirical_values)
qq_plot_uniform(lcs_empirical_values[:,1], ncs_empirical_values[:,1])
