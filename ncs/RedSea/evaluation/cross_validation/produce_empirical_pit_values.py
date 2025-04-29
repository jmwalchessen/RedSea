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

    print(location_file)
    return int(location_file.split("_")[2])

def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))

def collect_locations(nl_type, mask_number, cell_size, alpha = None):

    locations = []
    if alpha is None:
        location_files = os.listdir(("data/cell_size_" + str(cell_size) + "/mask" + str(mask_number) + "/" + nl_type))
    else:
        location_files = os.listdir(("data/cell_size_" + str(cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha)))

    for location_file in location_files:
        if ".png" not in location_file:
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
    ncs_values = (ncs_images[:,:,matrix_index[0],matrix_index[1]]).reshape((nrep))
    ref_value = ref_image[matrix_index[0],matrix_index[1]]
    mask_value = mask[matrix_index[0],matrix_index[1]]
    boundary_value = boundary_mask[matrix_index[0],matrix_index[1]]
    if((mask_value == 0.) & (boundary_value == 1.)):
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
        empirical_pit = np.mean(np.where(lcs_values < ref_value, 1., 0.))
    else:
        empirical_pit = -1.
    print(empirical_pit)
    return empirical_pit


def produce_empirical_pit_values(nl_type, mask_number, large_cell_size, p_near, p_far, alpha = None):

    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_0.3_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_0.3_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_locations = collect_locations(nl_type, mask_number, large_cell_size, alpha)
    n = 20
    residuals_type = "residuals2"
    nrep = 500
    call = 0
    cell_size = .1
    year_index = 0
    missing_index = 210
    number_of_locations = large_center_longitudes.shape[0]
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    near_far_mask = np.load(("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/near_"
                              + str(p_near) + "_far_" + str(p_far) + "_mask.npy"))
    empirical_values = np.zeros((len(large_locations)))
    for i, large_location_index in enumerate(large_locations):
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
        empirical_values[i] = produce_empirical_value(mask, boundary_mask, ref_image, ncs_images, n, nrep)

    return empirical_values



def produce_lcs_empirical_pit_values(nl_type, mask_number, large_cell_size, p_near, p_far, alpha = None):

    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_0.3_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_0.3_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_locations = collect_locations(nl_type, mask_number, large_cell_size, alpha)
    n = 20
    residuals_type = "residuals2"
    nrep = 500
    call = 0
    cell_size = .1
    year_index = 0
    missing_index = 210
    number_of_locations = large_center_longitudes.shape[0]
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    near_far_mask = np.load(("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/near_"
                              + str(p_near) + "_far_" + str(p_far) + "_mask.npy"))
    empirical_values = np.zeros((len(large_locations)))
    for i, large_location_index in enumerate(large_locations):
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
                lcs_values = np.log(lcs_values)
                maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                                    large_center_longitudes, large_center_latitudes,
                                                                                    cell_size, n, residuals_type)
                maxima = maxima_and_mask[0]
                mask = np.logical_and(near_far_mask, boundary_mask)
                ref_image = np.log(maxima[:,:,year_index])
                empirical_values[i] = produce_lcs_empirical_value(mask, boundary_mask, ref_image, lcs_values, n, nrep)

    return empirical_values


def produce_empirical_pit_distribution(nl_type, mask_number, cell_size, p_near, p_far, alpha = None):

    if alpha is None:
        figname = "data/cell_size_" + str(cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/empirical_pit.png"
    else:
        figname = "data/cell_size_" + str(cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha) + "/empirical_pit.png"
    empirical_values = produce_empirical_pit_values(nl_type, mask_number, cell_size, p_near, p_far, alpha)
    fig, ax = plt.subplots(nrows = 1, ncols = 1)
    df = pd.DataFrame(empirical_values, columns = None)
    ax.hist(empirical_values, bins = 20, color = "orange")
    ax.legend(labels = ['NCS'])
    plt.savefig(figname)


def produce_lcs_empirical_pit_distribution(nl_type, mask_number, cell_size, p_near, p_far, alpha = None):

    if alpha is None:
        figname = "data/cell_size_" + str(cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/lcs_empirical_pit.png"
    else:
        figname = ("data/cell_size_" + str(cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_"
        + str(alpha) + "/lcs_empirical_pit.png")
    empirical_values = produce_lcs_empirical_pit_values(nl_type, mask_number, cell_size, p_near, p_far, alpha)
    print(empirical_values)
    fig, ax = plt.subplots(nrows = 1, ncols = 1)
    df = pd.DataFrame(empirical_values, columns = None)
    ax.hist(empirical_values, bins = 20, color = "orange")
    ax.legend(labels = ['LCS'])
    if alpha is not None:
        titlename = (str(nl_type) + " " + str(alpha))
    else:
        titlename = (str(nl_type))
    ax.set_title(titlename)
    plt.savefig(figname)


nl_type = "fixed"
mask_number = 1
cell_size = .3
alpha = 1.8
p_near = .02
p_far = .05
produce_lcs_empirical_pit_distribution(nl_type, mask_number, cell_size, p_near, p_far, alpha)