import numpy as np
from append_directories import *
RS_folder = append_directory(3)
eval_folder = append_directory(2)
sys.path.append(eval_folder)
import matplotlib.pyplot as plt
import seaborn as sns
from process_red_sea_data import *
from collect_ncs_images import *
import CRPS.CRPS as pscore
from matplotlib import patches as mpatches
import scipy
from scipy import stats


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

def collect_checked_locations(large_cell_size, nl_type, p, alpha = None, mask_type = None):

    year_indices = [0,4,9,14,19,24,29]
    lcs_files = [("univariate_lcs_nugget_1e1_500_year_" + str(year_index) + "_211.npy") for year_index in year_indices]
    ncs_files = [("ncs_images_year_" + str(year_index) + "_" + str(p) + "_250_0.npy") for year_index in year_indices]
    locations = set([])
    if alpha is None:
        location_files = os.listdir(("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type))
    else:
        location_files = os.listdir(("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha)))

    
    for i in range(len(location_files)):
        counter = 0
        if alpha is None:
            current_folder = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type)
        else:
            current_folder = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha))

        for j in range(len(lcs_files)):
            current_file = current_folder + "/" + location_files[i] + "/" + lcs_files[j]
            if not os.path.exists(current_file):
                counter = 1
        
        for j in range(len(ncs_files)):
            current_file = current_folder + "/" + location_files[i] + "/" + ncs_files[j]
            if not os.path.exists(current_file):
                counter = 1

        if(counter == 0):
            locations.add(extract_location(location_files[i]))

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


def produce_crps_per_mask_nl_type(year_index, mask_type, nl_type, p, alpha = None):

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
    crps_values = np.zeros((0))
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
                crps_output = pscore(ncs_values, ref_value).compute()
                crps_values = np.concatenate([crps_values, np.array([crps_output[0]])], axis = 0)

    return crps_values


def produce_lcs_crps_per_mask_nl_type(year_index, mask_type, nl_type, p, alpha = None):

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
    crps_values = np.zeros((0))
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
                lcs_values = lcs_values.reshape((nrep))
                crps_output = pscore(np.log(lcs_values), ref_value).compute()
                crps_values = np.concatenate([crps_values, np.array([crps_output[0]])], axis = 0)
                
    return crps_values


def compute_crps(mask_type, nl_type, p, alpha = None):

    year_indices = [0,4,9,14,19,24,29]
    crps_array = np.zeros((0))
    for year_index in year_indices:
        crps_values = produce_crps_per_mask_nl_type(year_index, mask_type, nl_type, p, alpha)
        crps_array = np.concatenate([crps_array, crps_values], axis = 0)
    return crps_array

def compute_lcs_crps(mask_type, nl_type, p, alpha = None):

    year_indices = [0,4,9,14,19,24,29]
    lcs_crps_array = np.zeros((0))
    for year_index in year_indices:
        lcs_crps_values = produce_lcs_crps_per_mask_nl_type(year_index, mask_type, nl_type, p, alpha)
        lcs_crps_array = np.concatenate([lcs_crps_array, lcs_crps_values], axis = 0)
    return lcs_crps_array

def visualize_crps_distribution(mask_type, nl_type, p, alpha = None):


    crps_values = compute_crps(mask_type, nl_type, p, alpha = None)
    fig, ax = plt.subplots()
    sns.kdeplot(data = crps_values, ax = ax)
    plt.show()

def visualize_two_crps_distributions(mask_type, p):

    mean_crps_values = compute_crps(mask_type, "mean", p, alpha = None)
    global_mean_crps_values = compute_crps(mask_type, "global_mean", p, alpha = None)
    fixed1_crps_values = compute_crps(mask_type, "fixed", p, alpha = 1.)
    fixed15_crps_values = compute_crps(mask_type, "fixed", p, alpha = 1.5)
    print(np.quantile(global_mean_crps_values, [.99]))
    print(np.quantile(mean_crps_values, [.99]))
    print(np.quantile(fixed1_crps_values, [.99]))
    print(np.quantile(fixed15_crps_values, [.99]))
    fig, ax = plt.subplots()
    sns.kdeplot(data = mean_crps_values, ax = ax, color = 'blue')
    sns.kdeplot(data = global_mean_crps_values, ax = ax, color = 'green')
    sns.kdeplot(data = fixed1_crps_values, ax = ax, color = 'red')
    sns.kdeplot(data = fixed15_crps_values, ax = ax, color = 'pink')
    plt.show()


def visualize_two_lcs_crps_distributions(mask_type, p):

    mean_crps_values = compute_lcs_crps(mask_type, "mean", p, alpha = None)
    global_mean_crps_values = compute_lcs_crps(mask_type, "global_mean", p, alpha = None)
    fixed1_crps_values = compute_lcs_crps(mask_type, "fixed", p, alpha = 1.)
    fixed15_crps_values = compute_lcs_crps(mask_type, "fixed", p, alpha = 1.5)
    print(np.quantile(global_mean_crps_values, [.99]))
    print(np.quantile(mean_crps_values, [.99]))
    print(np.quantile(fixed1_crps_values, [.99]))
    print(np.quantile(fixed15_crps_values, [.99]))
    fig, ax = plt.subplots()
    sns.kdeplot(data = mean_crps_values, ax = ax, color = 'blue')
    sns.kdeplot(data = global_mean_crps_values, ax = ax, color = 'green')
    sns.kdeplot(data = fixed1_crps_values, ax = ax, color = 'red')
    sns.kdeplot(data = fixed15_crps_values, ax = ax, color = 'pink')
    plt.show()


def paper_crps_distributions():

    fig, axes = plt.subplots(nrows = 2, ncols = 2, figsize=(10,10))
    mask_type = "sparse"
    p = .01
    mean_sparse_crps_values = compute_crps(mask_type, "mean", p, alpha = None)
    global_mean_sparse_crps_values = compute_crps(mask_type, "global_mean", p, alpha = None)

    mask_type = "dense"
    p = .1
    mean_dense_crps_values = compute_crps(mask_type, "mean", p, alpha = None)
    global_mean_dense_crps_values = compute_crps(mask_type, "global_mean", p, alpha = None)

    mask_type = "sparse"
    p = .01
    lcs_mean_sparse_crps_values = compute_lcs_crps(mask_type, "mean", p, alpha = None)
    lcs_global_mean_sparse_crps_values = compute_lcs_crps(mask_type, "global_mean", p, alpha = None)

    mask_type = "dense"
    p = .01
    lcs_mean_dense_crps_values = compute_lcs_crps(mask_type, "mean", p, alpha = None)
    lcs_global_mean_dense_crps_values = compute_lcs_crps(mask_type, "global_mean", p, alpha = None)

    print(np.quantile(mean_sparse_crps_values, [.99]))
    print(np.quantile(global_mean_sparse_crps_values, [.99]))


    fig, ax = plt.subplots(nrows = 2, ncols = 2, figsize = (10,10))
    ax[0,0].set_xlim(-.5,4)
    ax[0,1].set_xlim(-.5,4)
    ax[1,0].set_xlim(-.5,4)
    ax[1,1].set_xlim(-.5,4)

    ax[0,0].set_ylim(0,4)
    ax[0,1].set_ylim(0,4)
    ax[1,0].set_ylim(0,4)
    ax[1,1].set_ylim(0,4)

    sns.kdeplot(data = mean_sparse_crps_values, ax = ax[0,1], color = 'blue')
    sns.kdeplot(data = global_mean_sparse_crps_values, ax = ax[0,1], color = 'green')
    sns.kdeplot(data = mean_dense_crps_values, ax = ax[1,1], color = 'blue')
    sns.kdeplot(data = global_mean_dense_crps_values, ax = ax[1,1], color = 'green')

    sns.kdeplot(data = lcs_mean_sparse_crps_values, ax = ax[0,0], color = 'blue')
    sns.kdeplot(data = lcs_global_mean_sparse_crps_values, ax = ax[0,0], color = 'green')
    sns.kdeplot(data = lcs_mean_dense_crps_values, ax = ax[1,0], color = 'blue')
    sns.kdeplot(data = lcs_global_mean_dense_crps_values, ax = ax[1,0], color = 'green')

    ax[0,0].set_xticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)
    ax[0,1].set_xticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)
    ax[1,0].set_xticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)
    ax[1,1].set_xticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)

    ax[0,0].set_yticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)
    ax[0,1].set_yticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)
    ax[1,0].set_yticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)
    ax[1,1].set_yticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)

    ax[0,0].set_title("LCS", fontsize = 20)
    ax[0,1].set_title("NCS", fontsize = 20)

    ax[0,0].set_ylabel("")
    ax[0,1].set_ylabel("")
    ax[1,0].set_ylabel("")
    ax[1,1].set_ylabel("")

    ol = mpatches.Patch(color='blue', lw = .2)
    pl = mpatches.Patch(color='green', lw = .2)
    ax[0,0].legend(handles = [ol,pl],labels = ['Local', 'Gloabl'], fontsize = 16)

    fig.text(x = .04, y = .23, s = "Dense", size = 20, rotation = "vertical")
    fig.text(x = .04, y = .7, s = "Sparse", size = 20, rotation = "vertical")

    plt.savefig("crps_fig.png")

def paper_hist_crps_distributions():

    fig, axes = plt.subplots(nrows = 2, ncols = 2, figsize=(10,10))
    mask_type = "sparse"
    p = .01
    mean_sparse_crps_values = compute_crps(mask_type, "mean", p, alpha = None)
    global_mean_sparse_crps_values = compute_crps(mask_type, "global_mean", p, alpha = None)
    profile_1_sparse_crps_values = compute_crps(mask_type, "fixed", p, alpha = 1.)
    profile_15_sparse_crps_values = compute_crps(mask_type, "fixed", p, alpha = 1.5)

    mask_type = "dense"
    p = .1
    mean_dense_crps_values = compute_crps(mask_type, "mean", p, alpha = None)
    global_mean_dense_crps_values = compute_crps(mask_type, "global_mean", p, alpha = None)
    profile_1_dense_crps_values = compute_crps(mask_type, "fixed", p, alpha = 1.)
    profile_15_dense_crps_values = compute_crps(mask_type, "fixed", p, alpha = 1.5)

    mask_type = "sparse"
    p = .01
    lcs_mean_sparse_crps_values = compute_lcs_crps(mask_type, "mean", p, alpha = None)
    lcs_global_mean_sparse_crps_values = compute_lcs_crps(mask_type, "global_mean", p, alpha = None)
    lcs_profile_1_sparse_crps_values = compute_lcs_crps(mask_type, "fixed", p, alpha = 1.)
    lcs_profile_15_sparse_crps_values = compute_lcs_crps(mask_type, "fixed", p, alpha = 1.5)

    mask_type = "dense"
    p = .01
    lcs_mean_dense_crps_values = compute_lcs_crps(mask_type, "mean", p, alpha = None)
    lcs_global_mean_dense_crps_values = compute_lcs_crps(mask_type, "global_mean", p, alpha = None)
    lcs_profile_1_dense_crps_values = compute_lcs_crps(mask_type, "fixed", p, alpha = 1.)
    lcs_profile_15_dense_crps_values = compute_lcs_crps(mask_type, "fixed", p, alpha = 1.5)
    print(np.quantile(mean_sparse_crps_values, [.99]))
    print(np.quantile(global_mean_sparse_crps_values, [.99]))


    fig, ax = plt.subplots(nrows = 2, ncols = 2, figsize = (10,10))
    ax[0,0].set_xlim(-.5,5)
    ax[0,1].set_xlim(-.5,5)
    ax[1,0].set_xlim(-.5,5)
    ax[1,1].set_xlim(-.5,5)

    ax[0,0].set_ylim(0,700)
    ax[0,1].set_ylim(0,700)
    ax[1,0].set_ylim(0,700)
    ax[1,1].set_ylim(0,700)

    sns.histplot(data = mean_sparse_crps_values, ax = ax[0,1], bins = 30, color = 'blue', alpha = .3)
    sns.histplot(data = global_mean_sparse_crps_values, ax = ax[0,1], bins = 30, color = 'green', alpha = .3)
    sns.histplot(data = profile_1_sparse_crps_values, ax = ax[0,1], bins = 30, color = 'orange', alpha = .3)
    sns.histplot(data = profile_15_sparse_crps_values, ax = ax[0,1], bins = 30, color = 'purple', alpha = .3)

    sns.histplot(data = mean_dense_crps_values, ax = ax[1,1], bins = 30, color = 'blue', alpha = .3)
    sns.histplot(data = global_mean_dense_crps_values, ax = ax[1,1], bins = 30, color = 'green', alpha = .3)
    sns.histplot(data = profile_1_dense_crps_values, ax = ax[1,1], bins = 30, color = 'orange', alpha = .3)
    sns.histplot(data = profile_15_dense_crps_values, ax = ax[1,1], bins = 30, color = 'purple', alpha = .3)

    sns.histplot(data = lcs_mean_sparse_crps_values, ax = ax[0,0], bins = 30, color = 'blue', alpha = .3)
    sns.histplot(data = lcs_global_mean_sparse_crps_values, ax = ax[0,0], bins = 30, color = 'green', alpha = .3)
    sns.histplot(data = lcs_profile_1_sparse_crps_values, ax = ax[0,0], bins = 30, color = 'orange', alpha = .3)
    sns.histplot(data = lcs_profile_15_sparse_crps_values, ax = ax[0,0], bins = 30, color = 'purple', alpha = .3)

    sns.histplot(data = lcs_mean_dense_crps_values, ax = ax[1,0], bins = 30, color = 'blue')
    sns.histplot(data = lcs_global_mean_dense_crps_values, ax = ax[1,0], bins = 30, color = 'green', alpha = .3)
    sns.histplot(data = lcs_profile_1_dense_crps_values, ax = ax[1,0], bins = 30, color = 'orange', alpha = .3)
    sns.histplot(data = lcs_profile_15_dense_crps_values, ax = ax[1,0], bins = 30, color = 'purple', alpha = .3)

    ax[0,0].set_xticks(ticks = [0,1,2,3,4,5], labels = [0,1,2,3,4,5], fontsize = 20)
    ax[0,1].set_xticks(ticks = [0,1,2,3,4,5], labels = [0,1,2,3,4,5], fontsize = 20)
    ax[1,0].set_xticks(ticks = [0,1,2,3,4,5], labels = [0,1,2,3,4,5], fontsize = 20)
    ax[1,1].set_xticks(ticks = [0,1,2,3,4,5], labels = [0,1,2,3,4,5], fontsize = 20)
    #ax[0,1].set_xticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)
    #ax[1,0].set_xticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)
    #ax[1,1].set_xticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)

    ax[0,0].set_yticks(ticks = [0,100,200,300,400,500], labels = [0,100,200,300,400,500], fontsize = 20)
    ax[0,1].set_yticks(ticks = [0,100,200,300,400,500], labels = [0,100,200,300,400,500], fontsize = 20)
    ax[1,0].set_yticks(ticks = [0,100,200,300,400,500], labels = [0,100,200,300,400,500], fontsize = 20)
    ax[1,1].set_yticks(ticks = [0,100,200,300,400,500], labels = [0,100,200,300,400,500], fontsize = 20)
    #ax[0,1].set_yticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)
    #ax[1,0].set_yticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)
    #ax[1,1].set_yticks(ticks = [0,1,2,3,4], labels = [0,1,2,3,4], fontsize = 20)

    ax[0,0].set_title("LCS", fontsize = 20)
    ax[0,1].set_title("NCS", fontsize = 20)

    ax[0,0].set_ylabel("")
    ax[0,1].set_ylabel("")
    ax[1,0].set_ylabel("")
    ax[1,1].set_ylabel("")

    bl = mpatches.Patch(color='blue', lw = .2)
    gl = mpatches.Patch(color='green', lw = .2)
    ol = mpatches.Patch(color='orange', lw = .2)
    pl = mpatches.Patch(color='purple', lw = .2)
    ax[0,0].legend(handles = [bl,gl, ol, pl],labels = ['Local', 'Gloabl',r"Profile $\nu = 1$",r"Profile $\nu = 1.5$"], fontsize = 16)

    fig.text(x = .04, y = .23, s = "Dense", size = 20, rotation = "vertical")
    fig.text(x = .04, y = .7, s = "Sparse", size = 20, rotation = "vertical")

    plt.savefig("crps_hist.png")


def collect_common_location_indices():

    large_cell_size = .3
    nl_type = "mean"
    alpha = None
    mask_type = "dense"
    p = .1
    mean_dense_locations = collect_checked_locations(large_cell_size, nl_type, p, alpha, mask_type)

    large_cell_size = .3
    nl_type = "mean"
    alpha = None
    mask_type = "sparse"
    p = .01
    mean_sparse_locations = collect_checked_locations(large_cell_size, nl_type, p, alpha, mask_type)

    large_cell_size = .3
    nl_type = "global_mean"
    alpha = None
    mask_type = "dense"
    p = .1
    global_mean_dense_locations = collect_checked_locations(large_cell_size, nl_type, p, alpha, mask_type)

    large_cell_size = .3
    nl_type = "global_mean"
    alpha = None
    mask_type = "sparse"
    p = .01
    global_mean_sparse_locations = collect_checked_locations(large_cell_size, nl_type, p, alpha, mask_type)

    large_cell_size = .3
    nl_type = "fixed"
    alpha = 1.
    p = .1
    mask_type = "dense"
    fixed1_dense_locations = collect_checked_locations(large_cell_size, nl_type, p, alpha, mask_type)

    large_cell_size = .3
    nl_type = "fixed"
    alpha = 1.
    p = .01
    mask_type = "sparse"
    fixed1_sparse_locations = collect_checked_locations(large_cell_size, nl_type, p, alpha, mask_type)

    large_cell_size = .3
    nl_type = "fixed"
    alpha = 1.5
    p = .1
    mask_type = "dense"
    fixed15_dense_locations = collect_checked_locations(large_cell_size, nl_type, p, alpha, mask_type)

    large_cell_size = .3
    nl_type = "fixed"
    alpha = 1.5
    p = .01
    mask_type = "sparse"
    fixed15_sparse_locations = collect_checked_locations(large_cell_size, nl_type, p, alpha, mask_type)


    large_cell_size = .3
    nl_type = "fixed"
    alpha = 1.
    p = .1
    mask_type = "dense"
    fixed18_dense_locations = collect_checked_locations(large_cell_size, nl_type, p, alpha, mask_type)

    large_cell_size = .3
    nl_type = "fixed"
    alpha = 1.8
    p = .01
    mask_type = "sparse"
    fixed18_sparse_locations = collect_checked_locations(large_cell_size, nl_type, p, alpha, mask_type)


    locations = fixed18_sparse_locations.intersection(fixed18_dense_locations, fixed15_dense_locations,
                                                      fixed15_sparse_locations, fixed1_sparse_locations,
                                                      fixed1_dense_locations, mean_sparse_locations,
                                                      mean_dense_locations, global_mean_dense_locations,
                                                      global_mean_sparse_locations)
    return locations

    
"""
mask_type = "dense"
p = .1
alpha = None
#crps_array = compute_crps(mask_type, nl_type, p, alpha)
#print(np.mean(crps_array))
#print(np.median(crps_array))
#paper_crps_distributions()
#print(collect_common_location_indices())
large_cell_size = .3
nl_type = "mean"""


#paper_crps_distributions()
mask_type = "sparse"
nl_type = "global_mean"
p = .01
#crps_array = compute_lcs_crps(mask_type, nl_type, p, alpha = None)
paper_hist_crps_distributions()