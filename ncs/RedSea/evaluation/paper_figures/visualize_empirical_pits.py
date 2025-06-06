import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from append_directories import *
RS_folder = append_directory(3)
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from process_red_sea_data import *
import seaborn as sns
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import ImageGrid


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
            location_folder = (eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/" + mask_type
                              + "/" + nl_type +"/location_index_" + str(large_location_index))
        else:
            location_folder = (eval_folder + "/cross_validation/data/cell_size_" + str(large_cell_size) + "/" + mask_type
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
    empirical_values = empirical_values[empirical_values[:,1] != -1,:]
    return empirical_values


def produce_empirical_pit_values_across_years(large_cell_size, nl_type, mask_type, year_indices, alpha, p):
    empirical_values = np.zeros((0,2))
    for year_index in year_indices:
        values = produce_empirical_pit_values_via_mask(year_index, large_cell_size, nl_type, p, mask_type, alpha)
        empirical_values = np.concatenate([empirical_values, values], axis = 0)
    return empirical_values

def qq_plot_uniform(data1, data2):

    fig, ax = plt.subplots()
    stats.probplot(data1, dist="uniform")

    #ax.plot(osm, osr, color = 'green')
    #ax.plot(osm, slope * np.array(osm) + intercept, '-')
    #(osm, osr), (slope, intercept, r) = stats.probplot(data2, dist="uniform")
    #ax.plot(osm, osr, color = 'blue')
    #ax.plot(osm, slope * np.array(osm) + intercept, '-', color = "blue")
    #stats.probplot(data, dist="uniform", plot=ax)

    #plt.title('QQ Plot with Scipy')
    plt.savefig("temp.png")

def sns_plot(data):
    sns.set(style='whitegrid')
    sns.qqplot(data, line='s')
    plt.title("QQ Plot using Seaborn")
    plt.show()

def sns_scipy_qqplot():


    large_cell_size = .3
    nl_type = "mean"
    alpha = None
    mask_type = "dense"
    p = .1
    year_indices = [0,4,9,14,19,24,29]

    lcs_mean_dense = np.load("empirical_pits/lcs_mean_dense.npy")
    ncs_mean_dense = np.load("empirical_pits/ncs_mean_dense.npy")

    mask_type = "sparse"
    p = .01
    lcs_mean_sparse = np.load("empirical_pits/lcs_mean_sparse.npy")
    ncs_mean_sparse = np.load("empirical_pits/ncs_mean_sparse.npy")

    nl_type = "global_mean"
    mask_type = "dense"
    p = .1

    lcs_global_mean_dense = np.load("empirical_pits/lcs_global_mean_dense.npy")
    ncs_global_mean_dense = np.load("empirical_pits/ncs_global_mean_dense.npy")

    nl_type = "global_mean"
    mask_type = "sparse"
    p = .01
    lcs_global_mean_sparse = np.load("empirical_pits/lcs_global_mean_sparse.npy")
    ncs_global_mean_sparse = np.load("empirical_pits/ncs_global_mean_sparse.npy")

    mask_type = "dense"
    p = .1
    alpha = 1.
    nl_type = "fixed"
    lcs_alpha_1_dense = np.load("empirical_pits/lcs_alpha_1_dense.npy")
    ncs_alpha_1_dense = np.load("empirical_pits/ncs_alpha_1_dense.npy")

    mask_type = "sparse"
    p = .01
    lcs_alpha_1_sparse = np.load("empirical_pits/lcs_alpha_1_sparse.npy")
    ncs_alpha_1_sparse = np.load("empirical_pits/ncs_alpha_1_sparse.npy")

    mask_type = "dense"
    p = .1
    alpha = 1.5
    nl_type = "fixed"
    lcs_alpha_1_5_dense = np.load("empirical_pits/lcs_alpha_1_5_dense.npy")
    ncs_alpha_1_5_dense = np.load("empirical_pits/ncs_alpha_1_5_dense.npy")

    mask_type = "sparse"
    p = .01
    lcs_alpha_1_5_sparse = np.load("empirical_pits/lcs_alpha_1_5_sparse.npy")
    ncs_alpha_1_5_sparse = np.load("empirical_pits/ncs_alpha_1_5_sparse.npy")

    alpha = 1.8
    mask_type = "dense"
    p = .1
    lcs_alpha_1_8_dense = np.load("empirical_pits/lcs_alpha_1_8_dense.npy")
    ncs_alpha_1_8_dense = np.load("empirical_pits/ncs_alpha_1_8_dense.npy")

    alpha = 1.8
    mask_type = "sparse"
    p = .01
    lcs_alpha_1_8_sparse = np.load("empirical_pits/lcs_alpha_1_8_sparse.npy")
    ncs_alpha_1_8_sparse = np.load("empirical_pits/ncs_alpha_1_8_sparse.npy")

    fig = plt.figure(figsize=(10,4))
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 nrows_ncols=(2, 5),  # creates 2x2 grid of Axes
                 axes_pad=0.1,  # pad between Axes in inch.
                 cbar_mode=None
                 )
    
    for i,ax in enumerate(grid):
        print(i)
        if((i==0)):
            n = ncs_mean_sparse.shape[0]
            m = lcs_mean_sparse.shape[0]
            ncs_mean_sparse = ncs_mean_sparse[:,1]
            lcs_mean_sparse = lcs_mean_sparse[:,1]
            sorted_data1 = np.sort(ncs_mean_sparse)
            sorted_data2 = np.sort(lcs_mean_sparse)
            theoretical_q1 = np.linspace(0, 1, n, endpoint=False) + 0.5 / n  # Avoid 0 and 1
            theoretical_q1 = np.sort(theoretical_q1)  # Just to be safe

            theoretical_q2 = np.linspace(0, 1, m, endpoint=False) + 0.5 / m  # Avoid 0 and 1
            theoretical_q2 = np.sort(theoretical_q2)

            sns.scatterplot(x=theoretical_q1, y=sorted_data1, label="NCS", color="orange", ax = ax, s = 2.5)
            sns.scatterplot(x=theoretical_q2, y=sorted_data2, label="LCS", color="purple", ax = ax, s = 2.5)

            # 45-degree reference line
            ax.plot([0, 1], [0, 1], color='black', linestyle='--', label="Uniform(0,1)")

            plt.xlabel("Theoretical Quantiles", fontsize = 20)
            plt.ylabel("Empirical Quantiles", fontsize = 20)
            #plt.title("Q-Q Plot Against Uniform[0,1] Distribution")
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='LCS',
                                markerfacecolor='purple', markersize=10), 
                                Line2D([0], [0], marker='o', color='w', label='NCS',
                                markerfacecolor='orange', markersize=10),
                                Line2D([0], [0], linestyle = 'dashed', color='k', label='Uniform(0,1)',
                                markersize=12)]
            ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="8")
            ax.set_xticks(ticks = [0.,.25,.5,.75,1.], labels = [0.,.25,.5,.75,1.])
            ax.set_title("Mean")
            ax.grid(True)

        if((i == 1)):
            print(i)
            n = ncs_alpha_1_sparse.shape[0]
            m = lcs_alpha_1_sparse.shape[0]
            sorted_data1 = np.sort(ncs_alpha_1_sparse[:,1])
            sorted_data2 = np.sort(lcs_alpha_1_sparse[:,1])
            theoretical_q1 = np.linspace(0, 1, n, endpoint=False) + 0.5 / n  # Avoid 0 and 1
            theoretical_q1 = np.sort(theoretical_q1)  # Just to be safe

            theoretical_q2 = np.linspace(0, 1, m, endpoint=False) + 0.5 / m  # Avoid 0 and 1
            theoretical_q2 = np.sort(theoretical_q2)

            sns.scatterplot(x=theoretical_q1, y=sorted_data1, label="NCS", color="orange", ax = ax, s = 2.5)
            sns.scatterplot(x=theoretical_q2, y=sorted_data2, label="LCS", color="purple", ax = ax, s = 2.5)

            # 45-degree reference line
            ax.plot([0, 1], [0, 1], color='black', linestyle='--', label="Uniform(0,1)")

            plt.xlabel("Theoretical Quantiles", fontsize = 20)
            plt.ylabel("Empirical Quantiles", fontsize = 20)
            #plt.title("Q-Q Plot Against Uniform[0,1] Distribution")
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='LCS',
                                markerfacecolor='purple', markersize=18), 
                                Line2D([0], [0], marker='o', color='w', label='NCS',
                                markerfacecolor='orange', markersize=18),
                                Line2D([0], [0], linestyle = 'dashed', color='k', label='Uniform(0,1)',
                                markersize=18)]
            #ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="15")
            ax.set_title("smooth = 1")
            ax.legend().set_visible(False)
            ax.set_xticks(ticks = [0.,.25,.5,.75,1.], labels = [0.,.25,.5,.75,1.])
            ax.grid(True)

        if((i == 2)):
            print(i)
            n = ncs_alpha_1_5_sparse.shape[0]
            m = lcs_alpha_1_5_sparse.shape[0]
            sorted_data1 = np.sort(ncs_alpha_1_5_sparse[:,1])
            sorted_data2 = np.sort(lcs_alpha_1_5_sparse[:,1])
            theoretical_q1 = np.linspace(0, 1, n, endpoint=False) + 0.5 / n  # Avoid 0 and 1
            theoretical_q1 = np.sort(theoretical_q1)  # Just to be safe

            theoretical_q2 = np.linspace(0, 1, m, endpoint=False) + 0.5 / m  # Avoid 0 and 1
            theoretical_q2 = np.sort(theoretical_q2)

            sns.scatterplot(x=theoretical_q1, y=sorted_data1, label="NCS", color="orange", ax = ax, s = 2.5)
            sns.scatterplot(x=theoretical_q2, y=sorted_data2, label="LCS", color="purple", ax = ax, s = 2.5)

            # 45-degree reference line
            ax.plot([0, 1], [0, 1], color='black', linestyle='--', label="Uniform(0,1)")

            plt.xlabel("Theoretical Quantiles", fontsize = 20)
            plt.ylabel("Empirical Quantiles", fontsize = 20)
            #plt.title("Q-Q Plot Against Uniform[0,1] Distribution")
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='LCS',
                                markerfacecolor='purple', markersize=18), 
                                Line2D([0], [0], marker='o', color='w', label='NCS',
                                markerfacecolor='orange', markersize=18),
                                Line2D([0], [0], linestyle = 'dashed', color='k', label='Uniform(0,1)',
                                markersize=18)]
            #ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="15")
            ax.set_title("smooth = 1.5")
            ax.legend().set_visible(False)
            ax.set_xticks(ticks = [0.,.25,.5,.75,1.], labels = [0.,.25,.5,.75,1.])
            ax.grid(True)

        if((i == 3)):

            n = ncs_alpha_1_8_sparse.shape[0]
            m = lcs_alpha_1_8_sparse.shape[0]
            sorted_data1 = np.sort(ncs_alpha_1_8_sparse[:,1])
            sorted_data2 = np.sort(lcs_alpha_1_8_sparse[:,1])
            theoretical_q1 = np.linspace(0, 1, n, endpoint=False) + 0.5 / n  # Avoid 0 and 1
            theoretical_q1 = np.sort(theoretical_q1)  # Just to be safe

            theoretical_q2 = np.linspace(0, 1, m, endpoint=False) + 0.5 / m  # Avoid 0 and 1
            theoretical_q2 = np.sort(theoretical_q2)

            sns.scatterplot(x=theoretical_q1, y=sorted_data1, label="NCS", color="orange", ax = ax, s = 2.5)
            sns.scatterplot(x=theoretical_q2, y=sorted_data2, label="LCS", color="purple", ax = ax, s = 2.5)

            # 45-degree reference line
            ax.plot([0, 1], [0, 1], color='black', linestyle='--', label="Uniform(0,1)")

            plt.xlabel("Theoretical Quantiles", fontsize = 20)
            plt.ylabel("Empirical Quantiles", fontsize = 20)
            #plt.title("Q-Q Plot Against Uniform[0,1] Distribution")
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='LCS',
                                markerfacecolor='purple', markersize=18), 
                                Line2D([0], [0], marker='o', color='w', label='NCS',
                                markerfacecolor='orange', markersize=18),
                                Line2D([0], [0], linestyle = 'dashed', color='k', label='Uniform(0,1)',
                                markersize=18)]
            #ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="15")
            ax.set_title("smooth = 1.8")
            ax.legend().set_visible(False)
            ax.set_xticks(ticks = [0.,.25,.5,.75,1.], labels = [0.,.25,.5,.75,1.])
            ax.grid(True)

        if((i == 4)):

            n = ncs_global_mean_sparse.shape[0]
            m = lcs_global_mean_sparse.shape[0]
            sorted_data1 = np.sort(ncs_global_mean_sparse[:,1])
            sorted_data2 = np.sort(lcs_global_mean_sparse[:,1])
            theoretical_q1 = np.linspace(0, 1, n, endpoint=False) + 0.5 / n  # Avoid 0 and 1
            theoretical_q1 = np.sort(theoretical_q1)  # Just to be safe

            theoretical_q2 = np.linspace(0, 1, m, endpoint=False) + 0.5 / m  # Avoid 0 and 1
            theoretical_q2 = np.sort(theoretical_q2)

            sns.scatterplot(x=theoretical_q1, y=sorted_data1, label="NCS", color="orange", ax = ax, s = 2.5)
            sns.scatterplot(x=theoretical_q2, y=sorted_data2, label="LCS", color="purple", ax = ax, s = 2.5)

            # 45-degree reference line
            ax.plot([0, 1], [0, 1], color='black', linestyle='--', label="Uniform(0,1)")

            plt.xlabel("Theoretical Quantiles", fontsize = 20)
            plt.ylabel("Empirical Quantiles", fontsize = 20)
            #plt.title("Q-Q Plot Against Uniform[0,1] Distribution")
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='LCS',
                                markerfacecolor='purple', markersize=18), 
                                Line2D([0], [0], marker='o', color='w', label='NCS',
                                markerfacecolor='orange', markersize=18),
                                Line2D([0], [0], linestyle = 'dashed', color='k', label='Uniform(0,1)',
                                markersize=18)]
            #ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="15")
            ax.legend().set_visible(False)
            ax.set_title("global mean")
            ax.legend().set_visible(False)
            ax.set_xticks(ticks = [0.,.25,.5,.75,1.], labels = [0.,.25,.5,.75,1.])
            ax.grid(True)


        if((i == 5)):

            n = ncs_mean_dense.shape[0]
            m = lcs_mean_dense.shape[0]
            sorted_data1 = np.sort(ncs_mean_dense[:,1])
            sorted_data2 = np.sort(lcs_mean_dense[:,1])
            theoretical_q1 = np.linspace(0, 1, n, endpoint=False) + 0.5 / n  # Avoid 0 and 1
            theoretical_q1 = np.sort(theoretical_q1)  # Just to be safe

            theoretical_q2 = np.linspace(0, 1, m, endpoint=False) + 0.5 / m  # Avoid 0 and 1
            theoretical_q2 = np.sort(theoretical_q2)

            sns.scatterplot(x=theoretical_q1, y=sorted_data1, label="NCS", color="orange", ax = ax, s = 2.5)
            sns.scatterplot(x=theoretical_q2, y=sorted_data2, label="LCS", color="purple", ax = ax, s = 2.5)

            # 45-degree reference line
            ax.plot([0, 1], [0, 1], color='black', linestyle='--', label="Uniform(0,1)")

            plt.xlabel("Theoretical Quantiles", fontsize = 20)
            plt.ylabel("Empirical Quantiles", fontsize = 20)
            #plt.title("Q-Q Plot Against Uniform[0,1] Distribution")
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='LCS',
                                markerfacecolor='purple', markersize=18), 
                                Line2D([0], [0], marker='o', color='w', label='NCS',
                                markerfacecolor='orange', markersize=18),
                                Line2D([0], [0], linestyle = 'dashed', color='k', label='Uniform(0,1)',
                                markersize=18)]
            #ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="15")
            ax.legend().set_visible(False)
            ax.set_xticks(ticks = [0.,.25,.5,.75,1.], labels = [0.,.25,.5,.75,1.])
            ax.grid(True)

        if((i == 6)):

            n = ncs_alpha_1_dense.shape[0]
            m = lcs_alpha_1_dense.shape[0]
            sorted_data1 = np.sort(ncs_alpha_1_dense[:,1])
            sorted_data2 = np.sort(lcs_alpha_1_dense[:,1])
            theoretical_q1 = np.linspace(0, 1, n, endpoint=False) + 0.5 / n  # Avoid 0 and 1
            theoretical_q1 = np.sort(theoretical_q1)  # Just to be safe

            theoretical_q2 = np.linspace(0, 1, m, endpoint=False) + 0.5 / m  # Avoid 0 and 1
            theoretical_q2 = np.sort(theoretical_q2)

            sns.scatterplot(x=theoretical_q1, y=sorted_data1, label="NCS", color="orange", ax = ax, s = 2.5)
            sns.scatterplot(x=theoretical_q2, y=sorted_data2, label="LCS", color="purple", ax = ax, s = 2.5)

            # 45-degree reference line
            ax.plot([0, 1], [0, 1], color='black', linestyle='--', label="Uniform(0,1)")

            plt.xlabel("Theoretical Quantiles", fontsize = 20)
            plt.ylabel("Empirical Quantiles", fontsize = 20)
            #plt.title("Q-Q Plot Against Uniform[0,1] Distribution")
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='LCS',
                                markerfacecolor='purple', markersize=18), 
                                Line2D([0], [0], marker='o', color='w', label='NCS',
                                markerfacecolor='orange', markersize=18),
                                Line2D([0], [0], linestyle = 'dashed', color='k', label='Uniform(0,1)',
                                markersize=18)]
            #ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="15")
            ax.legend().set_visible(False)
            ax.set_xticks(ticks = [0.,.25,.5,.75,1.], labels = [0.,.25,.5,.75,1.])
            ax.grid(True)

        if((i == 7)):

            n = ncs_alpha_1_5_dense.shape[0]
            m = lcs_alpha_1_5_dense.shape[0]
            sorted_data1 = np.sort(ncs_alpha_1_5_dense[:,1])
            sorted_data2 = np.sort(lcs_alpha_1_5_dense[:,1])
            theoretical_q1 = np.linspace(0, 1, n, endpoint=False) + 0.5 / n  # Avoid 0 and 1
            theoretical_q1 = np.sort(theoretical_q1)  # Just to be safe

            theoretical_q2 = np.linspace(0, 1, m, endpoint=False) + 0.5 / m  # Avoid 0 and 1
            theoretical_q2 = np.sort(theoretical_q2)

            sns.scatterplot(x=theoretical_q1, y=sorted_data1, label="NCS", color="orange", ax = ax, s = 2.5)
            sns.scatterplot(x=theoretical_q2, y=sorted_data2, label="LCS", color="purple", ax = ax, s = 2.5)

            # 45-degree reference line
            ax.plot([0, 1], [0, 1], color='black', linestyle='--', label="Uniform(0,1)")

            plt.xlabel("Theoretical Quantiles", fontsize = 20)
            plt.ylabel("Empirical Quantiles", fontsize = 20)
            #plt.title("Q-Q Plot Against Uniform[0,1] Distribution")
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='LCS',
                                markerfacecolor='purple', markersize=18), 
                                Line2D([0], [0], marker='o', color='w', label='NCS',
                                markerfacecolor='orange', markersize=18),
                                Line2D([0], [0], linestyle = 'dashed', color='k', label='Uniform(0,1)',
                                markersize=18)]
            #ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="15")
            ax.legend().set_visible(False)
            ax.set_xticks(ticks = [0.,.25,.5,.75,1.], labels = [0.,.25,.5,.75,1.])
            ax.grid(True)

        if((i == 8)):

            n = ncs_alpha_1_8_dense.shape[0]
            m = lcs_alpha_1_8_dense.shape[0]
            sorted_data1 = np.sort(ncs_alpha_1_8_dense[:,1])
            sorted_data2 = np.sort(lcs_alpha_1_8_dense[:,1])
            theoretical_q1 = np.linspace(0, 1, n, endpoint=False) + 0.5 / n  # Avoid 0 and 1
            theoretical_q1 = np.sort(theoretical_q1)  # Just to be safe

            theoretical_q2 = np.linspace(0, 1, m, endpoint=False) + 0.5 / m  # Avoid 0 and 1
            theoretical_q2 = np.sort(theoretical_q2)

            sns.scatterplot(x=theoretical_q1, y=sorted_data1, label="NCS", color="orange", ax = ax, s = 2.5)
            sns.scatterplot(x=theoretical_q2, y=sorted_data2, label="LCS", color="purple", ax = ax, s = 2.5)

            # 45-degree reference line
            ax.plot([0, 1], [0, 1], color='black', linestyle='--', label="Uniform(0,1)")

            plt.xlabel("Theoretical Quantiles", fontsize = 20)
            plt.ylabel("Empirical Quantiles", fontsize = 20)
            #plt.title("Q-Q Plot Against Uniform[0,1] Distribution")
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='LCS',
                                markerfacecolor='purple', markersize=18), 
                                Line2D([0], [0], marker='o', color='w', label='NCS',
                                markerfacecolor='orange', markersize=18),
                                Line2D([0], [0], linestyle = 'dashed', color='k', label='Uniform(0,1)',
                                markersize=18)]
            #ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="15")
            ax.legend().set_visible(False)
            ax.set_xticks(ticks = [0.,.25,.5,.75,1.], labels = [0.,.25,.5,.75,1.])
            ax.grid(True)

        if((i == 9)):

            n = ncs_global_mean_dense.shape[0]
            m = lcs_global_mean_dense.shape[0]
            sorted_data1 = np.sort(ncs_global_mean_dense[:,1])
            sorted_data2 = np.sort(lcs_global_mean_dense[:,1])
            theoretical_q1 = np.linspace(0, 1, n, endpoint=False) + 0.5 / n  # Avoid 0 and 1
            theoretical_q1 = np.sort(theoretical_q1)  # Just to be safe

            theoretical_q2 = np.linspace(0, 1, m, endpoint=False) + 0.5 / m  # Avoid 0 and 1
            theoretical_q2 = np.sort(theoretical_q2)

            sns.scatterplot(x=theoretical_q1, y=sorted_data1, label="NCS", color="orange", ax = ax, s = 2.5)
            sns.scatterplot(x=theoretical_q2, y=sorted_data2, label="LCS", color="purple", ax = ax, s = 2.5)

            # 45-degree reference line
            ax.plot([0, 1], [0, 1], color='black', linestyle='--', label="Uniform(0,1)")

            plt.xlabel("Theoretical Quantiles", fontsize = 20)
            plt.ylabel("Empirical Quantiles", fontsize = 20)
            #plt.title("Q-Q Plot Against Uniform[0,1] Distribution")
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='LCS',
                                markerfacecolor='purple', markersize=18), 
                                Line2D([0], [0], marker='o', color='w', label='NCS',
                                markerfacecolor='orange', markersize=18),
                                Line2D([0], [0], linestyle = 'dashed', color='k', label='Uniform(0,1)',
                                markersize=18)]
            ax.set_xticks(ticks = [0.,.25,.5,.75,1.], labels = [0.,.25,.5,.75,1.])
            #ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="15")
            ax.legend().set_visible(False)
            ax.grid(True)

    fig.text(x = .4, y = .02, s = "Theoretical Quantiles", fontsize = 13)
    fig.text(x = .07, y = .5, s = "Empirical Quantiles", fontsize = 13, rotation=90, ha='center', va='center')
    plt.savefig("figures/cv_empirical_quantiles.png")

large_cell_size = .3
nl_type = "mean"
alpha = None
year_index = 0
mask_type = "dense"
year_indices = [0,4,9,14,19,24,29]
p = .1
#lcs_empirical_values = produce_empirical_lcs_pit_values_across_years(large_cell_size, nl_type, mask_type, year_indices, alpha)
#ncs_empirical_values = produce_empirical_pit_values_across_years(large_cell_size, nl_type, mask_type, year_indices, alpha, p)

#qq_plot_uniform(lcs_empirical_values[:,1], ncs_empirical_values)


"""
x = np.load("empirical_pits/ncs_mean_sparse.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/ncs_mean_dense.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/lcs_mean_sparse.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/lcs_mean_dense.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))"""

print("global")

x = np.load("empirical_pits/ncs_global_mean_dense.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/ncs_global_mean_sparse.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/lcs_global_mean_dense.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/lcs_global_mean_sparse.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

"""
print("fixed 1.5")

x = np.load("empirical_pits/ncs_alpha_1_5_dense.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/ncs_alpha_1_5_sparse.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/lcs_alpha_1_5_dense.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/lcs_alpha_1_5_sparse.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))"""


"""
print("fixed 1.8")

x = np.load("empirical_pits/ncs_alpha_1_8_sparse.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/ncs_alpha_1_8_dense.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/lcs_alpha_1_8_sparse.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))

x = np.load("empirical_pits/lcs_alpha_1_8_dense.npy")
print(stats.kstest(x[:,1], stats.uniform.cdf))"""
