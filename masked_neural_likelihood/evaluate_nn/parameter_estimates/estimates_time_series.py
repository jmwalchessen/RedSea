import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from append_directories import *
import numpy as np
evaluate_nn_folder = append_directory(2)
import sys
sys.path.append(evaluate_nn_folder)
from process_red_sea_data import *
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from mpl_toolkits.axes_grid1 import ImageGrid




def decompose_temporal_trend_example(location_index):
    param = np.load(evaluate_nn_folder + "/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy")
    param_location = param[location_index,:,:]
    df = pd.DataFrame(param_location, columns = ['range', 'smooth'])
    df['year'] = np.arange(1980,2011)
    df['month'] = np.ones(31)
    df['day'] = np.ones(31)
    df['date'] = pd.to_datetime(df[['year','month','day']])
    decomposition = seasonal_decompose(df['smooth'], model='additive', period=2)
    fig, ax = plt.subplots()
    ax = decomposition.plot()
    plt.suptitle(('Decomposition Smooth location ' + str(location_index)), fontsize=14)
    plt.tight_layout()
    plt.savefig("decomposition_smooth_location_" + str(location_index) + ".png")
    #axes[1].set_title("smooth")
    decomposition = seasonal_decompose(df['range'], model='additive', period=2)
    fig, ax = plt.subplots()
    ax = decomposition.plot()
    plt.suptitle(('Decomposition Range location ' + str(location_index)), fontsize=14)
    #axes[0].set_title("range")
    plt.tight_layout()
    plt.savefig("decomposition_range_location_" + str(location_index) + ".png")


def visualize_nl_surfaces_across_years(location_index):

    nl_surfaces_file = (evaluate_nn_folder + "/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_calibrated_nl_surfaces_location_" + str(location_index) + ".npy")
    nl_surfaces = np.load(nl_surfaces_file)
    possible_ranges = [round(.05*i,2) for i in range(1, 41)]
    possible_smooths = [round(.05*i,2) for i in range(1, 41)]
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, 2, 40)
    X, Y = np.meshgrid(x, y)
    fig = plt.figure(figsize=(10,6))
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 nrows_ncols=(6, 5),  # creates 2x2 grid of Axes
                 axes_pad=0.1,  # pad between Axes in inch.
                 cbar_mode="single"
                 )
    for year_index, ax in enumerate(grid):
        Z = np.log(nl_surfaces[year_index,:,:])
        Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
        max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
        max_range = possible_ranges[max_indices[0]]
        max_smooth = possible_smooths[max_indices[1]]
        ax.contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 2000)
        ax.scatter(max_smooth, max_range, s = 150, marker = "o", c= "red")
        ax.set_title(str(year_index+1980))

    plt.savefig(("time_series/nl_surfaces_time_series_location_" + str(location_index) + ".png"))


def visualize_multiple_time_series(location_index):

    cell_size = .1
    n = 20
    residuals_type = "residuals2"
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    mle_output = return_yearly_mle_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n, residuals_type)
    yearly_mle = mle_output[0]
    fig, ax = plt.subplots(nrows = 1, ncols = 1)

    for i in range(n):
        for j in range(n):
            ax.plot(np.arange(1980,2011), yearly_mle[0,i,j,:])

    plt.show()

def visualize_location_and_multiple_time_series(location_index):

    n = 5
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    cell_size = .1
    residuals_type = "residuals2"
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    yearly_mles = np.load((evaluate_nn_folder + "/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy"))
    location_indices = (window_matrix[:,:,2].reshape((n**2)))
    location_indices = (location_indices[location_indices != -1]).astype(int)
    window_mles = yearly_mles[location_indices,:,:]
    fig= plt.figure(figsize = (18,6))
    proj = ccrs.PlateCarree()
    ax1 = fig.add_subplot(1,3,1,projection = proj)
    ax1.set_extent([30,45,10,33], crs=proj)
    ax1.add_feature(cartopy.feature.BORDERS)
    ax1.add_feature(cfeature.LAKES,  alpha=0.5)
    ax1.add_feature(cfeature.LAND)
    ax1.add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax1.add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax1.gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    gl1.right_labels = False
    gl1.top_labels = False
    ax1.scatter(center_longitudes[location_index], center_latitudes[location_index],
                color = "red", marker = "*", s = 100)
    #gl1 = ax1.gridlines(crs=proj, draw_labels=True,
                        #linewidth=2, color='gray', alpha=0.5)
    print(window_mles.shape)
    ax2 = fig.add_subplot(1,3,2)

    for i in range(0,window_mles.shape[0],3):
        ax2.plot(np.arange(1980,2011), window_mles[i,:,0])
    
    ax2.set_ylim(0,2)
    ax2.plot(np.arange(1980,2011), np.nanmean(window_mles[:,:,0], axis = (0)), color = 'black')
    ax2.set_title("range")

    ax3 = fig.add_subplot(1,3,3)

    for i in range(0,window_mles.shape[0],3):
        ax3.plot(np.arange(1980,2011), window_mles[i,:,1])
    
    ax3.set_ylim(0,2)

    ax3.plot(np.arange(1980,2011), np.nanmean(window_mles[:,:,1], axis = (0)), color = 'black')
    ax3.set_title("smooth")
    plt.savefig(("time_series/window_parameter_time_series_5_by_5_location_" + str(location_index) + ".png"))



def visualize_profile_location_and_multiple_time_series(location_index, smooth):

    n = 5
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    cell_size = .1
    residuals_type = "residuals2"
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    yearly_mles = np.load((evaluate_nn_folder + "/data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_" + str(smooth) + ".npy"))
    location_indices = (window_matrix[:,:,2].reshape((n**2)))
    location_indices = (location_indices[location_indices != -1]).astype(int)
    window_mles = yearly_mles[location_indices,:]
    print(window_mles.shape)
    fig= plt.figure(figsize = (12,6))
    proj = ccrs.PlateCarree()
    ax1 = fig.add_subplot(1,2,1,projection = proj)
    ax1.set_extent([30,45,10,33], crs=proj)
    ax1.add_feature(cartopy.feature.BORDERS)
    ax1.add_feature(cfeature.LAKES,  alpha=0.5)
    ax1.add_feature(cfeature.LAND)
    ax1.add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax1.add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax1.gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    gl1.right_labels = False
    gl1.top_labels = False
    ax1.scatter(center_longitudes[location_index], center_latitudes[location_index],
                color = "red", marker = "*", s = 100)
    #gl1 = ax1.gridlines(crs=proj, draw_labels=True,
                        #linewidth=2, color='gray', alpha=0.5)

    ax2 = fig.add_subplot(1,2,2)

    for i in range(0,window_mles.shape[0],3):
        ax2.plot(np.arange(1980,2011), window_mles[i,:])
    
    ax2.plot(np.arange(1980,2011), np.nanmean(window_mles, axis = (0)), color = 'black')
    ax2.set_ylim(0,2)
    ax2.set_title("range")

    plt.savefig(("time_series/profile_" + str(smooth) + "_window_parameter_temporal_trend_location_" + str(location_index) + ".png"))


location_indices = (np.random.randint(0,4300,10)).tolist()
start_year = 1990
end_year = 2000
for location_index in location_indices:
    visualize_location_and_multiple_time_series(location_index)
    visualize_profile_location_and_multiple_time_series(location_index, 1.5)
    visualize_profile_location_and_multiple_time_series(location_index, 1.8)
    visualize_profile_location_and_multiple_time_series(location_index, 1.)