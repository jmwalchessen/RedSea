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




def decompose_temporal_trend_example():
    param = np.load(evaluate_nn_folder + "/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy")
    param_location = param[1000,:,:]
    df = pd.DataFrame(param_location, columns = ['range', 'smooth'])
    df['year'] = np.arange(1980,2011)
    df['month'] = np.ones(31)
    df['day'] = np.ones(31)
    df['date'] = pd.to_datetime(df[['year','month','day']])
    decomposition = seasonal_decompose(df['smooth'], model='additive', period=1)

    decomposition.plot()
    plt.suptitle('Decomposition', fontsize=14)
    plt.tight_layout()
    plt.show()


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

    n = 20
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    cell_size = .1
    residuals_type = "residuals2"
    mle_output = return_yearly_mle_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n, residuals_type)
    yearly_mle = mle_output[0]
    fig= plt.figure(figsize = (12,6))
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

    ax2 = fig.add_subplot(1,3,2)
    fig, ax2 = plt.subplots(nrows = 1, ncols = 1)

    for i in range(n):
        for j in range(n):
            ax2.plot(np.arange(1980,2011), yearly_mle[0,i,j,:])

    ax3 = fig.add_subplot(1,3,3)
    fig, ax3 = plt.subplots(nrows = 1, ncols = 1)

    for i in range(n):
        for j in range(n):
            ax2.plot(np.arange(1980,2011), yearly_mle[1,i,j,:])

    plt.savefig("fig.png")


visualize_location_and_multiple_time_series(1000)