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

    ax2 = fig.add_subplot(1,3,2)

    for i in range(0,n,4):
        for j in range(0,n,4):
            if(yearly_mle[0,i,j,0] == np.nan):
                pass
            else:
                ax2.plot(np.arange(1980,2011), yearly_mle[0,i,j,:])
    
    ax2.plot(np.arange(1980,2011), np.nanmean(yearly_mle[0,:,:,:], axis = (0,1)), color = 'black')
    ax2.set_title("range")

    ax3 = fig.add_subplot(1,3,3)

    for i in range(0,n,4):
        for j in range(0,n,4):
            ax3.plot(np.arange(1980,2011), yearly_mle[1,i,j,:])

    ax3.plot(np.arange(1980,2011), np.nanmean(yearly_mle[1,:,:,:], axis = (0,1)), color = 'black')
    ax3.set_title("smooth")
    plt.savefig(("temporal_trend/window_parameter_temporal_trend_location_" + str(location_index) + ".png"))



def visualize_mulitple_locations_and_time_series(location_indices, rep):

    n = 20
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    cell_size = .1
    residuals_type = "residuals2"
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
    ax1.scatter(np.asarray(center_longitudes)[location_indices],
                np.asarray(center_latitudes)[location_indices],
                color = "red", marker = "*", s = 100)
    #gl1 = ax1.gridlines(crs=proj, draw_labels=True,
                        #linewidth=2, color='gray', alpha=0.5)

    ax2 = fig.add_subplot(1,3,2)
    ax3 = fig.add_subplot(1,3,3)

    for location_index in location_indices:
        mle_output = return_yearly_mle_window_matrix(location_index, center_longitudes,
                                                     center_latitudes, cell_size, n, residuals_type)
        yearly_mle = mle_output[0]
        ax2.plot(np.arange(1980,2011), yearly_mle[0,9,9,:])
        ax3.plot(np.arange(1980,2011), yearly_mle[1,9,9,:])

    ax2.set_title("range")
    ax3.set_title("smooth")
    plt.savefig(("temporal_trend/multiple_locations_parameter_temporal_trend_location_" + str(rep) + ".png"))


def visualize_truncated_location_and_multiple_time_series(location_index, start_year, end_year):

    n = 20
    init_year = 1980
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    cell_size = .1
    residuals_type = "residuals2"
    mle_output = return_yearly_mle_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n, residuals_type)
    yearly_mle = mle_output[0]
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

    ax2 = fig.add_subplot(1,3,2)

    for i in range(0,n,4):
        for j in range(0,n,4):
            if(yearly_mle[0,i,j,0] == np.nan):
                pass
            else:
                ax2.plot(np.arange(start_year,end_year), yearly_mle[0,i,j,(start_year-init_year):(end_year-init_year)])
    
    ax2.plot(np.arange(start_year,end_year), np.nanmean(yearly_mle[0,:,:,(start_year-init_year):(end_year-init_year)], axis = (0,1)), color = 'black')
    ax2.set_xticks(ticks = [i for i in range(start_year,end_year)], labels = [i for i in range(start_year,end_year)])
    ax2.set_title("range")

    ax3 = fig.add_subplot(1,3,3)

    for i in range(0,n,4):
        for j in range(0,n,4):
            ax3.plot(np.arange(start_year,end_year), yearly_mle[1,i,j,(start_year-init_year):(end_year-init_year)])

    ax3.plot(np.arange(start_year,end_year), np.nanmean(yearly_mle[1,:,:,(start_year-init_year):(end_year-init_year)], axis = (0,1)), color = 'black')
    ax3.set_title("smooth")
    ax3.set_xticks(ticks = [i for i in range(start_year, end_year)], labels = [i for i in range(start_year,end_year)])
    plt.savefig(("temporal_trend/truncated_" + str(start_year) + "_" + str(end_year) + "_window_parameter_temporal_trend_location_" + str(location_index) + ".png"))


def visualize_profile_location_and_multiple_time_series(location_index, smooth):

    n = 20
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    cell_size = .1
    residuals_type = "residuals2"
    mle_output = return_yearly_profile_mle_window_matrix(smooth, location_index, center_longitudes, center_latitudes, cell_size, n, residuals_type)
    yearly_mle = mle_output[0]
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

    for i in range(0,n,4):
        for j in range(0,n,4):
            if(yearly_mle[i,j,0] == np.nan):
                pass
            else:
                ax2.plot(np.arange(1980,2011), yearly_mle[i,j,:])
    
    ax2.plot(np.arange(1980,2011), np.nanmean(yearly_mle, axis = (0,1)), color = 'black')
    ax2.set_title("range")

    plt.savefig(("temporal_trend/profile_" + str(smooth) + "_window_parameter_temporal_trend_location_" + str(location_index) + ".png"))


location_indices = (np.random.randint(0,4300,10)).tolist()
start_year = 1990
end_year = 2000
for location_index in location_indices:
    decompose_temporal_trend_example(location_index)