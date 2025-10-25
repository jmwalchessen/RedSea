import numpy as np
from append_directories import *
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import sys
evaluate_folder = append_directory(2)
sys.path.append(evaluate_folder)
from process_red_sea_data import *
from mpl_toolkits.axes_grid1 import ImageGrid
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import sklearn


def visualize_range_and_smooth_across_years():

    nloc = 4379
    RS_main_folder = append_directory(3)
    one_longs = np.load(("center_longitudes.npy"))
    one_lats = np.load(("center_latitudes.npy"))
    range_slopes = np.load("range_log_linear_regression_slopes.npy")
    smooth_slopes = np.load("smooth_log_linear_regression_slopes.npy")
    range_intercepts = np.load("range_log_linear_regression_intercept.npy")
    smooth_intercepts = np.load("smooth_log_linear_regression_intercept.npy")
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(ncols = 2, nrows = 2, figsize=(10, 6),
                        subplot_kw={'projection': proj})
    ax[0,0].set_extent([30,45,10,33], crs=proj)
    ax[0,0].add_feature(cartopy.feature.BORDERS)
    ax[0,0].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,0].add_feature(cfeature.LAND)
    ax[0,0].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,0].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,0].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[0,0].scatter(one_longs, one_lats, c = range_slopes.reshape((nloc)), vmin = -.25, vmax = .25, cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2000')
    cbar = plt.colorbar(im, ax=ax[0,0], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    ax[1,0].set_extent([30,45,10,33], crs=proj)
    ax[1,0].add_feature(cartopy.feature.BORDERS)
    ax[1,0].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,0].add_feature(cfeature.LAND)
    ax[1,0].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,0].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,0].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[1,0].scatter(one_longs, one_lats, c = range_intercepts.reshape((nloc)), vmin = -.25, vmax = .25, cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2000')
    cbar = plt.colorbar(im, ax=ax[1,0], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    ax[0,1].set_extent([30,45,10,33], crs=proj)
    ax[0,1].add_feature(cartopy.feature.BORDERS)
    ax[0,1].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,1].add_feature(cfeature.LAND)
    ax[0,1].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,1].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,1].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[0,1].scatter(one_longs, one_lats, c = smooth_slopes.reshape((nloc)), vmin = -1., vmax = 1., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[0,1], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    ax[1,1].set_extent([30,45,10,33], crs=proj)
    ax[1,1].add_feature(cartopy.feature.BORDERS)
    ax[1,1].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,1].add_feature(cfeature.LAND)
    ax[1,1].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,1].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,1].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[1,1].scatter(one_longs, one_lats, c = smooth_intercepts.reshape((nloc)), vmin = -1., vmax = 1., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[1,1], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False


    fig.text(0.18, 0.95, "range", va='center',  fontsize=15)
    fig.text(0.75, 0.95, "smooth", va='center',  fontsize=15)
    plt.savefig("range_and_smooth_maps.png")


def visualize_log_linear_regression(location_index):

    log_smooth_intercepts = np.load("smooth_log_linear_regression_intercept.npy")
    log_smooth_slopes = np.load("smooth_log_linear_regression_slopes.npy")
    log_range_intercepts = np.load("range_log_linear_regression_intercept.npy")
    log_range_slopes = np.load("range_log_linear_regression_slopes.npy")
    center_longitudes = np.load("center_longitudes.npy")
    center_latitudes = np.load("center_latitudes.npy")
    cell_size = .1
    n = 20
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    window_indices = window_matrix[:,:,2]
    window_indices = window_indices.reshape(n**2)
    window_indices = (window_indices[window_indices > 0]).astype(int)
    print(window_indices)
    param_ests = np.load((evaluate_folder + "/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy"))
    range_estimates = (param_ests[location_index,:,0]).reshape((31))
    smooth_estimates = (param_ests[location_index,:,1]).reshape((31))
    rep_years = np.tile([i for i in range(31)], reps = window_indices.shape[0])
    print(rep_years)
    linmodel = sklearn.linear_model.LinearRegression().fit(rep_years.reshape((31*window_indices.shape[0],1)),param_ests[window_indices,:,0].reshape(((31*window_indices.shape[0],1))))
    print(linmodel.coef_)
    years = np.array([i for i in range(1,32)])
    print(years.shape)
    print(range_estimates.shape)
    fig, ax = plt.subplots()
    ax.plot(years, np.log(range_estimates), c = 'red')
    ax.plot(years, (years*log_range_slopes[location_index] + log_range_intercepts[location_index]))
    print(log_range_intercepts[location_index])
    print(log_range_slopes[location_index])
    plt.savefig(("log_linear_range_regression_" + str(location_index) + ".png"))




visualize_range_and_smooth_across_years()
visualize_log_linear_regression(2000)