import numpy as np
from append_directories import *
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from process_red_sea_data import *
from mpl_toolkits.axes_grid1 import ImageGrid
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature



def visualize_location_image_and_calibrated_vs_uncalibrated_nl_field(location_index, year_index, image, mask, n, range_extent, range_number,
                                          center_longitudes, center_latitudes):

    image = image.reshape((n,n))
    fig= plt.figure(figsize = (12,3))
    #grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 #nrows_ncols=(2, 4),  # creates 2x2 grid of Axes
                 #axes_pad=0.1,  # pad between Axes in inch.
                 #cbar_mode=None
                 #)
    proj = ccrs.PlateCarree()
    ax1 = fig.add_subplot(1,4,1,projection = proj)
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, range_extent, range_number)
    X, Y = np.meshgrid(x, y)
    possible_ranges = [round(.05*i,2) for i in range(1, 41)]
    possible_smooths = [round(.05*i,2) for i in range(1, 41)]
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

    ax2 = fig.add_subplot(1, 4, 2)
    ax2.imshow(np.fliplr(np.log(image)),vmin = -2, vmax = 6)
    ax2.set_xticks(ticks = [0,4,9,14,19], labels = [0.,.5,1.,1.5,2.], fontsize = 15)
    ax2.set_yticks(ticks = [0,4,9,14,19], labels = [2.,1.5,1.,.5,0.], fontsize = 15)
    nl_surfaces = np.load("data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_surfaces_location_" + str(location_index) + ".npy")
    calibrated_nl_surfaces = np.load("data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_calibrated_nl_surfaces_location_" + str(location_index) + ".npy")
    ax3 = fig.add_subplot(1, 4, 3)
    Z = np.log(nl_surfaces[year_index,:,:])
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
    max_range = possible_ranges[max_indices[0]]
    max_smooth = possible_smooths[max_indices[1]]
    ax3.contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    #ax[0,1].set_xlabel("smooth", fontsize = 12)
    #ax3.set_ylabel("range", fontsize = 15)
    ax3.scatter(max_smooth, max_range, s = 150, marker = "o", c= "red")
    ax3.set_xlim(0.05,2)
    ax3.set_ylim(0.05,2)
    print(Z)
    ax3.set_xticks(ticks = [0.05,2.], labels = np.array([0,2]), fontsize = 15)
    ax3.set_yticks(ticks = [0.05,2.], labels = np.array([0,2]), fontsize = 15)
    legend_elements = [Line2D([0], [0], marker='o', color='w', label='Estimate',
                    markerfacecolor='red', markersize=12)]
    ax3.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="10")

    ax4 = fig.add_subplot(1, 4, 4)
    Z = np.log(calibrated_nl_surfaces[year_index,:,:])
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
    print(np.max(Z))
    print(Z[max_indices[0],max_indices[1]])
    print(Z[max_indices[1],max_indices[0]])
    max_range = possible_ranges[max_indices[0]]
    max_smooth = possible_smooths[max_indices[1]]
    ax4.contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    #ax[0,1].set_xlabel("smooth", fontsize = 12)
    #ax4.set_ylabel("range", fontsize = 15)
    ax4.scatter(max_smooth, max_range, s = 150, marker = "o", c= "red")
    ax4.set_xlim(0.05,2)
    ax4.set_ylim(0.05,2)
    print(Z.shape)
    ax4.set_xticks(ticks = [0.05,2.], labels = np.array([0,2]), fontsize = 15)
    ax4.set_yticks(ticks = [0.05,2.], labels = np.array([0,2]), fontsize = 15)
    legend_elements = [Line2D([0], [0], marker='o', color='w', label='Estimate',
                    markerfacecolor='red', markersize=12)]
    ax4.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="10")

    fig.text(0.71, 0.47, "range", va='center', rotation='vertical', fontsize=15)
    fig.text(0.51, 0.47, "range", va='center', rotation='vertical', fontsize=15)
    fig.text(0.59, 0.06, "smooth", va='center', fontsize=15)
    fig.text(0.79, 0.06, "smooth", va='center', fontsize=15)
    fig.text(0.74, 0.92, "Neural (Calibrated)", va='center', fontsize=15)
    fig.text(0.53, 0.92, "Neural (Uncalibrated)", va='center', fontsize=15)
    fig.subplots_adjust(wspace=0.25)

    #plt.tight_layout()
    plt.savefig("paper_figures/RS_calibrated_vs_not_location_" + str(location_index) +
    "_longitude_" + str(center_longitudes[location_index]) + "_latitude_" + str(center_latitudes[location_index])
    + "_year_" + str(year_index) + ".png")
    plt.clf()


def visualize_location_image(location_index, year_index, image, n,
                                          center_longitudes, center_latitudes):

    image = image.reshape((n,n))
    fig= plt.figure(figsize = (10,5))
    #grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 #nrows_ncols=(2, 4),  # creates 2x2 grid of Axes
                 #axes_pad=0.1,  # pad between Axes in inch.
                 #cbar_mode=None
                 #)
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

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(np.log(np.flipud(image)),vmin = -2, vmax = 6)
    ax2.set_xticks(ticks = [0,4,9,14,19], labels = [0.,.5,1.,1.5,2.], fontsize = 15)
    ax2.set_yticks(ticks = [0,4,9,14,19], labels = [2.,1.5,1.,.5,0.], fontsize = 15)

    #fig.text(0.71, 0.47, "range", va='center', rotation='vertical', fontsize=15)
    #fig.text(0.51, 0.47, "range", va='center', rotation='vertical', fontsize=15)
    #fig.text(0.59, 0.06, "smooth", va='center', fontsize=15)
    #fig.text(0.79, 0.06, "smooth", va='center', fontsize=15)
    #fig.text(0.74, 0.92, "Neural (Calibrated)", va='center', fontsize=15)
    #fig.text(0.53, 0.92, "Neural (Uncalibrated)", va='center', fontsize=15)
    fig.subplots_adjust(wspace=0.25)

    #plt.tight_layout()
    plt.savefig("paper_figures/mask_map" + str(location_index) +
    "_longitude_" + str(center_longitudes[location_index]) + "_latitude_" + str(center_latitudes[location_index])
    + "_year_" + str(year_index) + ".png")
    plt.clf()


def visualize_red_sea_annual_maxima(year_index, image, n,
                                          center_longitudes, center_latitudes):

    #image = image.reshape((n,n))
    fig= plt.figure(figsize = (10,5))
    #grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 #nrows_ncols=(2, 4),  # creates 2x2 grid of Axes
                 #axes_pad=0.1,  # pad between Axes in inch.
                 #cbar_mode=None
                 #)
    proj = ccrs.PlateCarree()
    ax1 = fig.add_subplot(1,1,1,projection = proj)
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
    ax1.scatter(center_longitudes, center_latitudes,
                c = np.log(image))
    #gl1 = ax1.gridlines(crs=proj, draw_labels=True,
                        #linewidth=2, color='gray', alpha=0.5)

    #plt.tight_layout()
    plt.savefig("paper_figures/red_sea_annual_maxima_year_" + str(year_index) + ".png")
    plt.clf()


def visualize_partial_red_sea_annual_maxima(year_index, image, global_mask,
                                          center_longitudes, center_latitudes):

    #image = image.reshape((n,n))
    fig= plt.figure(figsize = (10,5))
    #grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 #nrows_ncols=(2, 4),  # creates 2x2 grid of Axes
                 #axes_pad=0.1,  # pad between Axes in inch.
                 #cbar_mode=None
                 #)
    proj = ccrs.PlateCarree()
    ax1 = fig.add_subplot(1,1,1,projection = proj)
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
    ax1.scatter(center_longitudes, center_latitudes,
                c = np.log(image), s = 2, alpha = global_mask)
    #gl1 = ax1.gridlines(crs=proj, draw_labels=True,
                        #linewidth=2, color='gray', alpha=0.5)

    #plt.tight_layout()
    plt.savefig("paper_figures/partial_red_sea_annual_maxima_year_" + str(year_index) + ".png")
    plt.clf()


def visualize_fully_observed_field(year_index, image, n,
                                          center_longitudes, center_latitudes):
    
    fig= plt.figure(figsize = (10,5))
    #grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 #nrows_ncols=(2, 4),  # creates 2x2 grid of Axes
                 #axes_pad=0.1,  # pad between Axes in inch.
                 #cbar_mode=None
                 #)
    proj = ccrs.PlateCarree()
    ax1 = fig.add_subplot(1,1,1,projection = proj)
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
    ax1.scatter(center_longitudes, center_latitudes,
                c = np.log(image))
    #gl1 = ax1.gridlines(crs=proj, draw_labels=True,
                        #linewidth=2, color='gray', alpha=0.5)

    #plt.tight_layout()
    plt.savefig("paper_figures/red_sea_annual_maxima_year_" + str(year_index) + ".png")
    plt.clf()


def visualize_range_and_smooth_across_years():

    nloc = 4379
    RS_main_folder = append_directory(3)
    one_longs = np.load((RS_main_folder + "/ncs/RedSea/data/center_longitudes.npy"))
    one_lats = np.load((RS_main_folder + "/ncs/RedSea/data/center_latitudes.npy"))
    nl_parameters = np.load("data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy")
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(ncols = 4, nrows = 2, figsize=(10, 6),
                        subplot_kw={'projection': proj})
    ax[0,0].set_extent([30,45,10,33], crs=proj)
    ax[0,0].add_feature(cartopy.feature.BORDERS)
    ax[0,0].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,0].add_feature(cfeature.LAND)
    ax[0,0].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,0].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,0].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    year_index = 0
    im = ax[0,0].scatter(one_longs, one_lats, c = nl_parameters[:,year_index,0].reshape((nloc)), cmap = "viridis", marker='s', s=1,
               transform=proj, label='1990', vmin = 0., vmax = 1.)
    cbar = plt.colorbar(im, ax=ax[0,0], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.right_labels = False


    year_index = 13
    ax[0,1].set_extent([30,45,10,33], crs=proj)
    ax[0,1].add_feature(cartopy.feature.BORDERS)
    ax[0,1].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,1].add_feature(cfeature.LAND)
    ax[0,1].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,1].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,1].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[0,1].scatter(one_longs, one_lats, c = nl_parameters[:,year_index,0].reshape((nloc)), vmin = 0., vmax = 1., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2000')
    cbar = plt.colorbar(im, ax=ax[0,1], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    year_index = 23
    ax[0,2].set_extent([30,45,10,33], crs=proj)
    ax[0,2].add_feature(cartopy.feature.BORDERS)
    ax[0,2].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,2].add_feature(cfeature.LAND)
    ax[0,2].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,2].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,2].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[0,2].scatter(one_longs, one_lats, c = nl_parameters[:,year_index,0].reshape((nloc)), vmin = 0., vmax = 1., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[0,2], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    ax[0,3].set_extent([30,45,10,33], crs=proj)
    ax[0,3].add_feature(cartopy.feature.BORDERS)
    ax[0,3].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,3].add_feature(cfeature.LAND)
    ax[0,3].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,3].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,3].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    mean_nl_ranges = np.mean(nl_parameters[:,:,0], axis = 1)
    im = ax[0,3].scatter(one_longs, one_lats, c = mean_nl_ranges.reshape((nloc)), vmin = 0., vmax = 1., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[0,3], orientation='vertical', shrink=0.7)  
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    year_index = 0
    ax[1,0].set_extent([30,45,10,33], crs=proj)
    ax[1,0].add_feature(cartopy.feature.BORDERS)
    ax[1,0].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,0].add_feature(cfeature.LAND)
    ax[1,0].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,0].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,0].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[1,0].scatter(one_longs, one_lats, c = nl_parameters[:,year_index,1].reshape((nloc)), vmin = 1.5, vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='1990')
    cbar = plt.colorbar(im, ax=ax[1,0], orientation='vertical', shrink=0.7)
    gl1.top_labels = False
    gl1.right_labels = False
    #gl1.left_labels = False


    year_index = 13
    ax[1,1].set_extent([30,45,10,33], crs=proj)
    ax[1,1].add_feature(cartopy.feature.BORDERS)
    ax[1,1].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,1].add_feature(cfeature.LAND)
    ax[1,1].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,1].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,1].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[1,1].scatter(one_longs, one_lats, c = nl_parameters[:,year_index,1].reshape((nloc)), vmin = 1.5, vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2000')
    cbar = plt.colorbar(im, ax=ax[1,1], orientation='vertical', shrink=0.7)
    gl1.top_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    year_index = 23
    ax[1,2].set_extent([30,45,10,33], crs=proj)
    ax[1,2].add_feature(cartopy.feature.BORDERS)
    ax[1,2].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,2].add_feature(cfeature.LAND)
    ax[1,2].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,2].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,2].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[1,2].scatter(one_longs, one_lats, c = nl_parameters[:,year_index,1].reshape((nloc)), vmin = 1.5, vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[1,2], orientation='vertical', shrink=0.7)
    gl1.top_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    ax[1,3].set_extent([30,45,10,33], crs=proj)
    ax[1,3].add_feature(cartopy.feature.BORDERS)
    ax[1,3].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,3].add_feature(cfeature.LAND)
    ax[1,3].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,3].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,3].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    gl1.top_labels = False
    gl1.left_labels = False
    gl1.right_labels = False
    mean_nl_smooth = np.mean(nl_parameters[:,:,1], axis = 1)
    im = ax[1,3].scatter(one_longs, one_lats, c = mean_nl_smooth.reshape((nloc)), vmin = 1.5, vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='Mean')
    cbar = plt.colorbar(im, ax=ax[1,3], orientation='vertical', shrink=0.7)
    fig.subplots_adjust(wspace=0.02)
    fig.text(0.18, 0.95, "1990", va='center',  fontsize=15)
    fig.text(0.38, 0.95, "2000", va='center', fontsize=15)
    fig.text(0.57, 0.95, "2010", va='center', fontsize=15)
    fig.text(0.77, 0.95, "Mean", va='center', fontsize=15)
    fig.text(0.18, 0.5, "range", va='center',  fontsize=15)
    fig.text(0.37, 0.5, "range", va='center', fontsize=15)
    fig.text(0.57, 0.5, "range", va='center', fontsize=15)
    fig.text(0.77, 0.5, "range", va='center', fontsize=15)
    fig.text(0.17, 0.05, "smooth", va='center',  fontsize=15)
    fig.text(0.37, 0.05, "smooth", va='center', fontsize=15)
    fig.text(0.57, 0.05, "smooth", va='center', fontsize=15)
    fig.text(0.77, 0.05, "smooth", va='center', fontsize=15)

    plt.savefig("paper_figures/neural_range_and_smooth_maps.png")


def visualize_location_image_and_fixed_nl_field(location_index, year_index, image, mask, n, range_extent, range_number,
                                          center_longitudes, center_latitudes):

    image = image.reshape((n,n))
    fig= plt.figure(figsize = (9,3))
    #grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 #nrows_ncols=(2, 4),  # creates 2x2 grid of Axes
                 #axes_pad=0.1,  # pad between Axes in inch.
                 #cbar_mode=None
                 #)
    proj = ccrs.PlateCarree()
    ax1 = fig.add_subplot(1,3,1,projection = proj)
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, range_extent, range_number)
    X, Y = np.meshgrid(x, y)
    possible_ranges = [round(.05*i,2) for i in range(1, 41)]
    possible_smooths = [round(.05*i,2) for i in range(1, 41)]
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

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.imshow(np.log(np.fliplr(image)),vmin = -2, vmax = 6)
    ax2.set_xticks(ticks = [0,4,9,14,19], labels = [0.,.5,1.,1.5,2.], fontsize = 15)
    ax2.set_yticks(ticks = [0,4,9,14,19], labels = [2.,1.5,1.,.5,0.], fontsize = 15)


    nl_surfaces = np.load("data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_surfaces_location_" + str(location_index) + ".npy")
    calibrated_nl_surfaces = np.load("data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_calibrated_nl_surfaces_location_" + str(location_index) + ".npy")
    fixed_1_nl_ranges = np.load("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.0.npy")
    fixed_1_5_nl_ranges = np.load("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.5.npy")
    fixed_1_8_nl_ranges = np.load("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.8.npy")
    print(fixed_1_5_nl_ranges.shape)
    ax3 = fig.add_subplot(1, 3, 3)
    Z = np.log(calibrated_nl_surfaces[year_index,:,:])
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
    max_range = possible_ranges[max_indices[0]]
    max_smooth = possible_smooths[max_indices[1]]
    fixed_1_nl = Z[:,19]
    fixed_1_5_nl = Z[:,29]
    fixed_1_8_nl = Z[:,35]
    max_1_range = possible_ranges[int((np.unravel_index(np.argmax(fixed_1_nl, axis=None), 40))[0])]
    print(max_1_range)
    max_1_5_range = possible_ranges[int((np.unravel_index(np.argmax(fixed_1_5_nl, axis=None), 40))[0])]
    print(max_1_5_range)
    max_1_8_range = possible_ranges[int((np.unravel_index(np.argmax(fixed_1_8_nl, axis=None), 40))[0])]
    print(max_1_8_range)
    ax3.contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    #ax[0,1].set_xlabel("smooth", fontsize = 12)
    #ax3.set_ylabel("range", fontsize = 15)
    plt.axvline(x = 1., color = "yellow", linestyle = "dashed")
    plt.axvline(x = 1.5, color = "green", linestyle = "dashed")
    plt.axvline(x = 1.8, color = "blue", linestyle = "dashed")
    ax3.scatter(max_smooth, max_range, s = 150, marker = "o", c= "red")
    ax3.scatter(1., max_1_range, s = 150, marker = "o", c= "yellow")
    ax3.scatter(1.5, max_1_5_range, s = 150, marker = "o", c= "green")
    ax3.scatter(1.8, max_1_8_range, s = 150, marker = "o", c= "blue")
    ax3.scatter(max_smooth, max_range, s = 150, marker = "o", c= "red")
    ax3.set_xlim(0.05,2)
    ax3.set_ylim(0.05,2)
    ax3.set_xticks(ticks = [1.,1.5,1.8], labels = np.array([1.,1.5,1.8]), fontsize = 13)
    ax3.set_yticks(ticks = [0.05,2.], labels = np.array([0,2]), fontsize = 13)
    legend_elements = [Line2D([0], [0], marker='o', color='w', label=' Overall MLE',
                    markerfacecolor='red', markersize=10)]
    ax3.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="10")


    fig.text(0.65, 0.47, "range", va='center', rotation='vertical', fontsize=15)
    fig.text(0.68, 0.92, "Neural (Calibrated)", va='center', fontsize=15)
    fig.text(0.68, 0.05, "smooth", va='center', fontsize=15)
    fig.subplots_adjust(wspace=0.25)
    #plt.tight_layout()
    plt.savefig("paper_figures/RS_fixed_nl_surface_location_" + str(location_index) +
    "_longitude_" + str(center_longitudes[location_index]) + "_latitude_" + str(center_latitudes[location_index])
    + "_year_" + str(year_index) + ".png")
    plt.clf()


def visualize_fixed_range_and_smooth_across_years():

    nloc = 4379
    RS_main_folder = append_directory(3)
    one_longs = np.load((RS_main_folder + "/ncs/RedSea/data/center_longitudes.npy"))
    one_lats = np.load((RS_main_folder + "/ncs/RedSea/data/center_latitudes.npy"))
    nl_parameters = np.load("data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy")
    fixed_1_nl_parameters = np.load("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.0.npy")
    fixed_1_nl_difference = np.load("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_difference_fixed_smooth_1.0.npy")
    fixed_1_5_nl_parameters = np.load("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.5.npy")
    fixed_1_5_nl_difference = np.load("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_difference_fixed_smooth_1.5.npy")
    fixed_1_8_nl_parameters = np.load("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.8.npy")
    fixed_1_8_nl_difference = np.load("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_difference_fixed_smooth_1.8.npy")
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(ncols = 4, nrows = 2, figsize=(10, 6),
                        subplot_kw={'projection': proj})
    ax[0,0].set_extent([30,45,10,33], crs=proj)
    ax[0,0].add_feature(cartopy.feature.BORDERS)
    ax[0,0].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,0].add_feature(cfeature.LAND)
    ax[0,0].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,0].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,0].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    year_index = 0
    im = ax[0,0].scatter(one_longs, one_lats, c = (np.mean(fixed_1_nl_parameters, axis = 1)).reshape((nloc)), cmap = "viridis", marker='s', s=1,
               transform=proj, label='1990', vmin = 0., vmax = 2.)
    cbar = plt.colorbar(im, ax=ax[0,0], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.right_labels = False


    ax[0,1].set_extent([30,45,10,33], crs=proj)
    ax[0,1].add_feature(cartopy.feature.BORDERS)
    ax[0,1].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,1].add_feature(cfeature.LAND)
    ax[0,1].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,1].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,1].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[0,1].scatter(one_longs, one_lats, c = (np.mean(fixed_1_5_nl_parameters, axis = 1)).reshape((nloc)), vmin = 0., vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2000')
    cbar = plt.colorbar(im, ax=ax[0,1], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    ax[0,2].set_extent([30,45,10,33], crs=proj)
    ax[0,2].add_feature(cartopy.feature.BORDERS)
    ax[0,2].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,2].add_feature(cfeature.LAND)
    ax[0,2].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,2].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,2].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[0,2].scatter(one_longs, one_lats, c = (np.mean(fixed_1_8_nl_parameters, axis = 1)).reshape((nloc)), vmin = 0., vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[0,2], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    ax[0,3].set_extent([30,45,10,33], crs=proj)
    ax[0,3].add_feature(cartopy.feature.BORDERS)
    ax[0,3].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,3].add_feature(cfeature.LAND)
    ax[0,3].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,3].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,3].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    mean_nl_ranges = np.mean(nl_parameters[:,:,0], axis = 1)
    im = ax[0,3].scatter(one_longs, one_lats, c = mean_nl_ranges.reshape((nloc)), vmin = 0., vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[0,3], orientation='vertical', shrink=0.7)  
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
    im = ax[1,0].scatter(one_longs, one_lats, c = (np.mean(fixed_1_nl_difference, axis = 1)).reshape((nloc)), vmin = 0., vmax = 10., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='1990')
    cbar = plt.colorbar(im, ax=ax[1,0], orientation='vertical', shrink=0.7)
    gl1.top_labels = False
    gl1.right_labels = False
    #gl1.left_labels = False


    year_index = 13
    ax[1,1].set_extent([30,45,10,33], crs=proj)
    ax[1,1].add_feature(cartopy.feature.BORDERS)
    ax[1,1].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,1].add_feature(cfeature.LAND)
    ax[1,1].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,1].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,1].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[1,1].scatter(one_longs, one_lats, c = (np.mean(fixed_1_5_nl_difference, axis = 1)).reshape((nloc)), vmin = 0., vmax = 10., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2000')
    cbar = plt.colorbar(im, ax=ax[1,1], orientation='vertical', shrink=0.7)
    gl1.top_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    year_index = 23
    ax[1,2].set_extent([30,45,10,33], crs=proj)
    ax[1,2].add_feature(cartopy.feature.BORDERS)
    ax[1,2].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,2].add_feature(cfeature.LAND)
    ax[1,2].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,2].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,2].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[1,2].scatter(one_longs, one_lats, c = (np.mean(fixed_1_8_nl_difference, axis = 1)).reshape((nloc)), vmin = 0., vmax = 10., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[1,2], orientation='vertical', shrink=0.7)
    gl1.top_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    ax[1,3].set_extent([30,45,10,33], crs=proj)
    ax[1,3].add_feature(cartopy.feature.BORDERS)
    ax[1,3].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,3].add_feature(cfeature.LAND)
    ax[1,3].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,3].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,3].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    gl1.top_labels = False
    gl1.left_labels = False
    gl1.right_labels = False
    mean_nl_smooth = np.mean(nl_parameters[:,:,1], axis = 1)
    im = ax[1,3].scatter(one_longs, one_lats, c = mean_nl_smooth.reshape((nloc)), vmin = 1.5, vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='Mean')
    cbar = plt.colorbar(im, ax=ax[1,3], orientation='vertical', shrink=0.7)
    fig.subplots_adjust(wspace=0.02)
    fig.text(0.15, 0.95, r"Profile $\nu = 1.$", va='center',  fontsize=15)
    fig.text(0.34, 0.95, r"Profile $\nu = 1.5$", va='center', fontsize=15)
    fig.text(0.53, 0.95, r"Profile $\nu = 1.8$", va='center', fontsize=15)
    fig.text(0.77, 0.95, "Full MLE", va='center', fontsize=15)
    fig.text(0.18, 0.5, "range", va='center',  fontsize=15)
    fig.text(0.37, 0.5, "range", va='center', fontsize=15)
    fig.text(0.57, 0.5, "range", va='center', fontsize=15)
    fig.text(0.77, 0.5, "range", va='center', fontsize=15)
    fig.text(0.14, 0.05, "NL difference", va='center',  fontsize=15)
    fig.text(0.34, 0.05, "NL difference", va='center', fontsize=15)
    fig.text(0.54, 0.05, "NL difference", va='center', fontsize=15)
    fig.text(0.76, 0.05, "smooth", va='center', fontsize=15)

    plt.savefig("paper_figures/fixed_neural_range_and_smooth_maps.png")







def visualize_profile_range_and_smooth_years(fixed_smooth, years, scale):

    nloc = 4379
    RS_main_folder = append_directory(3)
    one_longs = np.load((RS_main_folder + "/ncs/RedSea/data/center_longitudes.npy"))
    one_lats = np.load((RS_main_folder + "/ncs/RedSea/data/center_latitudes.npy"))
    nl_ranges_file = ("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_" + str(fixed_smooth) + ".npy")
    nl_diff_file = ("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_difference_fixed_smooth_" + str(fixed_smooth) + ".npy")
    nl_parameters_file = "data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy"
    nl_ranges = np.load(nl_ranges_file)
    nl_parameters = np.load(nl_parameters_file)
    print(nl_ranges.shape)
    nl_diff = np.load(nl_diff_file)
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(ncols = 4, nrows = 2, figsize=(10, 6),
                        subplot_kw={'projection': proj})
    ax[0,0].set_extent([30,45,10,33], crs=proj)
    ax[0,0].add_feature(cartopy.feature.BORDERS)
    ax[0,0].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,0].add_feature(cfeature.LAND)
    ax[0,0].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,0].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,0].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    year_index = years[0]
    im = ax[0,0].scatter(one_longs, one_lats, c = nl_ranges[:,year_index].reshape((nloc)), cmap = "viridis", marker='s', s=1,
               transform=proj, label='1990', vmin = scale[0], vmax = scale[1])
    cbar = plt.colorbar(im, ax=ax[0,0], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.right_labels = False


    year_index = years[1]
    ax[0,1].set_extent([30,45,10,33], crs=proj)
    ax[0,1].add_feature(cartopy.feature.BORDERS)
    ax[0,1].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,1].add_feature(cfeature.LAND)
    ax[0,1].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,1].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,1].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[0,1].scatter(one_longs, one_lats, c = nl_ranges[:,year_index].reshape((nloc)), vmin = scale[0], vmax = scale[1], cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2000')
    cbar = plt.colorbar(im, ax=ax[0,1], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    year_index = years[2]
    ax[0,2].set_extent([30,45,10,33], crs=proj)
    ax[0,2].add_feature(cartopy.feature.BORDERS)
    ax[0,2].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,2].add_feature(cfeature.LAND)
    ax[0,2].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,2].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,2].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[0,2].scatter(one_longs, one_lats, c = nl_ranges[:,year_index].reshape((nloc)), vmin = scale[0], vmax = scale[1], cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[0,2], orientation='vertical', shrink=0.7)
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    ax[0,3].set_extent([30,45,10,33], crs=proj)
    ax[0,3].add_feature(cartopy.feature.BORDERS)
    ax[0,3].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0,3].add_feature(cfeature.LAND)
    ax[0,3].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0,3].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[0,3].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    mean_nl_ranges = np.mean(nl_ranges, axis = 1)
    im = ax[0,3].scatter(one_longs, one_lats, c = mean_nl_ranges.reshape((nloc)), vmin = scale[0], vmax = scale[1], cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[0,3], orientation='vertical', shrink=0.7)  
    gl1.bottom_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    year_index = 0
    ax[1,0].set_extent([30,45,10,33], crs=proj)
    ax[1,0].add_feature(cartopy.feature.BORDERS)
    ax[1,0].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,0].add_feature(cfeature.LAND)
    ax[1,0].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,0].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,0].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[1,0].scatter(one_longs, one_lats, c = nl_diff[:,year_index].reshape((nloc)), vmin = 0, vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='1990')
    cbar = plt.colorbar(im, ax=ax[1,0], orientation='vertical', shrink=0.7)
    gl1.top_labels = False
    gl1.right_labels = False
    #gl1.left_labels = False


    year_index = 1
    ax[1,1].set_extent([30,45,10,33], crs=proj)
    ax[1,1].add_feature(cartopy.feature.BORDERS)
    ax[1,1].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,1].add_feature(cfeature.LAND)
    ax[1,1].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,1].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,1].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[1,1].scatter(one_longs, one_lats, c = nl_diff[:,year_index].reshape((nloc)), vmin = 0., vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='2000')
    cbar = plt.colorbar(im, ax=ax[1,1], orientation='vertical', shrink=0.7)
    gl1.top_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    year_index = 2
    ax[1,2].set_extent([30,45,10,33], crs=proj)
    ax[1,2].add_feature(cartopy.feature.BORDERS)
    ax[1,2].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,2].add_feature(cfeature.LAND)
    ax[1,2].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,2].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,2].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    im = ax[1,2].scatter(one_longs, one_lats, c = nl_diff[:,year_index].reshape((nloc)), vmin = 0., vmax = 2., cmap = "viridis", marker='s', s=2.,
               transform=proj, label='2010')
    cbar = plt.colorbar(im, ax=ax[1,2], orientation='vertical', shrink=0.7)
    gl1.top_labels = False
    gl1.left_labels = False
    gl1.right_labels = False

    ax[1,3].set_extent([30,45,10,33], crs=proj)
    ax[1,3].add_feature(cartopy.feature.BORDERS)
    ax[1,3].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1,3].add_feature(cfeature.LAND)
    ax[1,3].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1,3].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax[1,3].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    gl1.top_labels = False
    gl1.left_labels = False
    gl1.right_labels = False
    mean_nl_diff = np.mean(nl_diff, axis = 1)
    im = ax[1,3].scatter(one_longs, one_lats, c = mean_nl_diff, vmin = 0., vmax = 2., cmap = "viridis", marker='s', s=1.5,
               transform=proj, label='Mean')
    cbar = plt.colorbar(im, ax=ax[1,3], orientation='vertical', shrink=0.7)
    fig.subplots_adjust(wspace=0.02)
    fig.text(0.18, 0.95, str(years[0]), va='center',  fontsize=15)
    fig.text(0.38, 0.95, str(years[1]), va='center', fontsize=15)
    fig.text(0.57, 0.95, str(years[2]), va='center', fontsize=15)
    fig.text(0.77, 0.95, "Mean", va='center', fontsize=15)
    fig.text(0.18, 0.5, "range", va='center',  fontsize=15)
    fig.text(0.37, 0.5, "range", va='center', fontsize=15)
    fig.text(0.57, 0.5, "range", va='center', fontsize=15)
    fig.text(0.77, 0.5, "range", va='center', fontsize=15)
    fig.text(0.17, 0.05, "NL Diff", va='center',  fontsize=15)
    fig.text(0.37, 0.05, "NL Diff", va='center', fontsize=15)
    fig.text(0.57, 0.05, "NL Diff", va='center', fontsize=15)
    fig.text(0.77, 0.05, "NL Diff", va='center', fontsize=15)

    plt.savefig("paper_figures/profile_neural_range_and_smooth_maps_scale_" + str(scale[1]) + "_years" + str(fixed_smooth) + "_" + str(years[0]) + "_" + str(years[2]) + ".png")



def visualize_location_and_calibrated_vs_not_with_variables(ind, year_index):
    ncs_RS_folder = (append_directory(3) + "/ncs/RedSea")
    images = np.load((ncs_RS_folder + "/data/frechet_transformed_year_0_maxima_all_locations.npy"))
    boundary_masks = np.load((ncs_RS_folder + "/data/all_boundary_masks.npy"))
    center_longitudes = np.load((ncs_RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((ncs_RS_folder + "/data/center_latitudes.npy"))
    image = images[:,:,ind]
    mask = boundary_masks[ind,:,:]
    n = 20
    range_extent = 2.
    range_number = 40
    visualize_location_image_and_calibrated_vs_uncalibrated_nl_field(ind, year_index, image, mask, n, range_extent, range_number, center_longitudes, center_latitudes)


def visualize_location_image_and_fixed_nl_field_with_variables():

    ncs_RS_folder = (append_directory(3) + "/ncs/RedSea")
    images = np.load((ncs_RS_folder + "/data/frechet_transformed_year_0_maxima_all_locations.npy"))
    boundary_masks = np.load((ncs_RS_folder + "/data/all_boundary_masks.npy"))
    center_longitudes = np.load((ncs_RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((ncs_RS_folder + "/data/center_latitudes.npy"))
    ind = 1000
    image = images[:,:,ind]
    mask = boundary_masks[ind,:,:]
    n = 20
    range_extent = 2.
    range_number = 40
    year_index = 10
    visualize_location_image_and_fixed_nl_field(ind, year_index, image, mask, n, range_extent, range_number,
                                          center_longitudes, center_latitudes)
    

def visualize_location_image_with_variables(location_index, year_index):
    
    n = 20
    ncs_RS_folder = (append_directory(3) + "/ncs/RedSea")
    center_longitudes = np.load((ncs_RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((ncs_RS_folder + "/data/center_latitudes.npy"))
    images = np.load((ncs_RS_folder + "/data/frechet_transformed_year_" + str(year_index) + "_maxima_all_locations.npy"))
    image = images[:,:,location_index]
    visualize_location_image(location_index, year_index, image, n,
                                          center_longitudes, center_latitudes)

#visualize_location_image_and_fixed_nl_field_with_variables()
#visualize_location_and_calibrated_vs_not_with_variables(2500)

def visualize_red_sea_annual_maxima_with_variables(year_index):

    ncs_RS_folder = (append_directory(3) + "/ncs/RedSea")
    n = 20
    center_longitudes = np.load((ncs_RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((ncs_RS_folder + "/data/center_latitudes.npy"))
    image = np.load((ncs_RS_folder + "/data/frechet_transformed_year_" + str(year_index) + "_maxima_all_locations.npy"))
    visualize_red_sea_annual_maxima(year_index, image, n,
                                            center_longitudes, center_latitudes)
    

def visualize_partial_red_sea_annual_maxima_with_variables(year_index):

    ncs_RS_folder = (append_directory(3) + "/ncs/RedSea")
    n = 20
    center_longitudes = np.load((ncs_RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((ncs_RS_folder + "/data/center_latitudes.npy"))
    image = np.load(("gev_to_frechet/frechet_data/frechet_transformed_yearly_residuals2_maxima_one_tenth.npy"))
    image = image[:,year_index]
    mask = np.load((ncs_RS_folder + "/data/global_mask_0.05.npy"))
    visualize_partial_red_sea_annual_maxima(year_index, image, mask,
                                          center_longitudes, center_latitudes)
    


#visualize_partial_red_sea_annual_maxima_with_variables(0)
location_index = 1500
year_index = 0
fixed_smooth = 1.5
visualize_location_image_with_variables(location_index, year_index)
visualize_location_image_and_fixed_nl_field_with_variables()
years = [27,28,29]
scales = [0.,1.]
visualize_profile_range_and_smooth_years(fixed_smooth, years, scales)
fixed_smooth = 1.
visualize_profile_range_and_smooth_years(fixed_smooth, years, scales)
fixed_smooth = 1.8
visualize_profile_range_and_smooth_years(fixed_smooth, years, scales)