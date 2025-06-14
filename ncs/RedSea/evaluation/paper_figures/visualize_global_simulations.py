import numpy as np
import matplotlib.pyplot as plt
import os
from append_directories import *
import cartopy
from cartopy import crs as ccrs
from cartopy import feature as cfeature
from mpl_toolkits.axes_grid1 import ImageGrid

eval_folder = append_directory(2)
RS_folder = append_directory(3)

def extract_location(location_file):

    return int(location_file.split("_")[6])

def collect_global_simulation(rep, year_index):

    ncs_files = os.listdir(eval_folder + "/global/data")
    nloc = 4379
    global_image = np.zeros((4379))
    mask = np.zeros((4379))
    for iloc in range(nloc):
        ncs_file = "ncs_images_replicate_1_mean_location_" + str(iloc) + "_year_" + str(year_index) + "_index_" + str(rep) + ".npy"
        if os.path.exists(eval_folder + "/global/data/" + ncs_file):
            location_index = extract_location(ncs_file)
            ncs_image = np.load(eval_folder + "/global/data/" + ncs_file)
            mask[location_index] = 1
            global_image[location_index] = ncs_image[0,0,10,10]
    return mask, global_image


def visualize_global_simulation(rep, year_index):
    RS_folder = append_directory(3)
    one_longs = np.load((RS_folder + "/data/center_longitudes.npy"))
    one_lats = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_sim_mask = collect_global_simulation(rep, year_index)
    mask = global_sim_mask[0]
    global_sim = global_sim_mask[1]
    proj = ccrs.PlateCarree() #let's set the map's projection

    fig, ax = plt.subplots(ncols = 1, nrows = 1, subplot_kw=dict(projection=proj), figsize=(20, 20))#now we need to create a figure with the pre-set projection and a size
    #let's limit the coordinates to have only the region of MODIS product

    #plt.contourf(lons, lats, data,
                #transform=ccrs.PlateCarree(), cmap = 'summer') #let's add a countor of the data using matplotlib
    '''Adding nice cartopy features'''


    gl1 = ax.gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)


    #gl2 = ax[1].gridlines(crs=proj, draw_labels=True,
                        #linewidth=2, color='gray', alpha=0.5)


    ax.set_extent([30,45,10,33], crs=proj)
    ax.add_feature(cartopy.feature.BORDERS)
    ax.add_feature(cfeature.LAKES,  alpha=0.5)
    ax.add_feature(cfeature.LAND)
    ax.add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax.add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1.xlabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    gl1.ylabel_style = {'size': 24, 'color': 'k', 'rotation':0}

    im = ax.scatter(one_longs, one_lats, c = global_sim, vmin = -2, vmax = 6, cmap = "viridis", marker='s', s=20,
            transform=proj, label='', alpha = mask)
    #im = ax.scatter(one_longs, one_lats, c = (1-mask), vmin = -2, vmax = 6, cmap = "viridis", marker='s', s=20,
            #transform=proj, label='')
    plt.savefig("figures/global_simulation_" + str(rep) + "_year_" + str(year_index) + ".png")


def visualize_partial_global_simulation(rep, year_index):
    RS_folder = append_directory(3)
    RS_main_folder = append_directory(5)
    one_longs = np.load((RS_folder + "/data/center_longitudes.npy"))
    one_lats = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_sim_mask = collect_global_simulation(rep, year_index)
    mask = global_sim_mask[0]
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    full_field = np.load((RS_main_folder + "/masked_neural_likelihood/evaluate_nn/gev_to_frechet/frechet_data/unique_frechet_transformed_yearly_residuals2_maxima_one_tenth.npy"))
    full_field = np.log(full_field[:,year_index])
    print(full_field)
    global_sim = global_sim_mask[1]
    proj = ccrs.PlateCarree() #let's set the map's projection

    fig, ax = plt.subplots(ncols = 3, nrows = 1, subplot_kw=dict(projection=proj), figsize=(20, 20))#now we need to create a figure with the pre-set projection and a size
    #let's limit the coordinates to have only the region of MODIS product

    #plt.contourf(lons, lats, data,
                #transform=ccrs.PlateCarree(), cmap = 'summer') #let's add a countor of the data using matplotlib
    '''Adding nice cartopy features'''


    gl1 = ax[0].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)


    #gl2 = ax[1].gridlines(crs=proj, draw_labels=True,
                        #linewidth=2, color='gray', alpha=0.5)


    ax[0].set_extent([30,45,10,33], crs=proj)
    ax[0].add_feature(cartopy.feature.BORDERS)
    ax[0].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0].add_feature(cfeature.LAND)
    ax[0].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1.xlabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    gl1.ylabel_style = {'size': 24, 'color': 'k', 'rotation':0}

    im = ax[0].scatter(one_longs, one_lats, c = global_sim, vmin = -2, vmax = 6, cmap = "viridis", marker='s', s=20,
            transform=proj, label='', alpha = global_mask)
    #im = ax.scatter(one_longs, one_lats, c = (1-mask), vmin = -2, vmax = 6, cmap = "viridis", marker='s', s=20,
            #transform=proj, label='')

    gl2 = ax[1].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)


    ax[1].set_extent([30,45,10,33], crs=proj)
    ax[1].add_feature(cartopy.feature.BORDERS)
    ax[1].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1].add_feature(cfeature.LAND)
    ax[1].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl2.xlabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    gl2.ylabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    im = ax[1].scatter(one_longs, one_lats, c = full_field, vmin = -2, vmax = 6, cmap = "viridis", marker='s', s=20,
            transform=proj, label='')
    plt.savefig("figures/global_simulation_" + str(rep) + "_year_0.png")


    gl3 = ax[2].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)


    ax[2].set_extent([30,45,10,33], crs=proj)
    ax[2].add_feature(cartopy.feature.BORDERS)
    ax[2].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[2].add_feature(cfeature.LAND)
    ax[2].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[2].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl3.xlabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    gl3.ylabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    im = ax[2].scatter(one_longs, one_lats, c = global_sim, vmin = -2, vmax = 6, cmap = "viridis", marker='s', s=20,
            transform=proj, label='', alpha = mask)
    plt.savefig("figures/global_simulation_" + str(rep) + "_year_0.png")


visualize_partial_global_simulation(1,0)