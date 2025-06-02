import matplotlib.pyplot as plt
import numpy as np
import shapely
import cartopy
from cartopy import crs as ccrs
from cartopy import feature as cfeature
from mpl_toolkits.axes_grid1 import ImageGrid
from append_directories import *


def visualize_red_sea(location_indices):

    RS_ncs_folder = append_directory(3)
    one_longs = np.load((RS_ncs_folder + "/data/center_longitudes.npy"))
    one_lats = np.load((RS_ncs_folder + "/data/center_latitudes.npy"))
    proj = ccrs.PlateCarree()
    #fig, ax = plt.subplots(ncols = 1, nrows = 1, subplot_kw=dict(projection=proj), figsize=(20, 20))
    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection=proj)    
    ax.set_extent([30,45,10,33], crs=proj)
    ax.add_feature(cartopy.feature.BORDERS)
    ax.add_feature(cfeature.LAKES,  alpha=0.5)
    ax.add_feature(cfeature.LAND)
    ax.add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax.add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax.gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)

    # Plot data points
    ax.plot(one_longs[location_indices[0]], one_lats[location_indices[0]], "r*", markersize = 15, linewidth = 20)
    ax.plot(one_longs[location_indices[1]], one_lats[location_indices[1]], "b*", markersize = 15, linewidth = 20)
    ax.plot(one_longs[location_indices[2]], one_lats[location_indices[2]], "k*", markersize = 15, linewidth = 20)
    gl1.xlabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    gl1.ylabel_style = {'size': 24, 'color': 'k', 'rotation':0}


    plt.savefig("locations_map.png")

location_indices = [500,1500,3500]
visualize_red_sea(location_indices)