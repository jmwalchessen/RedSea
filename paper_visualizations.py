import matplotlib.pyplot as plt
import numpy as np
import shapely
import cartopy
from cartopy import crs as ccrs
from cartopy import feature as cfeature
from mpl_toolkits.axes_grid1 import ImageGrid


def spatial_grid():

    one_longs = np.load("ncs/RedSea/data/center_longitudes.npy")
    one_lats = np.load("ncs/RedSea/data/center_latitudes.npy")
    three_longs = np.load("ncs/RedSea/data/center_longitudes_0.3_cell_size.npy")
    three_lats = np.load("ncs/RedSea/data/center_latitudes_0.3_cell_size.npy")


    proj = ccrs.PlateCarree() #let's set the map's projection

    fig, ax = plt.subplots(ncols = 2, nrows = 1, subplot_kw=dict(projection=proj), figsize=(20, 20))#now we need to create a figure with the pre-set projection and a size
    #let's limit the coordinates to have only the region of MODIS product

    #plt.contourf(lons, lats, data,
                #transform=ccrs.PlateCarree(), cmap = 'summer') #let's add a countor of the data using matplotlib
    '''Adding nice cartopy features'''


    gl1 = ax[0].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)


    gl2 = ax[1].gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)


    for i in range(len(one_longs)):
        ax[0].plot(one_longs[i], one_lats[i],  'bo', markersize=1, color = 'red', transform=ccrs.Geodetic())#adding some random marker to the map
    ax[0].set_extent([30,45,10,33], crs=proj)
    ax[0].add_feature(cartopy.feature.BORDERS)
    ax[0].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[0].add_feature(cfeature.LAND)
    ax[0].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[0].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1.xlabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    gl1.ylabel_style = {'size': 24, 'color': 'k', 'rotation':0}

    for i in range(len(three_longs)):
        ax[1].plot(three_longs[i], three_lats[i],  'bo', markersize=3, color = 'red', transform=ccrs.Geodetic())#adding some random marker to the map
    ax[1].set_extent([30,45,10,33], crs=proj)
    ax[1].add_feature(cartopy.feature.BORDERS)
    ax[1].add_feature(cfeature.LAKES,  alpha=0.5)
    ax[1].add_feature(cfeature.LAND)
    ax[1].add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax[1].add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl2.xlabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    gl2.ylabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    #ax.add_feature(cfeature.BORDERS, edgecolor='black', linewidth=1)
    plt.tight_layout()
    plt.savefig("paper_figures/spatial_grid.png")


def visualize_red_sea():

    frechet_data = np.load("masked_neural_likelihood/evaluate_nn/gev_to_frechet/frechet_data/frechet_transformed_yearly_residuals2_maxima_one_tenth.npy")
    print(frechet_data[:,0])
    one_longs = np.load("ncs/RedSea/data/center_longitudes.npy")
    one_lats = np.load("ncs/RedSea/data/center_latitudes.npy")
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(ncols = 1, nrows = 1, subplot_kw=dict(projection=proj), figsize=(20, 20))

    ax.tricontourf(one_longs, one_lats, frechet_data[:,0], cmap = "viridis", vmin = 0, vmax = 2)#adding some random marker to the map
    ax.set_extent([30,45,10,33], crs=proj)
    ax.add_feature(cartopy.feature.BORDERS)
    ax.add_feature(cfeature.LAKES,  alpha=0.5)
    ax.add_feature(cfeature.LAND)
    ax.add_feature(cfeature.COASTLINE, edgecolor='black', linewidth=1)
    ax.add_feature(cartopy.feature.RIVERS, edgecolor='blue', linewidth=0.5)
    gl1 = ax.gridlines(crs=proj, draw_labels=True,
                        linewidth=2, color='gray', alpha=0.5)
    gl1.xlabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    gl1.ylabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    plt.savefig("fig.png")

visualize_red_sea()