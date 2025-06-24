import matplotlib.pyplot as plt
import numpy as np
import shapely
import cartopy
from cartopy import crs as ccrs
from cartopy import feature as cfeature
from mpl_toolkits.axes_grid1 import ImageGrid
from append_directories import *
import sys
eval_folder = append_directory(2)
RS_ncs_folder = append_directory(3)
sys.path.append(eval_folder)
from process_red_sea_data import *

#global mask is (1000,4379)
def apply_global_mask(window_matrix, global_mask, all_boundary_masks, n):
    
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = window_matrix[i,j,2]
            if(location_index != -1):
                mask[i,j] = float(int(global_mask[int(location_index)]) & int(all_boundary_masks[int(location_index),int(n/2),int(n/2)]))

    return mask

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
    ax.plot(one_longs[location_indices[0]], one_lats[location_indices[0]], "r*", markersize = 25, linewidth = 20)
    ax.plot(one_longs[location_indices[1]], one_lats[location_indices[1]], "b*", markersize = 25, linewidth = 20)
    ax.plot(one_longs[location_indices[2]], one_lats[location_indices[2]], "k*", markersize = 25, linewidth = 20)
    gl1.xlabel_style = {'size': 24, 'color': 'k', 'rotation':0}
    gl1.ylabel_style = {'size': 24, 'color': 'k', 'rotation':0}


    plt.savefig("locations_map_exceedance_regions.png")


def visualize_observed_and_diffusion():

    n = 20
    all_boundary_masks = np.load((RS_ncs_folder + "/data/all_boundary_masks.npy"))
    center_longitudes = np.load((RS_ncs_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_ncs_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_ncs_folder + "/data/global_mask_0.05.npy"))
    cell_size = .1
    residuals_type = "residuals2"
    diffusion_visualizations = np.zeros((3,n,n))
    reference_visualizations = np.zeros((3,n,n))
    masks = np.zeros((3,n,n))
    boundary_masks = np.zeros((3,n,n))
    location_indices = [578,2325,3773]
    year_index = 0
    for i in range(0, 3):
        location_folder = (eval_folder + "/data/location_index_" + str(location_indices[i]))
        ref_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_indices[i], center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
        window_matrix = return_window_matrix(location_indices[i], center_longitudes, center_latitudes, cell_size, n)
        diffusion_images = np.load((location_folder + "/ncs_year_" + str(year_index) + 
                                    "_model2_mean_nl_no_global_noise_50_0.npy"))
        mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
        diffusion_visualizations[i,:,:] = (diffusion_images[2,:,:,:]).reshape((n,n))
        reference_visualizations[i,:,:] = (ref_and_mask[0])[:,:,year_index]
        masks[i,:,:] = mask
        boundary_masks[i,:,:] = all_boundary_masks[location_indices[i],:,:]

    fig = plt.figure(figsize=(10,10))
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 nrows_ncols=(3, 3),  # creates 2x2 grid of Axes
                 axes_pad=0.1,  # pad between Axes in inch.
                 cbar_mode="single"
                 )
    
    for i, ax in enumerate(grid):

        if(i < 3):
            if(i == 0):
                im = ax.imshow(np.fliplr(np.log(reference_visualizations[(i % 3),:,:])), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (np.fliplr(masks[(i % 3),:,:]).astype(float)))
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
                ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
                ax.set_title("South", fontsize = 20)
            elif(i == 1):
                ax.set_title("Central", fontsize = 20)
                im = ax.imshow(np.log(reference_visualizations[(i % 3),:,:]), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = masks[(i % 3),:,:].astype(float))
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
                ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
            else:
                ax.set_title("North", fontsize = 20)
                im = ax.imshow(np.fliplr(np.log(reference_visualizations[(i % 3),:,:])), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (np.fliplr(masks[(i % 3),:,:]).astype(float)))
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
                ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
        elif(i < 6):
            if((i == 3) | (i == 5)):
                im = ax.imshow(np.fliplr(np.log(reference_visualizations[(i % 3),:,:])), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (np.fliplr(boundary_masks[(i % 3),:,:]).astype(float)))
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
                ax.set_yticks(ticks = [4, 9, 14], labels = np.array([.5,1.,1.5]), fontsize = 20)
            else:
                im = ax.imshow(np.log(reference_visualizations[(i % 3),:,:]), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (boundary_masks[(i % 3),:,:].astype(float)))
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
                ax.set_yticks(ticks = [4, 9, 14], labels = np.array([.5,1.,1.5]), fontsize = 20) 
        else:
            if((i % 2) == 0):
                im = ax.imshow(np.fliplr(diffusion_visualizations[(i % 3),:,:]), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (np.fliplr(boundary_masks[(i % 3),:,:]).astype(float)))
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
                ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
            else:
                im = ax.imshow(diffusion_visualizations[(i % 3),:,:], cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (boundary_masks[(i % 3),:,:].astype(float)))
                ax.set_xticks(ticks = [4, 9, 14], labels = np.array([.5,1.,1.5]), fontsize = 20)
                ax.set_yticks(ticks = [4, 9, 14], labels = np.array([.5,1.,1.5]), fontsize = 20)

    #fig.text(x = .4, y = .95, s = "Percentage U-Net", fontsize = 25)
    cbar = ax.cax.colorbar(im)
    cbar.ax.tick_params(labelsize=20)
    plt.tight_layout()
    plt.savefig(("figures/ncs_visualizations_mean_nl_longitudes_" + 
                str(center_longitudes[location_indices[0]]) + "_" + str(center_longitudes[location_indices[1]])
                +"_" + str(center_longitudes[location_indices[2]]) + "_latitudes_" + str(center_latitudes[location_indices[0]])
                 + "_" + str(center_latitudes[location_indices[1]]) +"_" + str(center_latitudes[location_indices[2]]) + "_year_"
                 + str(year_index) + ".png"))




#1782
#location_indices = [578,2325,3773]
#visualize_observed_and_diffusion()

#location_indices = [1680,1281,2670]
location_indices = [578,2325,3773]
visualize_observed_and_diffusion()
visualize_red_sea(location_indices)