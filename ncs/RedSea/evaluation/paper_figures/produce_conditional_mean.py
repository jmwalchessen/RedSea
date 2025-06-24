import numpy as np
import torch as th
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
import os
import sys
from append_directories import *
from matplotlib.patches import Rectangle
eval_folder = append_directory(2)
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

def visualize_conditional_mean_observed_and_diffusion():

    n = 20
    RS_ncs_folder = append_directory(3)
    all_boundary_masks = np.load((RS_ncs_folder + "/data/all_boundary_masks.npy"))
    center_longitudes = np.load((RS_ncs_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_ncs_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_ncs_folder + "/data/global_mask_0.05.npy"))
    univariate_lcs_means = np.zeros((3,n,n))
    masks = np.zeros((3,n,n))
    no_lcs_masks = np.zeros((3,n,n))
    boundary_masks = np.zeros((3,n,n))
    location_indices = [578,2325,3773]
    year_index = 0
    residuals_type = "residuals2"
    diffusion_means = np.zeros((3,n,n))
    reference_images = np.zeros((3,n,n))
    cell_size = .1

    for i in range(0, 3):
        location_folder = (eval_folder + "/data/location_index_" + str(location_indices[i]))
        ref_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_indices[i], center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
        window_matrix = return_window_matrix(location_indices[i], center_longitudes, center_latitudes, cell_size, n)
        diffusion_images = np.load((location_folder + "/ncs_year_" + str(year_index) + 
                                    "_model2_mean_nl_no_global_noise_50_0.npy"))
        diffusion_means[i,:,:] = (np.mean(diffusion_images, axis = (0,1))).reshape((n,n))
        univariate_lcs_images = np.load((location_folder + "/univariate_lcs_images_4000_mean_nl_year_" + str(year_index) + ".npy"))
        univariate_lcs_means[i,:,:] = (np.mean(univariate_lcs_images, axis = 0)).reshape((n,n))
        (univariate_lcs_means[i,:,:])[univariate_lcs_means[i,:,:] == -5.] = np.nan
        boundary_masks[i,:,:] = all_boundary_masks[location_indices[i],:,:]
        no_lcs_masks[i,:,:] = (np.logical_and((univariate_lcs_images[0,:,:] == -5.), boundary_masks[i,:,:])).astype(int)
        reference_images[i,:,:] = (ref_and_mask[0])[:,:,year_index]
        mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
        
        masks[i,:,:] = mask

    fig = plt.figure(figsize=(10,10))
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 nrows_ncols=(3, 3),  # creates 2x2 grid of Axes
                 axes_pad=0.1,  # pad between Axes in inch.
                 cbar_mode="single"
                 )
    
    for i, ax in enumerate(grid):

        if(i < 3):
            if(i == 0):
                im = ax.imshow(np.fliplr(np.log(reference_images[(i % 3),:,:])), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (np.fliplr(masks[(i % 3),:,:]).astype(float)))
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
                ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
                ax.set_title("South", fontsize = 20)
            elif(i == 1):
                im = ax.imshow(np.log(reference_images[(i % 3),:,:]), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (masks[(i % 3),:,:].astype(float)))
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
                ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
                ax.set_title("Central", fontsize = 20)
            else:
                im = ax.imshow(np.fliplr(np.log(reference_images[(i % 3),:,:])), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = np.fliplr((masks[(i % 3),:,:]).astype(float)))
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
                ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
                ax.set_title("North", fontsize = 20)
        elif(i < 6):
            if((i == 3) | (i == 5)):
                ax.imshow(np.fliplr(no_lcs_masks[i%3,:,:]), cmap = "Greys", vmin = 0., vmax = 1.)
                im = ax.imshow(np.fliplr(univariate_lcs_means[(i % 3),:,:]), alpha = np.fliplr((boundary_masks[(i % 3),:,:]).astype(float)),
                           cmap='viridis', vmin = -2, vmax = 6,
                           )
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
                ax.set_yticks(ticks = [4, 9, 14,], labels = np.array([-1.,0.,1.]), fontsize = 20)
            else:
                ax.imshow(no_lcs_masks[i%3,:,:], cmap = "Greys", vmin = 0., vmax = 1.)
                im = ax.imshow(univariate_lcs_means[(i % 3),:,:], alpha = (boundary_masks[(i % 3),:,:].astype(float)),
                           cmap='viridis', vmin = -2, vmax = 6,
                           )
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
                ax.set_yticks(ticks = [4, 9, 14,], labels = np.array([-1.,0.,1.]), fontsize = 20)


        else:
            if(( i % 2) == 0):
                im = ax.imshow(np.fliplr(diffusion_means[(i % 3),:,:]), alpha = (np.fliplr(boundary_masks[(i % 3),:,:]).astype(float)),
                           cmap='viridis', vmin = -2, vmax = 6)
                ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
            else:
                im = ax.imshow(diffusion_means[(i % 3),:,:], alpha = (boundary_masks[(i % 3),:,:].astype(float)),
                           cmap='viridis', vmin = -2, vmax = 6)
                ax.set_xticks(ticks = [4,9,14], labels = np.array([-1.,0.,1.]), fontsize = 20)
            ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)

    cbar=ax.cax.colorbar(im)
    cbar.ax.tick_params(labelsize=20)
    #fig.text(x = .3, y = .95, s = "Conditional Mean Field", fontsize = 25)
    plt.tight_layout()
    plt.savefig("figures/ncs_conditional_mean_field_year_0.png")


visualize_conditional_mean_observed_and_diffusion()