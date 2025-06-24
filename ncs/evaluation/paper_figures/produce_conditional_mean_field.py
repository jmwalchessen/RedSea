import numpy as np
import matplotlib.pyplot as plt
import torch as th
from append_directories import *
from mpl_toolkits.axes_grid1 import ImageGrid

def visualize_observed_and_diffusion(figname, n):

    diffusion_visualizations = np.zeros((5,n,n))
    reference_visualizations = np.zeros((5,n,n))
    masks = np.zeros((5,n,n))
    smooth_values = [.5,1.,1.25,1.5,1.75]
    range_values = [1.75,1.5,.75,.5,.25]
    ref_numbers = [16,2,25,32,44]
    index_numbers = [0,0,0,0,0]
    mask_numbers = [1837,2707,1429,402,509]
    eval_folder = append_directory(2)
    boundary_masks = np.zeros((5,n,n))
    ncs_folder = append_directory(3)
    lcs_images = np.zeros((5,n,n))
    all_boundary_masks = np.load((ncs_folder + "/data/one_tenth/20_by_20/masks/boundary_masks.npy"))
    p = .05

    for i in range(0, 5):
        image_name = "ref_image" + str(ref_numbers[i])
        data_folder = (eval_folder + "/diffusion_generation/data/conditional/ref_image" + str(ref_numbers[i]) + "/")
        ref_image = np.load((data_folder + "ref_image.npy"))
        mask = np.load((data_folder + "mask.npy"))
        diffusion_images = np.load((data_folder + "diffusion/conditional_ncs_range_" + str(range_values[i])
                                     + "_smooth_" + str(smooth_values[i]) + "_" + str(p) + "_mask_" + str(mask_numbers[i]) 
                                     + "_nrep_500_" + str(ref_numbers[i]) + ".npy"))
        diffusion_visualizations[i,:,:] = (np.mean(diffusion_images, axis = 0)).reshape((n,n))
        reference_visualizations[i,:,:] = ref_image
        boundary_masks[i,:,:] = all_boundary_masks[mask_numbers[i],:,:]
        if(i == 1):
            nrep = 1000
            lcs_images[i,:,:] = np.mean(np.load((data_folder + "/lcs/univariate_lcs_images.npy" )).reshape((nrep,n,n)), axis = 0)
            print(lcs_images[i,:,:])
        masks[i,:,:] = mask

    fig = plt.figure(figsize=(10,6))
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 nrows_ncols=(3, 5),  # creates 2x2 grid of Axes
                 axes_pad=0.1,  # pad between Axes in inch.
                 cbar_mode="single"
                 )
    
    for i, ax in enumerate(grid):

        if(i < 5):
            im = ax.imshow(reference_visualizations[(i % 5),:,:], cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (masks[(i % 5),:,:].astype(float)))
            ax.set_xticks(ticks = [0,4,9,14,19], labels = np.array([0.,.5,1.,1.5,2.]))
            ax.set_yticks(ticks = [0,9,19], labels = np.array([0.,1.,2.]), fontsize = 15)
            if(i == 0):
                ax.set_title(r"$\nu = .5, \lambda = 1.75$")
            elif(i == 1):
                ax.set_title(r"$\nu = 1., \lambda = 1.5$")
            elif(i == 2):
                ax.set_title(r"$\nu = 1.25, \lambda = .75$")
            elif(i == 3):
                ax.set_title(r"$\nu = 1.5, \lambda = .5$")
            else:
                ax.set_title(r"$\nu = 1.75, \lambda = .25$")
        elif(i < 10):
            if(i != 6):
                im = ax.imshow(reference_visualizations[(i % 5),:,:], alpha = (boundary_masks[(i % 5),:,:].astype(float)),
                           cmap='viridis', vmin = -2, vmax = 6)
                ax.set_xticks(ticks = [0,9,19], labels = np.array([0.,1.,2.]))
                ax.set_yticks(ticks = [9], labels = np.array([1.]), fontsize = 15)
            else:
                print("a")
                im = ax.imshow(lcs_images[(i % 5),:,:], alpha = (boundary_masks[(i % 5),:,:].astype(float)),
                           cmap='viridis', vmin = -2, vmax = 6)
        else:
            im = ax.imshow(diffusion_visualizations[(i % 5),:,:], cmap='viridis',
                           alpha = (boundary_masks[(i % 5),:,:].astype(float)),
                           vmin = -2, vmax = 6)
            if((i % 2) == 0):
                ax.set_xticks(ticks = [0,9,19], labels = np.array([0.,1.,2.]), fontsize = 15)
                ax.set_yticks(ticks = [0, 9,19], labels = np.array([0.,1.,2.]), fontsize = 15)
            else:
                ax.set_xticks(ticks = [9], labels = np.array([1.]), fontsize = 15)
                ax.set_yticks(ticks = [9], labels = np.array([1.]), fontsize = 15)

    #fig.text(x = .4, y = .95, s = "", fontsize = 25)
    cbar = ax.cax.colorbar(im)
    cbar.ax.tick_params(labelsize=15)
    plt.tight_layout()
    plt.savefig(figname)


n = 20
figname = "figures/paper_ncs_conditional_mean_field_varying_parameters.png"
visualize_observed_and_diffusion(figname, n)