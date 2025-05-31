import numpy as np
import matplotlib.pyplot as plt
import torch as th
from append_directories import *
from mpl_toolkits.axes_grid1 import ImageGrid

def visualize_observed_and_diffusion(figname, n):

    diffusion_visualizations = np.zeros((5,n,n))
    reference_visualizations = np.zeros((5,n,n))
    masks = np.zeros((5,n,n))
    range_values = [.5,.5,.5,.5,.5]
    smooth_values = [1.5,1.5,1.5,1.5,1.5]
    ref_numbers = [0,1,2,3,4]
    mask_numbers = [3193,2293,3380,3158,3744]
    eval_folder = append_directory(2)
    p = .05

    for i in range(0, 5):
        image_name = "ref_image" + str(ref_numbers[i])
        data_folder = (eval_folder + "/diffusion_generation/data/conditional/ref_image" + str(ref_numbers[i]) + "/")
        ref_image = np.load((data_folder + "ref_image.npy"))
        mask = np.load((data_folder + "mask.npy"))
        diffusion_images = np.load((data_folder + "diffusion/conditional_ncs_range_" + str(range_values[i])
                                     + "_smooth_" + str(smooth_values[i]) + "_" + str(p) + "_mask_" + str(mask_numbers[i]) 
                                     + "_nrep_5.npy"))
        diffusion_visualizations[i,:,:] = (diffusion_images[0,:,:,:]).reshape((n,n))
        reference_visualizations[i,:,:] = ref_image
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
            ax.set_xticks(ticks = [0, 5,10,15,20], labels = np.array([0.,.5,1.,1.5,2.]))
            ax.set_yticks(ticks = [10,15,20], labels = np.array([1.,1.5,2.]), fontsize = 15)
        elif(i < 10):
            im = ax.imshow(reference_visualizations[(i % 5),:,:], cmap='viridis', vmin = -2, vmax = 6)
            ax.set_xticks(ticks = [0, 5,10,15,20], labels = np.array([0.,.5,1.,1.5,2.]))
            ax.set_yticks(ticks = [10,15,20], labels = np.array([1.,1.5,2.]), fontsize = 15)
        else:
            im = ax.imshow(diffusion_visualizations[(i % 5),:,:], cmap='viridis', vmin = -2, vmax = 6)
            if((i % 2) == 0):
                ax.set_xticks(ticks = [0, 5,10,15,20], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 15)
                ax.set_yticks(ticks = [0, 5,10,15,20], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 15)
            else:
                ax.set_xticks(ticks = [10,15,20], labels = np.array([1.,1.5,2.]), fontsize = 15)
                ax.set_yticks(ticks = [10,15,20], labels = np.array([1.,1.5,2.]), fontsize = 15)

    #fig.text(x = .4, y = .95, s = "", fontsize = 25)
    cbar = ax.cax.colorbar(im)
    cbar.ax.tick_params(labelsize=15)
    plt.tight_layout()
    plt.savefig(figname)


n = 20
figname = "figures/paper_ncs_visualizations_range_.5_smooth_1.5.png"
visualize_observed_and_diffusion(figname, n)