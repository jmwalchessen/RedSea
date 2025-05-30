import numpy as np
import torch as th
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
from append_directories import *

def load_unconditional_ncs(model_version, range_value, smooth_value, p_begin, p_end, nrep):
    eval_folder = append_directory(2)
    data_folder = (eval_folder + "/diffusion_generation/data/unconditional/"
                   + model_version + "/unconditional_" + model_version + "_ncs_images_range_"
                   + str(range_value) + "_smooth_" + str(smooth_value) + "_p_" + str(p_begin) + "_"
                   + str(p_end) + "_" + str(nrep) + ".npy")
    ncs_images = np.load(data_folder)
    return ncs_images

def load_unconditional_true(range_value, smooth_value, n, cell_size):

    eval_folder = append_directory(2)
    data_file = (eval_folder + "/diffusion_generation/data/unconditional/true/brown_resnick_"
                   + str(n) + "_" + str(cell_size) + "_range_" + str(range_value) + "_smooth_"
                   + str(smooth_value) + ".npy")
    images = np.log(np.load(data_file))
    return images

def process_ncs(ncs_images, n, padded_n):

    pad_size = int((padded_n - n)/2)
    ncs_images = ncs_images[:,:,pad_size:(n+pad_size),pad_size:(n+pad_size)]
    return ncs_images

def visualize_unconditional_mean_field(figname):
    
    nrep = 4000
    n = 20
    padded_n = 24
    ncs_means = np.zeros((5,n,n))
    ncs_images = np.zeros((5,nrep,n,n))
    true_images = np.zeros((5,nrep,n,n))
    true_means = np.zeros((5,n,n))
    model_version = "model1"
    range_values = [.55,.55,.75,.95,.95]
    smooth_values = [1.55,1.95,1.75,1.55,1.95]
    cell_size = .1
    ps = [.01,.1]

    for i in range(0, 5):
        ncs_images[i,:,:,:] = (process_ncs(load_unconditional_ncs(model_version, range_values[i], smooth_values[i], ps[0], ps[1], nrep), n, padded_n)).reshape((nrep,n,n))
        true_images[i,:,:,:] = (load_unconditional_true(range_values[i], smooth_values[i], n, cell_size)).reshape((nrep,n,n))
        ncs_means[i,:,:] = np.mean(ncs_images[i,:,:,:], axis = 0)
        true_means[i,:,:] = np.mean(true_images[i,:,:,:], axis = 0)

    fig = plt.figure(figsize=(10,4))
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 nrows_ncols=(2, 5),  # creates 2x2 grid of Axes
                 axes_pad=0.1,  # pad between Axes in inch.
                 cbar_mode="single"
                 )
    
    for i, ax in enumerate(grid):

        if(i < 5):
            im = ax.imshow(true_means[(i % 5),:,:], cmap='viridis', vmin = .25, vmax = .75)
            ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0,.5,1.,1.5,2.]))
            ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0,.5,1.,1.5,2.]))
        else:
            im = ax.imshow(ncs_means[(i % 5),:,:], cmap='viridis', vmin = .25, vmax = .75)
            ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0,.5,1.,1.5,2.]))
            ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0,.5,1.,1.5,2.]))

    ax.cax.colorbar(im)
    plt.tight_layout()
    plt.savefig(figname)


visualize_unconditional_mean_field("figures/model1/unconditional_mean_field.png")