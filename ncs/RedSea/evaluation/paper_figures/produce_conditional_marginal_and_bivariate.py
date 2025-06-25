import numpy as np
from append_directories import *
from mpl_toolkits.axes_grid1 import ImageGrid
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import gridspec
import pandas as pd
from matplotlib import patches as mpatches
evaluation_folder = append_directory(2)
import sys
sys.path.append(evaluation_folder)
from process_red_sea_data import *


data_folder = (evaluation_folder + "/data")

def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))

def produce_marginal_density(location_index, year_index, nrep, irep, missing_index, n):

    location_folder = (data_folder + "/location_index_" + str(location_index))
    diffusion_images = np.load((location_folder + "/ncs_year_" + str(year_index) + "_model2_mean_nl_no_global_noise_" + str(nrep) + "_"
                                + str(irep) + ".npy"))
    diffusion_marginal_density = (diffusion_images.reshape((nrep,n**2)))[:,missing_index]
    return diffusion_marginal_density

def produce_lcs_marginal_density(location_index, year_index, nrep, missing_index, n):

    location_folder = (data_folder + "/location_index_" + str(location_index))
    lcs_images = (np.load((location_folder + "/univariate_lcs_images_4000_mean_nl_year_" + str(year_index) + ".npy"))).reshape((nrep,n**2))
    lcs_marginal_density = (lcs_images.reshape((nrep,n**2)))[:,missing_index]
    return lcs_marginal_density


def produce_bivariate_densities(location_index, year_index, nrep, irep, missing_index1, missing_index2, n):


    location_folder = (data_folder + "/location_index_" + str(location_index))
    diffusion_images = (np.load((location_folder + "/ncs_year_" + str(year_index) + "_model2_mean_nl_no_global_noise_" + str(nrep) + "_"
                                + str(irep) + ".npy"))).reshape((nrep,n**2))
    diffusion_bivariate_densities = np.concatenate([(diffusion_images[:,missing_index1]).reshape((nrep,1)),
                                          (diffusion_images[:,missing_index2]).reshape((nrep,1))], axis = 1)
    return diffusion_bivariate_densities

def produce_lcs_bivariate_density(location_index, year_index, nrep, missing_index1, missing_index2, n):

    location_folder = (data_folder + "/location_index_" + str(location_index))
    lcs_images = (np.load((location_folder + "/univariate_lcs_images_4000_mean_nl_year_" + str(year_index) + ".npy"))).reshape((nrep,n**2))
    lcs_bivariate_densities = np.concatenate([(lcs_images[:,missing_index1]).reshape((nrep,1)),
                                          (lcs_images[:,missing_index2]).reshape((nrep,1))], axis = 1)
    return lcs_bivariate_densities

#global mask is (1000,4379)
def apply_global_mask(window_matrix, global_mask, all_boundary_masks, n):
    
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = window_matrix[i,j,2]
            if(location_index != -1):
                mask[i,j] = float(int(global_mask[int(location_index)]) & int(all_boundary_masks[int(location_index),int(n/2),int(n/2)]))

    return mask

def visualize_conditional_marginal_bivariate_density():
    
    nrep_ncs = 4000
    nrep_lcs = 500
    n = 20
    missing_indices = [230,130,289]
    missing_indices1 = [173,43,365]
    missing_indices2 = [154,67,361]

    RS_ncs_folder = append_directory(3)
    all_boundary_masks = np.load((RS_ncs_folder + "/data/all_boundary_masks.npy"))
    center_longitudes = np.load((RS_ncs_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_ncs_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_ncs_folder + "/data/global_mask_0.05.npy"))


    eval_folder = append_directory(2)
    diffusion_bivariate_densities = np.zeros((3,nrep_ncs,2))
    masks = np.zeros((3,n,n))
    reference_images = np.zeros((3,n,n))
    diffusion_marginal_densities = np.zeros((3,nrep_ncs))
    lcs_marginal_density = np.zeros((3,nrep_lcs))
    lcs_bivariate_density = np.zeros((3,nrep_lcs,2))
    boundary_masks = np.zeros((3,n,n))
    no_lcs_masks = np.zeros((3,n,n))
    location_indices = [578,2325,3773]
    year_index = 0
    irep = 0
    residuals_type = "residuals2"
    cell_size = .1

    for i in range(0,3):

        ref_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_indices[i], center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
        window_matrix = return_window_matrix(location_indices[i], center_longitudes, center_latitudes, cell_size, n)
        diffusion_marginal_densities[i,:] = produce_marginal_density(location_indices[i], year_index, nrep_ncs, irep, missing_indices[i], n)
        reference_images[i,:,:] = (ref_and_mask[0])[:,:,year_index]
        mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
        masks[i,:,:] = mask
        location_folder = (data_folder + "/location_index_" + str(location_indices[i]))
        lcs_images = (np.load((location_folder + "/univariate_lcs_images_4000_mean_nl_year_" + str(year_index) + ".npy"))).reshape((nrep_lcs,n,n))
        no_lcs_masks[i,:,:] = (lcs_images[0,:,:] == -5.).astype(int)
        boundary_masks[i,:,:] = all_boundary_masks[location_indices[i],:,:]
        diffusion_bivariate_densities[i,:,:] = produce_bivariate_densities(location_indices[i], year_index, nrep_ncs, irep,
                                                                           missing_indices1[i], missing_indices2[i], n)
        lcs_marginal_density[i,:] = produce_lcs_marginal_density(location_indices[i], year_index, nrep_lcs, missing_indices[i], n)
        lcs_bivariate_density[i,:,:] = produce_lcs_bivariate_density(location_indices[i], year_index, nrep_lcs,
                                                                     missing_indices1[i], missing_indices2[i], n)


        fig = plt.figure(figsize=(10,10))
        grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 nrows_ncols=(3, 3),  # creates 2x2 grid of Axes
                 axes_pad=0.1,  # pad between Axes in inch.
                 cbar_mode=None
                 )


        for i,ax in enumerate(grid):
            if(i < 3):
                matrix_index = index_to_matrix_index(missing_indices[i], n)
                matrix_index1 = index_to_matrix_index(missing_indices1[i], n)
                matrix_index2 = index_to_matrix_index(missing_indices2[i], n)
                ax.imshow(no_lcs_masks[i,:,:], cmap = "Greys", vmin = 0., vmax = 1.)
                im = ax.imshow(reference_images[i,:,:], cmap = 'viridis', vmin = -2, vmax = 6, alpha = masks[i,:,:].astype(float))
                ax.plot(matrix_index1[1], matrix_index1[0], "r*", markersize = 15, linewidth = 20)
                ax.plot(matrix_index2[1], matrix_index2[0], "r*", markersize = 15, linewidth = 20)
                ax.plot(matrix_index[1], matrix_index[0], "rP", markersize = 15, linewidth = 20)
                ax.set_xlim(0,19)
                ax.set_ylim(0,19)
                if(i == 0):
                    ax.set_yticks(ticks = [0, 4,9,14,19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 15)
                else:
                    ax.set_yticks([])
                if(((i == 0)) | (i == 2)):
    
                    ax.set_xticks(ticks = [0, 4,9,14,19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 15)
                else:

                    ax.set_xticks([])

            elif(i < 6):
                sns.kdeplot(diffusion_marginal_densities[(i % 3),:], ax = ax, color = 'orange')
                sns.kdeplot(lcs_marginal_density[(i % 3),:], ax = ax, color = 'purple')
                ax.axvline(reference_images[(i%3),matrix_index[1],matrix_index[0]], color='red', linestyle = 'dashed')
                ax.set_xlim([-2,6])
                ax.set_ylim([0,1.75])
                ax.set_ylabel("")
                if(i == 3):
                    ax.set_yticks([0.,.5,1.,1.5], [0.,.5,1.,1.5], fontsize = 15)
                    ol = mpatches.Patch(color='orange', lw = .2)
                    pl = mpatches.Patch(color='purple', lw = .2)
                    ax.legend(handles = [ol,pl],labels = ['NCS', 'LCS'], fontsize = 12)
                else:
                    ax.set_yticks([])
                if((i == 3) | (i == 5)):
                    ax.set_xticks([-2,0,2,4,6], [-2,0,2,4,6], fontsize = 15)
                else:
                    ax.set_xticks([])
            else:
                matrix_index1 = index_to_matrix_index(missing_indices1[(i%3)], n)
                matrix_index2 = index_to_matrix_index(missing_indices2[(i%3)], n)
                ax.set_xlim([-2,6])
                ax.set_ylim([-2,6])
                ax.set_ylabel("")
                if(i == 6):
                    ax.set_yticks([-2,0,2,4,6], [-2,0,2,4,6], fontsize = 15)
                    a1 = sns.kdeplot(x = lcs_bivariate_density[(i%3),:,0], y = lcs_bivariate_density[(i%3),:,1],
                        ax = ax, color = 'purple', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                    a2 = sns.kdeplot(x = diffusion_bivariate_densities[(i%3),:,0], y = diffusion_bivariate_densities[(i%3),:,1],
                        ax = ax, color = 'orange', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                    ol = mpatches.Patch(color='orange', lw = .2)
                    pl = mpatches.Patch(color='purple', lw = .2)
                    ax.legend(handles = [ol,pl],labels = ['NCS', 'LCS'], fontsize = 12)
                    ax.axvline(reference_images[(i%3),matrix_index1[0],matrix_index1[1]], color='red', linestyle = 'dashed')
                    ax.axhline(reference_images[(i%3),matrix_index2[0],matrix_index2[1]], color='red', linestyle = 'dashed')
                else:
                    sns.kdeplot(x = lcs_bivariate_density[(i%3),:,0], y = lcs_bivariate_density[(i%3),:,1],
                        ax = ax, color = 'purple', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                    sns.kdeplot(x = diffusion_bivariate_densities[(i%3),:,0], y = diffusion_bivariate_densities[(i%3),:,1],
                        ax = ax, color = 'orange', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                    ax.axvline(reference_images[(i%3),matrix_index1[0],matrix_index1[1]], color='red', linestyle = 'dashed')
                    ax.axhline(reference_images[(i%3),matrix_index2[0],matrix_index2[1]], color='red', linestyle = 'dashed')
                    ax.set_yticks([])
                if((i % 2) == 0):
                    ax.set_xticks([-2,0,2,4,6], [-2,0,2,4,6], fontsize = 15)
                else:
                    ax.set_xticks([-2,0,2,4,6], [-2,0,2,4,6], fontsize = 15)

        #fig.text(x = .38, y = .9, s = "Partially Observed Field", fontsize = 15)
        #fig.text(x = .35, y = .62, s = "Conditional Marginal Density", fontsize = 15)
        #fig.text(x = .35, y = .34, s = "Conditional Bivariate Density", fontsize = 15)
        plt.tight_layout()
        plt.savefig("figures/ncs_conditional_marginal_bivariate_year_" + str(year_index) + ".png")
        plt.clf()


def mirror_index(index):

    return np.array([index[0],(20-index[1])])


def visualize_conditional_marginal_bivariate_density_other_grid():
    
    nrep_ncs = 4000
    nrep_lcs = 500
    n = 20
    #226,246, 144, 128
    missing_indices = [155,125,358]
    #365,361
    missing_indices1 = [226,329,116]
    missing_indices2 = [246,311,231]

    RS_ncs_folder = append_directory(3)
    all_boundary_masks = np.load((RS_ncs_folder + "/data/all_boundary_masks.npy"))
    center_longitudes = np.load((RS_ncs_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_ncs_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_ncs_folder + "/data/global_mask_0.05.npy"))


    eval_folder = append_directory(2)
    diffusion_bivariate_densities = np.zeros((3,nrep_ncs,2))
    masks = np.zeros((3,n,n))
    reference_images = np.zeros((3,n,n))
    diffusion_marginal_densities = np.zeros((3,nrep_ncs))
    lcs_marginal_density = np.zeros((3,nrep_lcs))
    lcs_bivariate_density = np.zeros((3,nrep_lcs,2))
    boundary_masks = np.zeros((3,n,n))
    no_lcs_masks = np.zeros((3,n,n))
    location_indices = [578,2325,3773]
    year_index = 0
    irep = 0
    residuals_type = "residuals2"
    cell_size = .1

    for i in range(0,3):

        ref_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_indices[i], center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
        window_matrix = return_window_matrix(location_indices[i], center_longitudes, center_latitudes, cell_size, n)
        diffusion_marginal_densities[i,:] = produce_marginal_density(location_indices[i], year_index, nrep_ncs, irep, missing_indices[i], n)
        reference_images[i,:,:] = (ref_and_mask[0])[:,:,year_index]
        mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
        masks[i,:,:] = mask
        location_folder = (data_folder + "/location_index_" + str(location_indices[i]))
        lcs_images = (np.load((location_folder + "/univariate_lcs_images_4000_mean_nl_year_" + str(year_index) + ".npy"))).reshape((nrep_lcs,n,n))
        no_lcs_masks[i,:,:] = (lcs_images[0,:,:] == -5.).astype(int)
        boundary_masks[i,:,:] = all_boundary_masks[location_indices[i],:,:]
        diffusion_bivariate_densities[i,:,:] = produce_bivariate_densities(location_indices[i], year_index, nrep_ncs, irep,
                                                                           missing_indices1[i], missing_indices2[i], n)
        lcs_marginal_density[i,:] = produce_lcs_marginal_density(location_indices[i], year_index, nrep_lcs, missing_indices[i], n)
        lcs_bivariate_density[i,:,:] = produce_lcs_bivariate_density(location_indices[i], year_index, nrep_lcs,
                                                                     missing_indices1[i], missing_indices2[i], n)


        fig, axes = plt.subplots(nrows = 3, ncols = 3, figsize=(10,10))
        for i in range(9):
            if(i < 3):
                if(i== 1):
                    matrix_index = index_to_matrix_index(missing_indices[i], n)
                    matrix_index1 = index_to_matrix_index(missing_indices1[i], n)
                    matrix_index2 = index_to_matrix_index(missing_indices2[i], n)
                    axes[0,i].imshow((1-boundary_masks[i,:,:]), cmap = "Greys", vmin = 0., vmax = 1.)
                    im = axes[0,i].imshow(np.log(reference_images[i,:,:]), cmap = 'viridis', vmin = -2, vmax = 6, alpha = masks[i,:,:].astype(float))
                    axes[0,i].plot(matrix_index1[1], matrix_index1[0], "r*", markersize = 15, linewidth = 20)
                    axes[0,i].plot(matrix_index2[1], matrix_index2[0], "r*", markersize = 15, linewidth = 20)
                    axes[0,i].plot(matrix_index[1], matrix_index[0], "rP", markersize = 15, linewidth = 20)
                else:
                    matrix_index = mirror_index(index_to_matrix_index(missing_indices[i], n))
                    matrix_index1 = mirror_index(index_to_matrix_index(missing_indices1[i], n))
                    matrix_index2 = mirror_index(index_to_matrix_index(missing_indices2[i], n))
                    axes[0,i].imshow(np.fliplr(1-boundary_masks[i,:,:]), cmap = "Greys", vmin = 0., vmax = 1.)
                    im = axes[0,i].imshow(np.fliplr(np.log(reference_images[i,:,:])), cmap = 'viridis', vmin = -2, vmax = 6, alpha = masks[i,:,:].astype(float))
                    axes[0,i].plot(matrix_index1[1], matrix_index1[0], "r*", markersize = 15, linewidth = 20)
                    axes[0,i].plot(matrix_index2[1], matrix_index2[0], "r*", markersize = 15, linewidth = 20)
                    axes[0,i].plot(matrix_index[1], matrix_index[0], "rP", markersize = 15, linewidth = 20)
                #axes[0,i].set_xlim(0,2)
                #axes[0,i].set_ylim(0,2)
                if(i == 0):
                    print(i)
                    axes[0,i].set_yticks(ticks = [0,4,9,14,19], labels = np.array([2.,1.5,1.,.5,0]), fontsize = 20)
                else:
                    axes[0,i].set_yticks([])
                if((i == 0)):

                    axes[0,i].set_xticks(ticks = [4,9,14], labels = np.array([.5,1.,1.5]), fontsize = 20)
                elif((i==2)):
                    axes[0,i].set_xticks(ticks = [4,9,14,19], labels = np.array([.5,1.,1.5,2.]), fontsize = 20)
                else:

                    axes[0,i].set_xticks([])
                if(i == 0):
                    axes[0,i].set_title("South", fontsize = 20)
                elif(i == 1):
                    axes[0,i].set_title("Central", fontsize = 20)
                else:
                    axes[0,i].set_title("North", fontsize = 20)

            elif(i < 6):
                matrix_index = index_to_matrix_index(missing_indices[i%3], n)
                matrix_index1 = index_to_matrix_index(missing_indices1[i%3], n)
                matrix_index2 = index_to_matrix_index(missing_indices2[i%3], n)
                sns.kdeplot(diffusion_marginal_densities[(i % 3),:], ax = axes[1,i%3], color = 'orange')
                sns.kdeplot(lcs_marginal_density[(i % 3),:], ax = axes[1,i%3], color = 'purple')
                print("ref")
                print(np.log(reference_images[(i%3),matrix_index[1],matrix_index[0]]))
                axes[1,i%3].axvline(np.log(reference_images[(i%3),matrix_index[1],matrix_index[0]]), color='red', linestyle = 'dashed')
                axes[1,i%3].set_xlim([-2,6])
                axes[1,i%3].set_ylim([0,1.75])
                axes[1,i%3].set_ylabel("")
                if(i == 3):
                    axes[1,i%3].set_yticks([0.,.5,1.,1.5], [0.,.5,1.,1.5], fontsize = 20)
                    ol = mpatches.Patch(color='orange', lw = .2)
                    pl = mpatches.Patch(color='purple', lw = .2)
                    axes[1,i%3].legend(handles = [ol,pl],labels = ['NCS', 'LCS'], fontsize = 16)
                else:
                    axes[1,i%3].set_yticks([])
                if((i == 3)):
                    axes[1,i%3].set_xticks([-2,0,2,4], [-2,0,2,4], fontsize = 20)
                elif((i == 5)):
                    axes[1,i%3].set_xticks([2,4,6], [2,4,6], fontsize = 20)
                else:
                    axes[1,i%3].set_xticks([])
            else:
                matrix_index1 = index_to_matrix_index(missing_indices1[(i%3)], n)
                matrix_index2 = index_to_matrix_index(missing_indices2[(i%3)], n)
                axes[2,i%3].set_xlim([-2,6])
                axes[2,i%3].set_ylim([-2,6])
                axes[2,i%3].set_ylabel("")
                if(i == 6):
                    axes[2,i%3].set_yticks([-2,0,2,4,6], [-2,0,2,4,6], fontsize = 20)
                    a1 = sns.kdeplot(x = lcs_bivariate_density[(i%3),:,0], y = lcs_bivariate_density[(i%3),:,1],
                        ax = axes[2,i%3], color = 'purple', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                    a2 = sns.kdeplot(x = diffusion_bivariate_densities[(i%3),:,0], y = diffusion_bivariate_densities[(i%3),:,1],
                        ax = axes[2,i%3], color = 'orange', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                    ol = mpatches.Patch(color='orange', lw = .2)
                    pl = mpatches.Patch(color='purple', lw = .2)
                    axes[2,i%3].legend(handles = [ol,pl],labels = ['NCS', 'LCS'], fontsize = 16)
                    axes[2,i%3].axvline(np.log(reference_images[(i%3),matrix_index1[0],matrix_index1[1]]), color='red', linestyle = 'dashed')
                    axes[2,i%3].axhline(np.log(reference_images[(i%3),matrix_index2[0],matrix_index2[1]]), color='red', linestyle = 'dashed')
                else:
                    sns.kdeplot(x = lcs_bivariate_density[(i%3),:,0], y = lcs_bivariate_density[(i%3),:,1],
                        ax = axes[2,i%3], color = 'purple', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                    sns.kdeplot(x = diffusion_bivariate_densities[(i%3),:,0], y = diffusion_bivariate_densities[(i%3),:,1],
                        ax = axes[2,i%3], color = 'orange', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                    axes[2,i%3].axvline(np.log(reference_images[(i%3),matrix_index1[0],matrix_index1[1]]), color='red', linestyle = 'dashed')
                    axes[2,i%3].axhline(np.log(reference_images[(i%3),matrix_index2[0],matrix_index2[1]]), color='red', linestyle = 'dashed')
                    axes[2,i%3].set_yticks([])
                if((i == 6)):
                    axes[2,i%3].set_xticks([-2,0,2,4], [-2,0,2,4], fontsize = 20)
                elif((i == 8)):
                    axes[2,i%3].set_xticks([2,4,6], [2,4,6], fontsize = 20)
                else:
                    axes[2,i%3].set_xticks([])
        fig.text(x = .35, y = .62, s = "Partially Observed Field", fontsize = 20)
        fig.text(x = .33, y = .35, s = "Conditional Marginal Density", fontsize = 20)
        fig.text(x = .33, y = .08, s = "Conditional Bivariate Density", fontsize = 20)
        plt.savefig("figures/ncs_conditional_marginal_bivariate_year_" + str(year_index) + ".png")
        plt.clf()


visualize_conditional_marginal_bivariate_density_other_grid()