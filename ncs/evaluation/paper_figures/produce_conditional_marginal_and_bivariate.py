import numpy as np
from append_directories import *
from mpl_toolkits.axes_grid1 import ImageGrid
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import gridspec
import pandas as pd
from matplotlib import patches as mpatches

eval_folder = append_directory(2)

def load_mask(ref_number):

     data_folder = (eval_folder + "/diffusion_generation/data/conditional/ref_image" + str(ref_number) + "/")
     mask = np.load((data_folder + "/mask.npy"))
     return mask

def load_refimage(ref_number):

    data_folder = (eval_folder + "/diffusion_generation/data/conditional/ref_image" + str(ref_number) + "/")
    ref_image = np.load((data_folder + "/ref_image.npy"))
    return ref_image


def produce_bivariate_densities(ref_number, mask_number, p, range_value, smooth_value, index1, index2, nrep):

    data_folder = (eval_folder + "/diffusion_generation/data/conditional/ref_image" + str(ref_number) + "/")
    diffusion_images = np.load((data_folder + "diffusion/conditional_ncs_range_" + str(range_value)
                                     + "_smooth_" + str(smooth_value) + "_" + str(p) + "_mask_" + str(mask_number) 
                                     + "_nrep_500_" + str(ref_number) + ".npy"))
    values1 = diffusion_images[:,:,index1[0],index1[1]]
    values2 = diffusion_images[:,:,index2[0],index2[1]]
    return np.concatenate([values1.reshape((nrep,1)),values2.reshape((nrep,1))], axis = 1)

def produce_marginal_densities(ref_number, mask_number, p, range_value, smooth_value, index1, nrep):

    data_folder = (eval_folder + "/diffusion_generation/data/conditional/ref_image" + str(ref_number) + "/")
    diffusion_images = np.load((data_folder + "diffusion/conditional_ncs_range_" + str(range_value)
                                     + "_smooth_" + str(smooth_value) + "_" + str(p) + "_mask_" + str(mask_number) 
                                     + "_nrep_500_" + str(ref_number) + ".npy"))
    values1 = diffusion_images[:,:,index1[0],index1[1]]
    return values1.reshape((nrep))

def produce_univariate_lcs(ref_number, mask_number, index, range_value, smooth_value, nrep):

    index = index[0]*20+index[1]+1
    if(range_value == 1.):
        range_value = int(range_value)
    if(smooth_value == 1.):
        smooth_value = int(smooth_value)
    data_folder = (eval_folder + "/diffusion_generation/data/conditional/ref_image" + str(ref_number) + "/")
    print((data_folder + "lcs/univariate_lcs_nugget_1e5_range_" + str(range_value) + "_smooth_" +
             str(smooth_value) + "_nrep_" + str(nrep) + "_" + str(index) + ".npy"))
    ulcs = np.load((data_folder + "lcs/univariate_lcs_nugget_1e5_range_" + str(range_value) + "_smooth_" +
             str(smooth_value) + "_nrep_" + str(nrep) + "_" + str(index) + ".npy"))
    return ulcs

def produce_bivariate_lcs(ref_number, mask_number, index1, index2, range_value, smooth_value, nrep):

    index1 = index1[0]*20+index1[1]
    index2 = index2[0]*20+index2[1]
    if(range_value == 1.):
        range_value = int(range_value)
    if(smooth_value == 1.):
        smooth_value = int(smooth_value)
    print(index1)
    print(index2)
    data_folder = (eval_folder + "/diffusion_generation/data/conditional/ref_image" + str(ref_number) + "/")
    blcs = np.load((data_folder + "lcs/bivariate_lcs_nugget_1e5_range_" + str(range_value) + "_smooth_" +
             str(smooth_value) + "_nrep_" + str(nrep) + "_" + str(index1) + "_" + str(index2) + ".npy"))
    return blcs

def visualize_conditional_marginal_bivariate_density():
    
    nrep = 1000
    n = 20
    smooth_values = [.5,1.,1.25,1.5,1.75]
    range_values = [1.75,1.5,.75,.5,.25]
    ref_numbers = [16,2,25,32,44]
    index_numbers = [0,0,0,0,0]
    mask_numbers = [1837,2707,1429,402,509]
    p = .05
    diffusion_bivariate_densities = np.zeros((5,nrep,2))
    masks = np.zeros((5,n,n))
    reference_images = np.zeros((5,n,n))
    diffusion_marginal_densities = np.zeros((5,nrep))
    lcs_marginal_density = np.zeros((5,nrep))
    #univariate_lcs_images = np.zeros((5,nrep,n,n))
    lcs_bivariate_density = np.zeros((5,nrep,2))
    missing_indices = [[14,17], [9,9], [3,16], [6,13], [8,4]]
    missing_indices1 = [[6,10],[8,11],[17,18],[5,17],[13,7]]
    missing_indices2 = [[4,14],[10,13],[15,16],[8,13],[14,5]]
    ncs_folder = append_directory(3)
    all_boundary_masks = np.load((ncs_folder + "/data/one_tenth/20_by_20/masks/boundary_masks.npy"))

    for i in range(0,5):
        
        masks[i,:,:] = load_mask(ref_numbers[i])
        reference_images[i,:,:] = load_refimage(ref_numbers[i])
        dbdensities = produce_bivariate_densities(ref_numbers[i], mask_numbers[i], p, range_values[i],
                                                  smooth_values[i], missing_indices1[i], missing_indices2[i], nrep)
        diffusion_bivariate_densities[i,:,:] = dbdensities
        diffusion_marginal_density = produce_marginal_densities(ref_numbers[i], mask_numbers[i], p, range_values[i],
                                                                smooth_values[i], missing_indices[i], nrep)
        diffusion_marginal_densities[i,:] = diffusion_marginal_density
        #univariate_lcs_images[i,:,:,:] = (np.load((data_generation_folder + ref_image_folder + "/lcs/univariate/" + 
        #                                           univariate_lcs_file))).reshape((nrep,n,n))
        lcs_marginal_density[i,:] = produce_univariate_lcs(ref_numbers[i], mask_numbers[i], missing_indices[i],
                                                           range_values[i], smooth_values[i], nrep)

        #bilcs = np.log(np.load((data_generation_folder + ref_image_folder + "/lcs/bivariate/" +
                               #bivariate_lcs_file + "_random" + str(ps[i]) + "_" + str(missing_indices1[i])
                               #+ "_" + str(missing_indices2[i]) + ".npy")))
        if(i != 3):
            lcs_bivariate_density[i,:,:] = produce_bivariate_lcs(ref_numbers[i], mask_numbers[i], missing_indices1[i],
                                                              missing_indices2[i], range_values[i], smooth_values[i], nrep)

#fig, axs = plt.subplots(ncols = 5, nrows = 2, figsize = (9,2.5))
    fig = plt.figure()
    # set height of each subplot as 8
    fig.set_figheight(6)
 
    # set width of each subplot as 8
    fig.set_figwidth(10)
    spec = gridspec.GridSpec(ncols=5, nrows=3,
                         width_ratios=[1,1,1,1,1], wspace=0.15,
                         hspace=0.25, height_ratios=[1, 1, 1])

    for i in range(0, 15):
        ax = fig.add_subplot(spec[i])
        if(i < 5):
            matrix_index1 = missing_indices1[i%5]
            matrix_index2 = missing_indices2[i%5]
            matrix_index = missing_indices[i%5]
            ax.imshow(np.flip((1-all_boundary_masks[mask_numbers[i%5],:,:]), axis = 0), cmap = "Greys", vmin = 0., vmax = 1.)
            im = ax.imshow(np.flip(reference_images[i,:,:], axis = 0), alpha = np.flip(masks[i,:,:], axis = 0), cmap = 'viridis', vmin = -2, vmax = 6)
            ax.plot(matrix_index1[1], matrix_index1[0], "r*", markersize = 15, linewidth = 20)
            ax.plot(matrix_index2[1], matrix_index2[0], "r*", markersize = 15, linewidth = 20)
            ax.plot(matrix_index[1], matrix_index[0], "rP", markersize = 15, linewidth = 20)
            ax.set_xlim(0,19)
            ax.set_ylim(0,19)
            if(i == 0):
                ax.set_yticks(ticks = [0,9,19], labels = np.array([0,1,2]), fontsize = 15)
            else:
                ax.set_yticks([])
            if(((i == 0)) | (i == 4)):
                ax.set_xticks(ticks = [0,9,19], labels = np.array([0,1,2]), fontsize = 15)
            else:
                ax.set_xticks([])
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
            sns.kdeplot(diffusion_marginal_densities[(i % 5),:], ax = ax, color = 'orange')
            sns.kdeplot(np.log(lcs_marginal_density[(i % 5),:]), ax = ax, color = 'purple')
            ax.axvline(reference_images[(i%5),matrix_index[1],matrix_index[0]], color='red', linestyle = 'dashed')
            ax.set_xlim([-2,6])
            ax.set_ylim([0,1.75])
            ax.set_ylabel("")
            if(i == 5):
                ax.set_yticks([0.,.5,1.,1.5], [0.,.5,1.,1.5], fontsize = 15)
                ol = mpatches.Patch(color='orange', lw = .2)
                pl = mpatches.Patch(color='purple', lw = .2)
                ax.legend(handles = [ol,pl],labels = ['NCS', 'LCS'], fontsize = 9)
            else:
                ax.set_yticks([])
            if((i == 5) | (i == 9)):
                ax.set_xticks([-2,0,2,4,6], [-2,0,2,4,6], fontsize = 15)
            else:
                ax.set_xticks([])
        else:
            matrix_index1 = missing_indices1[i%5]
            matrix_index2 = missing_indices2[i%5]
            ax.set_xlim([-2,6])
            ax.set_ylim([-2,6])
            ax.set_ylabel("")
            if(i == 10):
                ax.set_yticks([-2,0,2,4,6], [-2,0,2,4,6], fontsize = 15)
                a1 = sns.kdeplot(x = np.log(lcs_bivariate_density[(i%5),:,0]), y = np.log(lcs_bivariate_density[(i%5),:,1]),
                    ax = ax, color = 'purple', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                a2 = sns.kdeplot(x = diffusion_bivariate_densities[(i%5),:,0], y = diffusion_bivariate_densities[(i%5),:,1],
                    ax = ax, color = 'orange', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                ol = mpatches.Patch(color='orange', lw = .2)
                pl = mpatches.Patch(color='purple', lw = .2)
                ax.legend(handles = [ol,pl],labels = ['NCS', 'LCS'], fontsize = 9)
                ax.axvline(reference_images[(i%5),matrix_index1[0],matrix_index1[1]], color='red', linestyle = 'dashed')
                ax.axhline(reference_images[(i%5),matrix_index2[0],matrix_index2[1]], color='red', linestyle = 'dashed')
            else:
                if(i!= 13):
                    if(i == 10):
                        print(i)
                        print(np.log(lcs_bivariate_density[(i%5),0:10,1]))
                    sns.kdeplot(x = np.log(lcs_bivariate_density[(i%5),:,0]), y = np.log(lcs_bivariate_density[(i%5),:,1]),
                                ax = ax, color = 'purple', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                sns.kdeplot(x = diffusion_bivariate_densities[(i%5),:,0], y = diffusion_bivariate_densities[(i%5),:,1],
                    ax = ax, color = 'orange', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
                ax.axvline(reference_images[(i%5),matrix_index1[0],matrix_index1[1]], color='red', linestyle = 'dashed')
                ax.axhline(reference_images[(i%5),matrix_index2[0],matrix_index2[1]], color='red', linestyle = 'dashed')
                ax.set_yticks([])
            if((i % 2) == 0):
                ax.set_xticks([-2,0,2,4,6], [-2,0,2,4,6], fontsize = 15)
            else:
                ax.set_xticks([-2,0,2,4,6], [-2,0,2,4,6], fontsize = 15)

    fig.text(x = .38, y = .93, s = "Partially Observed Field", fontsize = 15)
    fig.text(x = .35, y = .62, s = "Conditional Marginal Density", fontsize = 15)
    fig.text(x = .35, y = .34, s = "Conditional Bivariate Density", fontsize = 15)
    plt.tight_layout()
    plt.savefig("figures/conditional_marginal_bivariate_vary_parameters.png")
    plt.clf()



visualize_conditional_marginal_bivariate_density()
