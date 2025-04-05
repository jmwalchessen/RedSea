import numpy as np
from append_directories import *
from mpl_toolkits.axes_grid1 import ImageGrid
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import gridspec
import pandas as pd
from matplotlib import patches as mpatches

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

def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))


#visualize 7 observed fcs with ranges 1,2,3,4,5 and unconditional marginal and bivariate densities on border
def visualize_unconditional_true_and_ncs_marginal_bivariate_density(missing_indices,
                                                                   missing_indices1, missing_indices2,
                                                                   figname, model_version):
    
    nrep = 4000
    n = 20
    cell_size = .1
    padded_n = 24
    evaluation_folder = append_directory(2)
    mb_folder = (evaluation_folder + "/marginals_and_bivariates")
    range_values = [.55,.55,.75,.95,.95]
    smooth_values = [1.55,1.95,1.75,1.55,1.95]
    ncs_images = np.zeros((len(range_values),nrep,n,n))
    ncs_bivariate_density = np.zeros((5,nrep,2))
    ncs_marginal_density = np.zeros((len(range_values),nrep))
    true_images = np.zeros((len(range_values),nrep,n,n))
    true_bivariate_density = np.zeros((5,nrep,2))
    true_marginal_density = np.zeros((len(range_values),nrep))
    ps = [.01,.1]

    for i in range(0,5):

        missing_index = missing_indices[i]
        matrix_missing_index = index_to_matrix_index(missing_index, n)
        missing_index1 = missing_indices1[i]
        matrix_missing_index1 = index_to_matrix_index(missing_index1, n)
        missing_index2 = missing_indices2[i]
        matrix_missing_index2 = index_to_matrix_index(missing_index2, n)
        ncs_images[i,:,:,:] = (process_ncs(load_unconditional_ncs(model_version, range_values[i], smooth_values[i], ps[0], ps[1], nrep), n, padded_n)).reshape((nrep,n,n))
        ncs_marginal_density[i,:] = ncs_images[i,:,matrix_missing_index[0],matrix_missing_index[1]]
        ncs_bivariate_density[i,:,:] = np.concatenate([ncs_images[i,:,matrix_missing_index1[0],matrix_missing_index1[1]].reshape((nrep,1)),
                                                    ncs_images[i,:,matrix_missing_index2[0],matrix_missing_index2[1]].reshape((nrep,1))],
                                                    axis = 1)
        true_images[i,:,:,:] = (load_unconditional_true(range_values[i], smooth_values[i], n, cell_size)).reshape((nrep,n,n))
        true_marginal_density[i,:] = true_images[i,:,matrix_missing_index[0],matrix_missing_index[1]]
        true_bivariate_density[i,:,:] = np.concatenate([true_images[i,:,matrix_missing_index1[0],matrix_missing_index1[1]].reshape((nrep,1)),
                                                    true_images[i,:,matrix_missing_index2[0],matrix_missing_index2[1]].reshape((nrep,1))],
                                                    axis = 1)

#fig, axs = plt.subplots(ncols = 5, nrows = 2, figsize = (9,2.5))
    fig = plt.figure()
    # set height of each subplot as 8
    fig.set_figheight(6)
 
    # set width of each subplot as 8
    fig.set_figwidth(10)
    spec = gridspec.GridSpec(ncols=5, nrows=3,
                         width_ratios=[1,1,1,1,1], wspace=0.1,
                         hspace=0.25, height_ratios=[1, 1, 1])

    for i in range(0, 15):
        ax = fig.add_subplot(spec[i])
        if(i < 5):
            matrix_index = index_to_matrix_index(missing_indices[i], n)
            matrix_index1 = index_to_matrix_index(missing_indices1[i], n)
            matrix_index2 = index_to_matrix_index(missing_indices2[i], n)
            ax.plot(matrix_index1[1], matrix_index1[0], "r*", markersize = 6, linewidth = 20)
            ax.plot(matrix_index2[1], matrix_index2[0], "r*", markersize = 6, linewidth = 20)
            ax.plot(matrix_index[1], matrix_index[0], "rP", markersize = 6, linewidth = 20)
            if(i == 0):
                ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0,.5,1.,1.5,2.]))
            else:
                ax.set_yticks([])
            ax.set_xticks(ticks = [0, 8, 16, 24, 31], labels = np.array([-10,-5,0,5,10]))
        elif(i < 10):
            matrix_index = index_to_matrix_index(missing_indices[i%5], n)
            matrix_index1 = index_to_matrix_index(missing_indices1[i%5], n)
            matrix_index2 = index_to_matrix_index(missing_indices2[i%5], n)
            sns.kdeplot(ncs_marginal_density[(i % 5),:], ax = ax, color = 'orange')
            sns.kdeplot(true_marginal_density[(i % 5),:], ax = ax, color = 'blue', linestyle = "--")
            ax.set_xlim([-2,6])
            ax.set_ylim([0,1.75])
            ax.set_ylabel("")
            #if(i == 5):
                #ax.set_yticks([0.,.5,1.,1.5], [0.,.5,1.,1.5])
            #else:
                #ax.set_yticks([])
            #ax.set_xticks([-2,0,2,4,6], [-2,0,2,4,6])
            ax.legend(labels = ['NCS', 'true'], fontsize = 7)
        else:
            matrix_index1 = index_to_matrix_index(missing_indices1[(i%5)], n)
            matrix_index2 = index_to_matrix_index(missing_indices2[(i%5)], n)
            sns.kdeplot(x = ncs_bivariate_density[(i%5),:,0], y = ncs_bivariate_density[(i%5),:,1],
                    ax = ax, color = 'orange', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
            sns.kdeplot(x = true_bivariate_density[(i%5),:,0], y = true_bivariate_density[(i%5),:,1],
                    ax = ax, color = 'blue', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
            ax.set_xlim([-2,6])
            ax.set_ylim([-2,6])
            ax.set_ylabel("")
            #if(i == 10):
                #ax.set_yticks([-2,0,2,4,6], [-2,0,2,4,6])
            #else:
                #ax.set_yticks([])
            #ax.set_xticks([-2,0,2,4,6], [-2,0,2,4,6])
            purple_patch = mpatches.Patch(color='orange')
            orange_patch = mpatches.Patch(color='blue')
            ax.legend(handles = [purple_patch, orange_patch], labels = ['NCS', 'true'], fontsize = 4)

    plt.savefig(figname)
    plt.clf()


def visualize_unconditional_true_and_ncs_marginal_densities():

    nrep = 4000
    n = 20
    model_version = "model1"
    cell_size = .1
    padded_n = 24
    figure_folder = ("figures/unconditional/" + model_version)
    range_values = [.55,.55,.75,.95,.95]
    smooth_values = [1.55,1.95,1.75,1.55,1.95]
    ncs_images = np.zeros((len(range_values),nrep,n,n))
    true_images = np.zeros((len(range_values),nrep,n,n))
    ps = [.01,.1]
    missing_indices = [i for i in range(0,n**2,7)]
    for i in range(0,5):
        ncs_images[i,:,:,:] = (process_ncs(load_unconditional_ncs(model_version, range_values[i], smooth_values[i], ps[0], ps[1], nrep), n, padded_n)).reshape((nrep,n,n))
        true_images[i,:,:,:] = (load_unconditional_true(range_values[i], smooth_values[i], n, cell_size)).reshape((nrep,n,n))

    for i,range_value in enumerate(range_values):
        for j in range(len(missing_indices)):
            figname = (figure_folder + "/marginal/ref_image" + str(i) + "/brown_resnick_range_" + str(range_value) + "_smooth_" + str(smooth_values[i]) + "_" + str(missing_indices[j]) + ".png")
            fig, ax = plt.subplots()
            matrix_index = index_to_matrix_index(missing_indices[j], n)
            ncs_marginal = ncs_images[(i%5),:,matrix_index[0],matrix_index[1]]
            true_marginal = true_images[(i%5),:,matrix_index[0],matrix_index[1]]
            sns.kdeplot(ncs_marginal, ax = ax, color = 'orange')
            sns.kdeplot(true_marginal, ax = ax, color = 'blue', linestyle = "--")
            ax.set_xlim(-2,6)
            ax.set_ylim(0.,1.)
            plt.savefig(figname)
            plt.clf()

def visualize_unconditional_true_and_ncs_bivariate_densities():

    nrep = 4000
    n = 20
    model_version = "model1"
    figure_folder = "figures/unconditional/" + model_version
    cell_size = .1
    padded_n = 24
    range_values = [.55,.55,.75,.95,.95]
    smooth_values = [1.55,1.95,1.75,1.55,1.95]
    ncs_images = np.zeros((len(range_values),nrep,n,n))
    true_images = np.zeros((len(range_values),nrep,n,n))
    ps = [.01,.1]
    missing_indices1 = (np.random.randint(0, n**2, 50)).tolist()
    missing_indices2 = (np.random.randint(0, n**2, 50)).tolist()

    for i in range(0,5):
        ncs_images[i,:,:,:] = (process_ncs(load_unconditional_ncs(model_version, range_values[i], smooth_values[i], ps[0], ps[1], nrep), n, padded_n)).reshape((nrep,n,n))
        true_images[i,:,:,:] = (load_unconditional_true(range_values[i], smooth_values[i], n, cell_size)).reshape((nrep,n,n))


    for i,range_value in enumerate(range_values):
        for j in range(len(missing_indices1)):
            figname = (figure_folder + "/bivariate/ref_image" + str(i) + "/brown_resnick_range_" + str(range_value) + "_smooth_" + 
                       str(smooth_values[i]) + "_" + str(missing_indices1[j]) + "_" + str(missing_indices2[j]) + ".png")
            fig, ax = plt.subplots()
            matrix_index1 = index_to_matrix_index(missing_indices1[j], n)
            matrix_index2 = index_to_matrix_index(missing_indices2[j], n)
            true_bivariate = np.concatenate([true_images[(i%5),:,matrix_index1[0],matrix_index1[1]].reshape((nrep,1)),
                            true_images[i,:,matrix_index2[0],matrix_index2[1]].reshape((nrep,1))],
                            axis = 1)
            ncs_bivariate = np.concatenate([ncs_images[(i%5),:,matrix_index1[0],matrix_index1[1]].reshape((nrep,1)),
                            ncs_images[i,:,matrix_index2[0],matrix_index2[1]].reshape((nrep,1))],
                            axis = 1)
            sns.kdeplot(x = ncs_bivariate[:,0], y = ncs_bivariate[:,1],
                    ax = ax, color = 'orange', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
            sns.kdeplot(x = true_bivariate[:,0], y = true_bivariate[:,1],
                    ax = ax, color = 'blue', levels = [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99], alpha = .5)
            ax.set_xlim(-2,6)
            ax.set_ylim(-2,6)
            plt.savefig(figname)
            plt.clf()

def visualize_unconditional_true_and_ncs_marginal_bivariate_density_with_variables():

    missing_indices = [100,345,209,289,56]
    missing_indices1 = [293,123,347,78,378]
    missing_indices2 = [20,179,384,150,234]
    model_version = "model1"
    figname = "figures/unconditional/" + model_version + "/unconditional_true_and_ncs_marginal_bivariate_densities.png"
    visualize_unconditional_true_and_ncs_marginal_bivariate_density(missing_indices,
                                                                    missing_indices1, missing_indices2,
                                                                    figname, model_version)
    

visualize_unconditional_true_and_ncs_bivariate_densities()