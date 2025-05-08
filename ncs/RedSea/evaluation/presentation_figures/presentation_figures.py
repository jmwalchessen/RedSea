import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches as mpatches
import pandas as pd
import seaborn as sns
import sys
from append_directories import *
RS_folder = append_directory(3)
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from process_red_sea_data import *
from collect_ncs_images import *
import os
from mpl_toolkits.axes_grid1 import ImageGrid
from matplotlib import gridspec

def collect_location_indices():

    location_indices = os.listdir((eval_folder + "/data"))
    location_indices = [int(((location_indices[i]).split("_index_"))[1]) for i in range(len(location_indices))]
    return location_indices

#global mask is (1000,4379)
def apply_global_mask(window_matrix, global_mask, all_boundary_masks, n):
    
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = window_matrix[i,j,2]
            if(location_index != -1):
                mask[i,j] = float(int(global_mask[int(location_index)]) & int(all_boundary_masks[int(location_index),int(n/2),int(n/2)]))

    return mask

#index is assumed to be in i*n+j form where (i,j) is index of matrix
def index_to_spatial_location(minX, maxX, minY, maxY, n, index):

    # create one-dimensional arrays for x and y
    x = np.linspace(minX, maxX, n)
    y = np.linspace(minY, maxY, n)
    # create the mesh based on these arrays
    X, Y = np.meshgrid(x, y)
    X = X.reshape((np.prod(X.shape),1))
    Y = Y.reshape((np.prod(Y.shape),1))
    
    xlocation = (X[index])[0]
    ylocation = (Y[index])[0]
    return (xlocation, ylocation)


def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))

def produce_conditional_ncs_marginal_density(mask, n, missing_index,
                                             ncs_images, ref_image,
                                             figname, boundary_mask):

    nrep = ncs_images.shape[0]
    matrix_missing_index = index_to_matrix_index(missing_index, n)
    generated_marginal_density = ncs_images[:,:,int(matrix_missing_index[0]),int(matrix_missing_index[1])]
    #fig, ax = plt.subplots(1)
    #ax.hist(marginal_disalsotribution, density = True, histtype = 'step', bins = 100)
    fig, axs = plt.subplots(ncols = 3, figsize = (10,4))
    generated_pdd = pd.DataFrame(generated_marginal_density,
                                    columns = None)

    #partially_observed_field = np.multiply(mask.astype(bool), observed_vector.reshape((n,n)))
    mask = mask.astype(float).reshape((n,n))
    axs[0].imshow(ref_image.reshape((n,n)), alpha = mask, vmin = -2, vmax = 6)
    axs[0].plot(matrix_missing_index[1], matrix_missing_index[0], "r+")
    axs[1].imshow(ref_image.reshape((n,n)), alpha = boundary_mask, vmin = -2, vmax = 6)
    axs[1].plot(matrix_missing_index[1], matrix_missing_index[0], "r+")
    sns.kdeplot(data = generated_pdd, palette = ["orange"], ax = axs[2])
    plt.axvline(ref_image[int(matrix_missing_index[0]),int(matrix_missing_index[1])], 
                color='red', linestyle = 'dashed')
    print(ref_image[int(matrix_missing_index[0]),int(matrix_missing_index[1])])
    axs[2].set_title(("Marginal (" + str(nrep) + ")"))
    axs[2].set_xlim(-4,8)
    axs[2].set_ylim(0,1.5)
    #location = index_to_spatial_location(minX, maxX, minY, maxY, n, missing_true_index)
    #rlocation = (round(location[0],2), round(location[1],2))
    #axs[1].set_xlabel("location: " + str(rlocation))
    axs[2].legend(labels = ['NCS'])
    plt.savefig(figname)
    plt.clf()


def produce_location_partial_full_mean_marginal2(location_index, regular_gdf, figname):


    RS_folder = append_directory(3)
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load(RS_folder + "/data/center_latitudes.npy")
    global_mask = np.load(RS_folder + "/data/global_mask_0.05.npy")
    all_boundary_masks = np.load(RS_folder + "/data/all_boundary_masks.npy")
    center_longitude = center_longitudes[location_index]
    center_latitude = center_latitudes[location_index]
    longitude_window = .7
    latitude_window = .7
    date = "1985-01-01"
    cell_size = .1
    n = 20
    residuals_type = "residuals2"
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                     center_latitudes, cell_size, n,
                                                                                     residuals_type)
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima = maxima_and_mask[0]
    boundary_mask = maxima_and_mask[1]
    mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    fig, ax = plt.subplots(nrows = 2, ncols = 3, figsize = (10,4))
    window_gdf = produce_spatial_window(regular_gdf, center_longitude, center_latitude, longitude_window, latitude_window)
    window_gdf.plot(column = date, ax = ax[0,0], markersize = .5, cmap = "viridis")
    im = regular_gdf.boundary.plot(ax=ax[0,0], facecolor="none", edgecolor='grey', markersize = .01)
    ax[0,0].plot(center_longitude,center_latitude, 'ro', markersize = 1.)
    plt.autoscale(False)
    ax[0,0].axis("off")

    ax[0,1].imshow(np.log(maxima[:,:,0]), vmin = -2, vmax = 6, alpha = mask)
    ax[0,2].imshow(np.log(maxima[:,:,0]), vmin = -2, vmax = 6, alpha = boundary_mask)

    file_indices = [0,20,25,30,35,40,45,50,55,60]
    nrep = 50
    padded_n = 24
    ncs_images = collect_ncs_images_with_indices(location_index, file_indices, nrep, padded_n, n)

    missing_indices = np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1))
    random_int = int(np.random.randint(0,320))
    nrep = 500
    marginal_pd = pd.DataFrame(data = (ncs_images.reshape((nrep,n**2)))[:,missing_indices[random_int]],
                               columns = None)
    cond_mean = np.mean(ncs_images, axis = 0)
    ax[1,0].imshow(cond_mean.reshape((n,n)), vmin = -2, vmax = 6, alpha = boundary_mask)
    sns.kdeplot(data = marginal_pd, palette = ["orange"], ax = ax[1,1])
    ax[1,1].axvline((np.log(maxima[:,:,0]).flatten())[missing_indices[random_int]], 
                color='red', linestyle = 'dashed')
    ax[1,1].legend(labels = ['NCS'])
    ax[1,1].set_xlim(-2,6)
    
    random_int = int(np.random.randint(0,320))
    marginal_pd = pd.DataFrame(data = ((ncs_images.reshape((nrep,n**2)))[:,missing_indices[random_int]]).reshape((nrep)),
                               columns = None)
    print(marginal_pd)
    sns.kdeplot(data = marginal_pd, palette = ["orange"], ax = ax[1,2])
    ax[1,2].axvline((np.log(maxima[:,:,0]).flatten())[missing_indices[random_int]], 
                color='red', linestyle = 'dashed')
    ax[1,2].legend(labels = ['NCS'])
    ax[1,2].set_xlim(-2,6)

    plt.savefig(figname)
    plt.clf()


def produce_location_partial_full_mean_marginal21(location_index, regular_gdf, figname):


    RS_folder = append_directory(3)
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load(RS_folder + "/data/center_latitudes.npy")
    global_mask = np.load(RS_folder + "/data/global_mask_0.05.npy")
    all_boundary_masks = np.load(RS_folder + "/data/all_boundary_masks.npy")
    center_longitude = center_longitudes[location_index]
    center_latitude = center_latitudes[location_index]
    longitude_window = .7
    latitude_window = .7
    date = "1985-01-01"
    cell_size = .1
    n = 20
    residuals_type = "residuals2"
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                     center_latitudes, cell_size, n,
                                                                                     residuals_type)
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima = maxima_and_mask[0]
    boundary_mask = maxima_and_mask[1]
    mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)

    fig = plt.figure(figsize=(10,4))
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 nrows_ncols=(2, 3),  # creates 2x2 grid of Axes
                 axes_pad=0.1,  # pad between Axes in inch.
                 cbar_mode="each"
                 )
    for i, ax in enumerate(grid):
        if(i == 0):

            window_gdf = produce_spatial_window(regular_gdf, center_longitude, center_latitude, longitude_window, latitude_window)
            window_gdf.plot(column = date, ax = ax, markersize = .5, cmap = "viridis")
            im = regular_gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
            ax.plot(center_longitude,center_latitude, 'ro', markersize = 1.)
            plt.autoscale(False)
            ax.axis("off")

        if(i == 1):
            ax.imshow(np.log(maxima[:,:,0]), vmin = -2, vmax = 6, alpha = mask)
        
        if(i == 2):
            ax.imshow(np.log(maxima[:,:,0]), vmin = -2, vmax = 6, alpha = boundary_mask)

        if(i == 3):
            file_indices = [0,20,25,30,35,40,45,50,55,60]
            nrep = 50
            padded_n = 24
            ncs_images = collect_ncs_images_with_indices(location_index, file_indices, nrep, padded_n, n)
        
        if(i == 4):
            cond_mean = np.mean(ncs_images, axis = 0)
            ax.imshow(cond_mean.reshape((n,n)), vmin = -2, vmax = 6, alpha = boundary_mask)

        if(i == 5):
            missing_indices = np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1))
            random_int = int(np.random.randint(0,320))
            nrep = 500
            marginal_pd = pd.DataFrame(data = (ncs_images.reshape((nrep,n**2)))[:,missing_indices[random_int]],
                                    columns = None)
            sns.kdeplot(data = marginal_pd, palette = ["orange"], ax = ax)
            ax.axvline((np.log(maxima[:,:,0]).flatten())[missing_indices[random_int]], 
                        color='red', linestyle = 'dashed')
            ax.legend(labels = ['NCS'])
            ax.set_xlim(-2,6)

        if(i == 6):
            missing_indices = np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1))
            random_int = int(np.random.randint(0,320))
            marginal_pd = pd.DataFrame(data = ((ncs_images.reshape((nrep,n**2)))[:,missing_indices[random_int]]).reshape((nrep)),
                                    columns = None)
            sns.kdeplot(data = marginal_pd, palette = ["orange"], ax = ax)
            ax.axvline((np.log(maxima[:,:,0]).flatten())[missing_indices[random_int]], 
                        color='red', linestyle = 'dashed')
            ax.legend(labels = ['NCS'])
            ax.set_xlim(-2,6)

    plt.savefig(figname)
    plt.clf()



def produce_location_partial_full_mean_marginal22(location_index, regular_gdf, figname):


    RS_folder = append_directory(3)
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load(RS_folder + "/data/center_latitudes.npy")
    global_mask = np.load(RS_folder + "/data/global_mask_0.05.npy")
    all_boundary_masks = np.load(RS_folder + "/data/all_boundary_masks.npy")
    center_longitude = center_longitudes[location_index]
    center_latitude = center_latitudes[location_index]
    longitude_window = .7
    latitude_window = .7
    date = "1985-01-01"
    cell_size = .1
    n = 20
    residuals_type = "residuals2"
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                     center_latitudes, cell_size, n,
                                                                                     residuals_type)
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima = maxima_and_mask[0]
    boundary_mask = maxima_and_mask[1]
    mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    missing_indices = np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1))
    random_int1 = int(np.random.randint(0,320))
    random_int2 = int(np.random.randint(0,320))
    matrix_index1 = index_to_matrix_index(missing_indices[random_int1], n)
    matrix_index2= index_to_matrix_index(missing_indices[random_int2], n)

    fig = plt.figure()
    # set height of each subplot as 8
    fig.set_figheight(6)
 
    # set width of each subplot as 8
    fig.set_figwidth(10)
    spec = gridspec.GridSpec(ncols=3, nrows=2,
                         width_ratios=[1,1,1], wspace=0.3,
                         hspace=0.25, height_ratios=[1,1])
    for i in range(6):
        ax = fig.add_subplot(spec[i])
        if(i == 0):
            window_gdf = produce_spatial_window(regular_gdf, center_longitude, center_latitude, longitude_window, latitude_window)
            window_gdf.plot(column = date, ax = ax, markersize = 1., cmap = "viridis")
            im = regular_gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
            ax.plot(center_longitude,center_latitude, 'ro', markersize = 3.)
            plt.autoscale(False)
            ax.axis("off")

        if(i == 1):
            ax.imshow(np.log(maxima[:,:,0]), vmin = -2, vmax = 6, alpha = mask)
            ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
            ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
            ax.plot(matrix_index1[1], matrix_index1[0], "r*", markersize = 10, linewidth = 20)
            ax.plot(matrix_index2[1], matrix_index2[0], "r*", markersize = 10, linewidth = 20)
        
        if(i == 2):
            ax.imshow(np.log(maxima[:,:,0]), vmin = -2, vmax = 6, alpha = boundary_mask)
            ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
            ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
            ax.plot(matrix_index1[1], matrix_index1[0], "r*", markersize = 10, linewidth = 20)
            ax.plot(matrix_index2[1], matrix_index2[0], "r*", markersize = 10, linewidth = 20)

        if(i == 3):
            file_indices = [0,20,25,30,35,40,45,50,55,60]
            nrep = 50
            padded_n = 24
            ncs_images = collect_ncs_images_with_indices(location_index, file_indices, nrep, padded_n, n)
            cond_mean = np.mean(ncs_images, axis = 0)
            ax.imshow(cond_mean.reshape((n,n)), vmin = -2, vmax = 6, alpha = boundary_mask)
            ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
            ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))

        if(i == 4):
            br_images = np.load("br_images.npy")
            nrep = 500
            marginal_pd = pd.DataFrame(data = (ncs_images.reshape((nrep,n**2)))[:,missing_indices[random_int1]],
                                    columns = None)
            sns.kdeplot(data = marginal_pd, palette = ["orange"], ax = ax)
            unconditional_marginal_pd = pd.DataFrame(data = (np.log(br_images))[:,missing_indices[random_int1]],
                                    columns = None)
            sns.kdeplot(data = unconditional_marginal_pd, palette = ["red"], ax = ax)
            ax.axvline((np.log(maxima[:,:,0]).flatten())[missing_indices[random_int1]], 
                        color='red', linestyle = 'dashed')
            ax.legend(labels = ['NCS', 'Uncond'])
            ax.set_xlim(-2,6)
            ax.set_ylim(0,1.5)

        if(i == 5):
            missing_indices = np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1))
            marginal_pd = pd.DataFrame(data = ((ncs_images.reshape((nrep,n**2)))[:,missing_indices[random_int2]]).reshape((nrep)),
                                    columns = None)
            sns.kdeplot(data = marginal_pd, palette = ["orange"], ax = ax)
            ax.axvline((np.log(maxima[:,:,0]).flatten())[missing_indices[random_int2]], 
                        color='red', linestyle = 'dashed')
            unconditional_marginal_pd = pd.DataFrame(data = (np.log(br_images))[:,missing_indices[random_int2]],
                                    columns = None)
            sns.kdeplot(data = unconditional_marginal_pd, palette = ["red"], ax = ax)
            ax.legend(labels = ['NCS', "Uncond"])
            ax.set_xlim(-2,6)
            ax.set_ylim(0,1.5)

    plt.savefig(figname)
    plt.clf()



location_indices = [1271,1319,1381,1443,1503, 1909,1956,1856,1901,1784,1552,1663,1728,1841,2027,1847,2016,1971,1906]
cell_size = .1
data_type = "residuals2"
for location_index in location_indices:
    figname = "figures/redsea_location_" + str(location_index) + ".png"
    regular_gdf = create_regular_grid_gdf(cell_size, data_type)
    produce_location_partial_full_mean_marginal22(location_index, regular_gdf, figname)