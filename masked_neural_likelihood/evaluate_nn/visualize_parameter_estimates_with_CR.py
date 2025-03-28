import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as patch_polygon
from append_directories import *
from process_red_sea_data import *

local_folder = append_directory(2)

def produce_neural_likelihood_confidence_region(neural_likelihood_surface, possible_ranges, possible_smooths, C):

    max_field_value = np.max(neural_likelihood_surface)
    field_difference = 2*(max_field_value - neural_likelihood_surface)
    confidence_grid = np.where(field_difference <= C, 1, 0)

    smooth_values = []
    range_values = []
    
    for i in range(0, confidence_grid.shape[0]):
        if(np.array(np.where((confidence_grid[i,:]) == 1)).any()):
            max_val = (np.array(np.where((confidence_grid[i,:]) == 1))).max()
            smooth_values.append(possible_smooths[i])
            range_values.append(possible_ranges[max_val])

    for i in range((confidence_grid.shape[0] - 1), 0, -1):
        if(np.array(np.where((confidence_grid[i,:]) == 1)).any()):
            min_val = (np.array(np.where((confidence_grid[i,:]) == 1))).min()
            smooth_values.append(possible_smooths[i])
            range_values.append(possible_ranges[min_val])

    confidence_region = np.zeros((len(smooth_values),2))
    confidence_region[:,0] = range_values
    confidence_region[:,1] = smooth_values

    return confidence_region


def produce_neural_confidence_region_surface(neural_likelihood_surface, possible_ranges, possible_smooths, C, 
                                             location_index, constant, n, version):

    image_name = str(n) + "_by_" + str(n)
    confidence_region = produce_neural_likelihood_confidence_region(neural_likelihood_surface, possible_ranges, possible_smooths, C)
    polygon_figure = patch_polygon(confidence_region, facecolor = "none", edgecolor = "black", linewidth = 5)
    fig, ax = plt.subplots(figsize = (10,10))
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, 2, 40)
    X, Y = np.meshgrid(x, y)
    neural_likelihood_surface[neural_likelihood_surface == np.inf] == np.min(neural_likelihood_surface[neural_likelihood_surface != np.inf])
    Z = np.log(neural_likelihood_surface)
    Z = Z.reshape((40, 40))
    max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
    max_range = possible_ranges[max_indices[0]]
    max_smooth = possible_smooths[max_indices[1]]
    cp = ax.contourf(X, Y, Z, vmin = (np.amax(Z) -constant), vmax = np.amax(Z), levels = 12000)
    ax.add_patch(polygon_figure)
    ax.scatter(max_smooth, max_range, s = 600, marker = "o", c= "red")
    legend_elements = [Line2D([0], [0], marker='*', color='w', label='True',
                          markerfacecolor='black', markersize=40), 
                          Line2D([0], [0], marker='o', color='w', label='Estimate',
                          markerfacecolor='red', markersize=30), Line2D([0], [0], marker='_', color='black', label='95% CR',
                          markerfacecolor='none', markersize=40, linewidth = 8)]
    ax.legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="25")
    ax.set_xlabel("smooth", fontsize = 40)
    ax.set_ylabel("range", fontsize = 40)
    plt.yticks(fontsize=20)
    plt.xticks(fontsize =20)
    plt.title("Neural Likelihood", fontsize = 45)
    plt.tight_layout()
    fig_name = (local_folder + 
                "/evaluate_nn/visualizations/" + image_name + "/" + version + "/RedSea/CR/uncalibrated_neural_likelihood_confidence_region_95_smooth_location_" + str(location_index) + ".png")
    plt.savefig(fig_name)


def produce_maxima_and_cr_surface(image, neural_likelihood_surface, possible_ranges,
                                  possible_smooths, C, location_index, constant, n, version,
                                  year_index):
    

    image_name = str(n) + "_by_" + str(n)
    confidence_region = produce_neural_likelihood_confidence_region(neural_likelihood_surface, possible_ranges, possible_smooths, C)
    polygon_figure = patch_polygon(confidence_region, facecolor = "none", edgecolor = "black", linewidth = 5)
    fig, ax = plt.subplots(figsize = (10,5), nrows = 1, ncols = 2)
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, 2, 40)
    X, Y = np.meshgrid(x, y)
    ax[0].imshow(image, vmin = -2, vmax = 6)
    Z = neural_likelihood_surface
    Z = Z.reshape((40, 40))
    max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
    max_range = possible_ranges[int(max_indices[0])]
    max_smooth = possible_smooths[int(max_indices[1])]
    cp = ax[1].contourf(X, Y, Z, vmin = (np.amax(Z) -constant), vmax = np.amax(Z), levels = 12000)
    ax[1].add_patch(polygon_figure)
    ax[1].scatter(max_smooth, max_range, s = 200, marker = "o", c= "red")
    legend_elements = [Line2D([0], [0], marker='*', color='w', label='True',
                          markerfacecolor='black', markersize=5), 
                          Line2D([0], [0], marker='o', color='w', label='Estimate',
                          markerfacecolor='red', markersize=5), Line2D([0], [0], marker='_', color='black', label='95% CR',
                          markerfacecolor='none', markersize=5, linewidth = 8)]
    ax[1].legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="10")
    ax[1].set_xlabel("smooth", fontsize = 10)
    ax[1].set_ylabel("range", fontsize = 10)
    plt.yticks(fontsize=10)
    plt.xticks(fontsize = 10)
    plt.title("Neural Likelihood", fontsize = 10)
    plt.tight_layout()
    fig_name = (local_folder + 
                "/evaluate_nn/visualizations/" + image_name + "/" + version + "/RedSea/CR/uncalibrated_neural_likelihood_confidence_region_95_year_" + str(year_index) + "_location_" + str(location_index) + ".png")
    plt.savefig(fig_name)


def produce_maxima_and_cr_surface_with_variables():

    C = 5.99
    constant = 10
    increment = .05
    m = 40
    n = 20
    image_name = str(n) + "_by_" + str(n)
    centers = return_all_centers()
    number_of_locations = len(centers[0])
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    cell_size = .1
    residuals_type = "residuals2"
    date_type = "yearly"
    version = "model1"
    year_index = 0
    possible_ranges = [round(increment*i,2) for i in range(m)]
    possible_smooths = [round(increment*i,2) for i in range(m)]
    for location_index in range(number_of_locations):
        imageswindow = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
        images = imageswindow[0]
        image = np.log(images[:,:,year_index])
        image[np.isnan(image)] = -2
        nl_surfaces = np.load((local_folder + "/evaluate_nn/data/one_tenth/" + image_name + "/" + version + "/gumbel_transformed_" + date_type + "_maxima_" + residuals_type + "_nl_surfaces_location_" + str(location_index) + ".npy"))
        nl_surface = nl_surfaces[year_index,:,:]
        nl_surfaces[np.isnan(nl_surfaces)] = np.min(nl_surfaces[np.isnan(nl_surfaces)==False])
        produce_maxima_and_cr_surface(image, nl_surface, possible_ranges,
                                  possible_smooths, C, location_index, constant, n, version,
                                  year_index)
        


#assume 3 by 3 (1 realization, 1 combined, 7 single)
def produce_multiple_single_nl_surfaces_and_multi_nl_surfaces(image, nl_surfaces, multi_nl_surface, year_indices, possible_ranges, possible_smooths,
                                                              C, location_index, constant, n, version, year_index):

    image_name = str(n) + "_by_" + str(n)
    m = 40
    cr_regions = np.zeros((7,m,m))
    polygon_figures = []
    for i in range(7):
        confidence_region = produce_neural_likelihood_confidence_region(nl_surfaces[i,:,:], possible_ranges, possible_smooths, C)
        polygon_figures.append(patch_polygon(confidence_region, facecolor = "none", edgecolor = "black", linewidth = 5))
    fig, ax = plt.subplots(figsize = (20,20), nrows = 3, ncols = 3)
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, 2, 40)
    X, Y = np.meshgrid(x, y)
    for i in range(7):
        Z = nl_surfaces[i,:,:]
        Z[np.isnan(Z)] = np.min(Z[np.isnan(Z) == False])
        Z = Z.reshape((40, 40))
        max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
        max_range = possible_ranges[int(max_indices[0])]
        max_smooth = possible_smooths[int(max_indices[1])]
        cp = ax[int(i/3),int(i%3)].contourf(X, Y, Z, vmin = (np.amax(Z) -constant), vmax = np.amax(Z), levels = 12000)
        ax[int(i/3),int(i%3)].add_patch(polygon_figures[i])
        ax[int(i/3),int(i%3)].scatter(max_smooth, max_range, s = 200, marker = "o", c= "red")
        legend_elements = [Line2D([0], [0], marker='*', color='w', label='True',
                            markerfacecolor='black', markersize=5), 
                            Line2D([0], [0], marker='o', color='w', label='Estimate',
                            markerfacecolor='red', markersize=5), Line2D([0], [0], marker='_', color='black', label='95% CR',
                            markerfacecolor='none', markersize=5, linewidth = 8)]
        ax[int(i/3),int(i%3)].legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="10")
        ax[int(i/3),int(i%3)].set_xlabel("smooth", fontsize = 10)
        ax[int(i/3),int(i%3)].set_ylabel("range", fontsize = 10)
        plt.yticks(fontsize=10)
        plt.xticks(fontsize = 10)
        plt.title(("Neural Likelihood " + str(year_indices[i])), fontsize = 10)

    ax[2,1].imshow(image, vmin = -2, vmax = 6)

    #multi
    
    Z = multi_nl_surface
    confidence_region = produce_neural_likelihood_confidence_region(multi_nl_surface, possible_ranges, possible_smooths, C)
    polygon_figure = patch_polygon(confidence_region, facecolor = "none", edgecolor = "black", linewidth = 5)
    Z[np.isnan(Z)] = np.min(Z[np.isnan(Z) == False])
    Z = Z.reshape((40, 40))
    max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
    max_range = possible_ranges[int(max_indices[0])]
    max_smooth = possible_smooths[int(max_indices[1])]
    cp = ax[2,2].contourf(X, Y, Z, vmin = (np.amax(Z) - 5*constant), vmax = np.amax(Z), levels = 12000)
    ax[2,2].scatter(max_smooth, max_range, s = 200, marker = "o", c= "red")
    ax[2,2].add_patch(polygon_figure)
    legend_elements = [Line2D([0], [0], marker='*', color='w', label='True',
                        markerfacecolor='black', markersize=5), 
                        Line2D([0], [0], marker='o', color='w', label='Estimate',
                        markerfacecolor='red', markersize=5), Line2D([0], [0], marker='_', color='black', label='95% CR',
                        markerfacecolor='none', markersize=5, linewidth = 8)]
    ax[2,2].legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="10")
    ax[2,2].set_xlabel("smooth", fontsize = 10)
    ax[2,2].set_ylabel("range", fontsize = 10)
    plt.yticks(fontsize=10)
    plt.xticks(fontsize = 10)
    plt.title("Multi Neural Likelihood", fontsize = 10)
    
    plt.tight_layout()
    fig_name = (local_folder + 
                "/evaluate_nn/visualizations/" + image_name + "/" + version + "/RedSea/CR/uncalibrated_neural_likelihood_confidence_region_95_year_" + str(year_index) + "_location_" + str(location_index) + ".png")
    plt.savefig(fig_name)


def produce_multiple_single_nl_surfaces_and_multi_nl_surfaces_with_variables():
    
    c = 5.99
    constant = 10
    increment = .05
    m = 40
    n = 20
    year_indices = [i for i in range(0,31,5)]
    image_name = str(n) + "_by_" + str(n)
    centers = return_all_centers()
    number_of_locations = len(centers[0])
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    cell_size = .1
    residuals_type = "residuals2"
    date_type = "yearly"
    version = "model1"
    year_index = 0
    possible_ranges = [round(increment*i,2) for i in range(m)]
    possible_smooths = [round(increment*i,2) for i in range(m)]
    for location_index in range(0,number_of_locations,100):
        imageswindow = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
        images = imageswindow[0]
        image = np.log(images[:,:,year_index])
        image[np.isnan(image)] = -2
        nl_surfaces = np.log(np.load((local_folder + "/evaluate_nn/data/one_tenth/" + image_name + "/" + version + "/gumbel_transformed_" + date_type + "_maxima_" + residuals_type + "_nl_surfaces_location_" + str(location_index) + ".npy")))
        nl_surfaces[np.isnan(nl_surfaces)] = np.min(nl_surfaces[np.isnan(nl_surfaces)==False])
        nl_surfaces[np.isinf(nl_surfaces)] = np.min(nl_surfaces[np.isinf(nl_surfaces)==False])
        nl_surface = nl_surfaces[year_index,:,:]
        multi_nl_surface = np.sum(nl_surfaces, axis = 0)
        produce_maxima_and_cr_surface(image, nl_surface, possible_ranges,
                                  possible_smooths, c, location_index, constant, n, version,
                                  year_index)

        produce_multiple_single_nl_surfaces_and_multi_nl_surfaces(image, nl_surfaces[year_indices,:,:], multi_nl_surface, year_indices, possible_ranges, possible_smooths,
                                                                  c, location_index, constant, n, version, year_index)
        

produce_multiple_single_nl_surfaces_and_multi_nl_surfaces_with_variables()