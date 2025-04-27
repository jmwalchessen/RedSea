import numpy as np
import torch as th
import matplotlib.pyplot as plt
from append_directories import *
eval_folder = append_directory(2)
RS_folder = append_directory(3)
sys.path.append(eval_folder)
from process_red_sea_data import *
from collect_ncs_images import *
import seaborn as sns

def collect_location_indices():

    location_indices = os.listdir((eval_folder + "/data"))
    location_indices = [int(((location_indices[i]).split("_index_"))[1]) for i in range(len(location_indices))]
    return location_indices

def apply_global_mask(window_matrix, global_mask, all_boundary_masks, n):
    
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = window_matrix[i,j,2]
            if(location_index != -1):
                mask[i,j] = float(int(global_mask[int(location_index)]) & int(all_boundary_masks[int(location_index),int(n/2),int(n/2)]))

    return mask

def is_exceedance(location_index, global_mask, center_longitudes, center_latitudes, residuals_type,
                  cell_size, n, all_boundary_masks, year_index, exceedance_level):
    

    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                     center_latitudes, cell_size, n,
                                                                                     residuals_type)
    maxima = (maxima_and_mask[0])[:,:,year_index]

    mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)

    partially_obs_field = np.multiply(np.log(maxima), mask)
    if(np.any(partially_obs_field.flatten() > exceedance_level)):
        return True
    else:
        return False
    

def return_exceedance_regions_per_location(location_index, global_mask, center_longitudes, center_latitudes, residuals_type,
                  cell_size, n, all_boundary_masks, year_index, exceedance_level):
    
    file_indices = [0,20,25,30,35,40,45,50,55,60]
    padded_n = 24
    ncs_file = "ncs_model2_mean_nl"
    
    exceedance_value = is_exceedance(location_index, global_mask, center_longitudes, center_latitudes, residuals_type,
                  cell_size, n, all_boundary_masks, year_index, exceedance_level)
    if(exceedance_value == True):
        ncs_images = collect_ncs_images_via_indices(location_index, file_indices, ncs_file, padded_n, n)
        exceedance_regions = (ncs_images > exceedance_level)
        return exceedance_regions
    else:
        return None
    

#show maxima (full), maxima (partial), ncs ER
def visualize_exceedance_region(maxima, mask, boundary_mask, ex_regions, exceedance_areas, irep, ncs_images, n, year_index, figname):

    fig,ax = plt.subplots(nrows = 1, ncols = 4, figsize = (10,4))
    ex_image = np.multiply(((ex_regions[irep,:,:,:]).astype("int")).astype("float"), ncs_images[irep,:,:,:])
    ax[0].imshow(np.log(maxima[:,:,year_index]), vmin = -2, vmax = 6, alpha = boundary_mask)
    ax[1].imshow(np.log(maxima[:,:,year_index]), vmin = -2, vmax = 6, alpha = mask)
    ax[2].imshow(ex_image.reshape((n,n)))
    df = pd.DataFrame(exceedance_areas, columns = None)
    sns.kdeplot(df, palette = ["orange"], ax = ax[3])
    ax[2].legend(labels = ['NCS'])
    plt.savefig(figname)
    plt.clf()

def produce_exceedance_regions_with_variables(exceedance_level):


    location_indices = collect_location_indices()
    n = 20
    padded_n = 24
    nrep = 500
    number_of_locations = 4397
    cell_size = .1
    file_indices = [0,20,25,30,35,40,45,50,55,60]
    residuals_type = "residuals2"
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    year_index = 0
    exceedance_regions = np.zeros((number_of_locations,nrep,1,n,n))
    for location_index in location_indices:


        ex_regions = return_exceedance_regions_per_location(location_index, global_mask, center_longitudes,
                                                           center_latitudes, residuals_type, cell_size, n,
                                                           all_boundary_masks, year_index, exceedance_level)
        if(isinstance(ex_regions, type(np.zeros((1))))):
            exceedance_regions[location_index,:,:,:] = ex_regions
            ex_areas = produce_conditional_exceedance_region_area_distribution_per_location(ex_regions)
            irep = 0
            ncs_file = "ncs_model2_mean_nl"
            maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes, center_latitudes,
                                                                                             cell_size, n, residuals_type)
            maxima = maxima_and_mask[0]
            window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes,
                                                 cell_size, n)
            mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
            boundary_mask = all_boundary_masks[location_index,:,:]
            ncs_images = collect_ncs_images_via_indices(location_index, file_indices, ncs_file, padded_n, n)
            figname = "visualizations/exceedance_level_" + str(exceedance_level) + "_location_" + str(location_index) + ".png"
            visualize_exceedance_region(maxima, mask, boundary_mask, ex_regions, ex_areas, irep, ncs_images, n, year_index, figname)
    
    return exceedance_regions




def produce_conditional_exceedance_region_area_distribution_per_location(local_exceedance_region):
    

    exceedance_area = np.sum(local_exceedance_region, axis = (1,2,3))
    return exceedance_area

    
def produce_conditional_exceedance_region_area_distributions(exceedance_level):


    exceedance_regions = produce_exceedance_regions_with_variables(exceedance_level)
    number_of_locations = exceedance_regions.shape[0]
    nrep = exceedance_regions.shape[1]
    exceedance_areas = np.zeros((number_of_locations,nrep))
    for location_index in range(number_of_locations):
        exceedance_areas[location_index,:] = produce_conditional_exceedance_region_area_distribution_per_location(exceedance_regions[location_index,:,:,:])
    
    



exceedance_level = 5.
produce_conditional_exceedance_region_area_distributions(exceedance_level)