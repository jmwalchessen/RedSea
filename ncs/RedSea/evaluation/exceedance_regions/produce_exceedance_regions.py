import numpy as np
import torch as th
import matplotlib.pyplot as plt
from append_directories import *
import subprocess
eval_folder = append_directory(2)
RS_folder = append_directory(3)
sys.path.append(eval_folder)
masked_nl_folder = append_directory(5) + "/masked_neural_likelihood"
from process_red_sea_data import *
from collect_ncs_images import *
import seaborn as sns
from mpl_toolkits.axes_grid1 import ImageGrid
from matplotlib.patches import Rectangle

def collect_location_indices():

    location_indices = os.listdir((eval_folder + "/data"))
    location_indices = [int(((location_indices[i]).split("_index_"))[1]) for i in range(len(location_indices))]
    return location_indices

def generate_brown_resnick_images(nrep, range_value, smooth_value):

    subprocess.run(["Rscript", "generate_brown_resnick_images.R", str(range_value), str(smooth_value), 
                    str(nrep)],
                    check = True, capture_output = True, text = False)
    
    images = np.load(("temporary_brown_resnick_samples.npy"))
    os.remove(("temporary_brown_resnick_samples.npy"))
    return images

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

    
def exceedance_partial_regions_multipe_locations_with_variables(exceedance_level, year_index):

    residuals_type = "residuals2"
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    n = 20
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    location_indices = np.zeros((0))
    nloc = 4379
    cell_size = .1
    for location_index in range(nloc):
        exceedance_indicator = is_exceedance(location_index, global_mask, center_longitudes, center_latitudes, residuals_type,
                  cell_size, n, all_boundary_masks, year_index, exceedance_level)
        if exceedance_indicator is True:
            location_indices = np.concatenate([location_indices, np.array([location_index])])

    return location_indices

def visualize_partially_observed_exceedance_fields(location_index, center_longitudes, center_latitudes,
                                                   n, residuals_type, global_mask, all_boundary_masks):

    cell_size = .1
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                     center_latitudes, cell_size, n,
                                                                                     residuals_type)
    maxima = (maxima_and_mask[0])[:,:,year_index]

    mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)

    partially_obs_field = np.multiply(np.log(maxima), mask)
    fig, ax = plt.subplots()
    ax.imshow(partially_obs_field, vmin = -2., vmax = 6.)
    plt.savefig("visualizations/partial_fields/location_" + str(location_index) + "_year_" + str(year_index) + ".png")
    plt.clf()


def visualize_partially_observed_exceedance_fields_with_variables(exceedance_level, year_index):

    location_indices = exceedance_partial_regions_multipe_locations_with_variables(exceedance_level, year_index)
    residuals_type = "residuals2"
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    n = 20
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
 
    for location_index in location_indices:

        visualize_partially_observed_exceedance_fields(int(location_index), center_longitudes, center_latitudes,
                                                   n, residuals_type, global_mask, all_boundary_masks)
    
    

def return_exceedance_regions_per_location(location_index, global_mask, center_longitudes, center_latitudes, residuals_type,
                  cell_size, n, all_boundary_masks, year_index, exceedance_level, nl_estimates):
    
    file_indices = [0,20,25,30,35,40,45,50,55,60]
    padded_n = 24
    ncs_file = "ncs_model2_mean_nl"
    
    exceedance_value = is_exceedance(location_index, global_mask, center_longitudes, center_latitudes, residuals_type,
                  cell_size, n, all_boundary_masks, year_index, exceedance_level)
    if(exceedance_value == True):
        ncs_images = collect_ncs_images_via_indices(location_index, file_indices, ncs_file, padded_n, n)
        nrep = ncs_images.shape[0]
        ncs_exceedance_regions = (ncs_images > exceedance_level)
        smooth = nl_estimates[location_index,1]
        if(smooth == 2.):
            smooth = 1.99
        br_images = np.log((generate_brown_resnick_images(nrep, nl_estimates[location_index,0], smooth))).reshape((nrep,1,n,n))
        br_exceedance_regions = (br_images > exceedance_level)
        return ncs_exceedance_regions, br_exceedance_regions, br_images
    else:
        return None
    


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
    
    


#show maxima (full), maxima (partial), ncs ER
def visualize_exceedance_region(maxima, mask, boundary_mask, ncs_ex_regions, ncs_exceedance_areas,
                                true_ex_regions, true_exceedance_areas, irep, ncs_images, true_images,
                                n, year_index, figname):

    fig,ax = plt.subplots(nrows = 1, ncols = 5, figsize = (10,4))
    ncs_ex_image = np.multiply(((ncs_ex_regions[irep,:,:,:]).astype("int")).astype("float"), ncs_images[irep,:,:,:])
    true_ex_image = np.multiply(((true_ex_regions[irep,:,:,:]).astype("int")).astype("float"), true_images[irep,:,:,:])
    ax[0].imshow(np.log(maxima[:,:,year_index]), vmin = -2, vmax = 6, alpha = boundary_mask)
    ax[1].imshow(np.log(maxima[:,:,year_index]), vmin = -2, vmax = 6, alpha = mask)
    ax[2].imshow(ncs_ex_image.reshape((n,n)))
    ax[3].imshow(true_ex_image.reshape((n,n)))
    ncs_df = pd.DataFrame(ncs_exceedance_areas, columns = None)
    true_df = pd.DataFrame(true_exceedance_areas, columns = None)
    sns.kdeplot(ncs_df, palette = ["orange"], ax = ax[4])
    sns.kdeplot(true_df, palette = ["green"], ax = ax[4])
    ax[4].legend(labels = ['NCS', 'True'])
    plt.savefig(figname)
    plt.clf()


def compute_exceedance_area(ncs_images, exceedance_level, nrep, n):

    exceedance_areas = np.sum(ncs_images.reshape((nrep,n**2)) > exceedance_level, axis = 1)
    return exceedance_areas
    


def visualize_exceedance_region_and_area(location_indices, year_index):

    n = 20
    nrep = 4000
    reference_visualizations = np.zeros((3,n,n))
    boundary_masks = np.zeros((3,n,n))
    masks = np.zeros((3,n,n))
    exceedance_regions = np.zeros((3,nrep))
    ncs_images = np.zeros((3,nrep,1,n,n))
    residuals_type = "residuals2"
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    global_mask = np.load((RS_folder + "/data/global_mask_0.05.npy"))
    nrep = 4000
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    cell_size = .1
    exceedance_levels = [3.,4.,5.]

    for i in range(0, 3):
        location_folder = (eval_folder + "/data/location_index_" + str(location_indices[i]))
        ref_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_indices[i], center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
        window_matrix = return_window_matrix(location_indices[i], center_longitudes, center_latitudes, cell_size, n)
        ncs_images[i,:,:,:,:] = np.load((location_folder + "/ncs_year_" + str(year_index) + 
                                    "_model2_mean_nl_no_global_noise_4000_0.npy"))
        mask = apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
        masks[i,:,:] = mask
        boundary_masks[i,:,:] = ref_and_mask[1]
        reference_visualizations[i,:,:] = (ref_and_mask[0])[:,:,year_index]
        boundary_mask = ref_and_mask[1]
        repeated_boundary_mask = np.repeat(boundary_mask.reshape((1,1,n,n)), repeats = nrep, axis = 0)
        boundary_ncs_images = np.multiply(repeated_boundary_mask, ncs_images)
        exceedance_regions[i,:] = compute_exceedance_area(boundary_ncs_images, exceedance_levels[i], nrep, n)

    fig, axs = plt.subplots(ncols = 3, nrows = 4, figsize = (10,12))
    #fig = plt.figure(figsize=(10,10))
    #grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 #nrows_ncols=(3, 3),  # creates 2x2 grid of Axes
                 #axes_pad=0.1,  # pad between Axes in inch.
                 #cbar_mode=None
                 #)
    
    for i in range(12):

        if(i < 3):
            im = axs[int(i/3),int(i%3)].imshow(np.log(reference_visualizations[(i % 3),:,:]), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (masks[(i % 3),:,:].astype(float)))
            axs[int(i/3),int(i%3)].set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
            if(i == 0):
                axs[int(i/3),int(i%3)].set_title("Exceedance Level 3", fontsize = 20)
                axs[int(i/3),int(i%3)].set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
            elif(i == 1):
                axs[int(i/3),int(i%3)].set_yticks([])
                axs[int(i/3),int(i%3)].set_title("Exceedance Level 4", fontsize = 20)
            else:
                axs[int(i/3),int(i%3)].set_yticks([])
                axs[int(i/3),int(i%3)].set_title("Exceendance Level 5", fontsize = 20)
        elif(i < 6):
            im = axs[int(i/3),int(i%3)].imshow(np.log(reference_visualizations[(i % 3),:,:]), cmap='viridis', vmin = -2, vmax = 6,
                           alpha = (boundary_masks[(i % 3),:,:].astype(float)))
            if(i == 3):
                axs[int(i/3),int(i%3)].set_yticks(ticks = [0,4, 9, 14,19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
            else:
                axs[int(i/3),int(i%3)].set_yticks([])
            axs[int(i/3),int(i%3)].set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
        elif(i < 9):
            sns.kdeplot(exceedance_regions[(i%3),:], palette = ["orange"], color = "orange", ax = axs[int(i/3),int(i%3)],
                        bw_adjust = 1.25)
            axs[int(i/3),int(i%3)].set_xlim(0,30)
            axs[int(i/3),int(i%3)].set_ylim(0.,.16)
            axs[int(i/3),int(i%3)].set_ylabel("")
            if(i ==6):
                axs[int(i/3),int(i%3)].set_yticks(ticks = [0.,.05,.1,.15], labels = np.array([0.,.05,.1,.15]), fontsize = 20)
            else:
                axs[int(i/3),int(i%3)].set_yticks([])
            axs[int(i/3),int(i%3)].set_xticks(ticks = [0,10,20,30], labels = np.array([0,10,20,30]), fontsize = 20)
        else:
            axs[int(i/3),int(i%3)].imshow(reference_visualizations[(i%3),:,:].reshape((n,n)), vmin = -2, vmax = 6)
    for k,p in enumerate(ps):
        exceedance_areas = return_exceedance_region_areas(ncs_images[int(i%3),:,:,:,:], exceedance_levels[i%3])
        ncs_image = return_quantile_exceedance_region_areas(p, ncs_images, exceedance_areas)
        ncs_image = ncs_image.reshape((n,n))
        exceedance_region = ncs_image > exceedance_level
        exceedance_indices = np.argwhere(exceedance_region)
        for j in range(exceedance_indices.shape[0]):
            rect = Rectangle(((exceedance_indices[j,1]-.55), (exceedance_indices[j,0]-.55)), width=1, height=1, facecolor='none', edgecolor=colors[k])
            axs[int(i/3),int(i%3)].add_patch(rect)

    #fig.text(x = .4, y = .95, s = "Percentage U-Net", fontsize = 25)
    #cbar = ax.cax.colorbar(im)
    #cbar.ax.tick_params(labelsize=20)
    plt.tight_layout(pad = .3)
    plt.savefig((eval_folder + "/paper_figures/figures/exceedance_area_year_"
                 + str(year_index) + ".png"))
    


def return_exceedance_region_areas(ncs_images, exceedance_level):

    nrep = 4000
    n = ncs_images.shape[2]
    exceedance_regions = ncs_images > exceedance_level
    exceedance_areas = np.zeros((ncs_images.shape[0]))

    for i in range(nrep):

        exceedance_areas[i] = np.sum(exceedance_regions[i,:,:,:].reshape((n**2)))
    
    return exceedance_areas


def return_quantile_exceedance_region_areas(p, ncs_images, exceedance_areas):

    nrep = ncs_images.shape[0]
    exceedance_area_indices = np.argsort(exceedance_areas)
    index = int(np.random.randint(int(nrep*p), int(nrep*(p+.5)), 1))
    exceed_index = exceedance_area_indices[index]
    ncs_image = ncs_images[exceed_index,:,:,:]
    return ncs_image

def visualize_quantile_exceedance_region_areas(ps, colors, ref_image, ncs_images, exceedance_areas, exceedance_level):

    fig, ax = plt.subplots()
    n = 20
    print(ref_image)
    ax.imshow(np.log(ref_image).reshape((n,n)), vmin = -2, vmax = 6)
    for i,p in enumerate(ps):
        ncs_image = return_quantile_exceedance_region_areas(p, ncs_images, exceedance_areas)
        ncs_image = ncs_image.reshape((n,n))
        exceedance_region = ncs_image > exceedance_level
        exceedance_indices = np.argwhere(exceedance_region)
        for j in range(exceedance_indices.shape[0]):
            rect = Rectangle(((exceedance_indices[j,1]-.55), (exceedance_indices[j,0]-.55)), width=1, height=1, facecolor=colors[i], edgecolor=colors[i])
            ax.add_patch(rect)
            ax.set_xticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]))
            ax.set_yticks(ticks = [0, 4, 9, 14, 19], labels = np.array([0.,.5,1.,1.5,2.]), fontsize = 20)
    plt.savefig("fig.png")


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
    ncs_exceedance_regions = np.zeros((number_of_locations,nrep,1,n,n))
    nl_estimates = np.load(masked_nl_folder + "/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy")
    for location_index in location_indices:
        

        ex_regions = return_exceedance_regions_per_location(location_index, global_mask, center_longitudes,
                                                           center_latitudes, residuals_type, cell_size, n,
                                                           all_boundary_masks, year_index, exceedance_level,
                                                           nl_estimates)
    
        if(isinstance(ex_regions, type(()))):
            ncs_ex_regions = ex_regions[0]
            true_ex_regions = ex_regions[1]
            true_images = ex_regions[2]
            ncs_exceedance_regions[location_index,:,:,:] = ncs_ex_regions
            ncs_ex_areas = produce_conditional_exceedance_region_area_distribution_per_location(ncs_ex_regions)
            true_ex_areas = produce_conditional_exceedance_region_area_distribution_per_location(true_ex_regions)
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
            visualize_exceedance_region(maxima, mask, boundary_mask, ncs_ex_regions, ncs_ex_areas, true_ex_regions,
                                        true_ex_areas, irep, ncs_images, true_images, n, year_index, figname)
    
    return ncs_exceedance_regions


exceedance_level = 5.
year_index = 0
location_indices = [2542,1281,1680]
residuals_type = "residuals2"
center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
#visualize_exceedance_region_and_area(location_indices, year_index)
location_folder = (eval_folder + "/data/location_index_1680")
ncs_images = np.load((location_folder + "/ncs_year_" + str(year_index) + 
                            "_model2_mean_nl_no_global_noise_4000_0.npy"))
exceed_areas = return_exceedance_region_areas(ncs_images, exceedance_level)
#produce exceedance regions from scratch
p = .05
ncs_image = return_quantile_exceedance_region_areas(p, ncs_images, exceed_areas)
ps = [.1,.3,.5,.7,.9]
i = 2
n = 20
cell_size = .1
ref_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_indices[i], center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
colors = ["white", "lightblue", "cornflowerblue", "mediumblue", "midnightblue"]
ref_image = (ref_and_mask[0])[:,:,year_index]
ncs_image = return_quantile_exceedance_region_areas(p, ncs_images, exceed_areas)
visualize_quantile_exceedance_region_areas(ps, colors, ref_image, ncs_images, exceed_areas, exceedance_level)
#1680 exceedance 5, 1281 exceedance 4, 2670 exceedance 3