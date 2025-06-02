import torch as torch
import numpy as np
import matplotlib.pyplot as plt
from append_directories import *
import sys
import os
eval_folder = append_directory(2)
RS_ncs_folder = append_directory(3)
sys.path.append(eval_folder)
from process_red_sea_data import *
sys.path.append(RS_ncs_folder)
from helper_functions import *

def pad_array(m, n, padded_n):

    pad_size = int((padded_n-n)/2)
    m = np.pad(m, ((pad_size,pad_size),(pad_size,pad_size)))
    return m

def convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes):
    
    long = large_center_longitudes[large_location_index]
    lat = large_center_latitudes[large_location_index]
    long_tf = np.array(np.abs(np.array(center_longitudes) - long) < .01)
    lat_tf = np.array(np.abs(np.array(center_latitudes)- lat) < .01)
    value_sum = np.sum(np.logical_and(long_tf,lat_tf))
    values = np.arange(len(center_longitudes))[np.logical_and(long_tf,lat_tf)]
    if(value_sum == 1):
        return int(values)
    else:
        return -1


def extract_location(location_file):

    return int(location_file.split("_")[2])

def collect_locations(nl_type, mask_number, cell_size, alpha = None):

    locations = []
    if alpha is None:
        location_files = os.listdir(("data/cell_size_" + str(cell_size) + "/mask" + str(mask_number) + "/" + nl_type))
    else:
        location_files = os.listdir(("data/cell_size_" + str(cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha)))

    for location_file in location_files:
        locations.append(extract_location(location_file))

    return locations

def process_maxima(yearly_maxima, year_index, n, padded_n):

    if(len(yearly_maxima.shape) == 3):
        maxima = np.log(yearly_maxima[:,:,year_index])
    else:
        maxima = np.log(yearly_maxima)
    maxima[np.isnan(maxima)] = 0.
    maxima = pad_array(maxima, n, padded_n)
    return maxima

def load_score_model_from_nl_estimate(nl_estimate, mode, device):

    range_estimate = nl_estimate[1]
    smooth_estimate = nl_estimate[0]
    #smooth estimate is first
    if((smooth_estimate >= 1.5)):
        if((range_estimate < .5)):
            model_version = "model0"
            model_name = "model0_wo_l2_beta_min_max_01_20_01_10_smooth_1.4_2_range_.1_.6_channel_mask.pth"
            print(model_name)
            score_model = load_score_model(model_version, model_name, mode, device)
        if(((range_estimate >= .5) & (range_estimate < 1.))):
            model_version = "model1"
            model_name = "model1_beta_min_max_01_20_01_10_smooth_1.5_2_range_.5_1_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)
            print(model_name)
        elif((range_estimate >= 1.) & (range_estimate < 1.5)):
            model_version = "model2"
            print(model_version)
            model_name = "model2_wo_l2_beta_min_max_01_20_01_10_smooth_1.5_2_range_1_1.5_channel_mask.pth"
            print(model_name)
            score_model = load_score_model(model_version, model_name, mode, device)
        else:
            score_model = None

    elif((smooth_estimate < 1.5) & (smooth_estimate >= 1.)):
        if((range_estimate >= .5) & (range_estimate < 1.)):
            model_version = "model7"
            print(model_version)
            model_name = "model7_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_.4_1.1_channel_mask.pth"
            print(model_name)
            score_model = load_score_model(model_version, model_name, mode, device)

        elif((range_estimate >= 1.) & (range_estimate < 1.5)):
            model_version = "model8"
            print(model_version)
            model_name = "model8_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_.9_1.6_channel_mask.pth"
            print(model_name)
            score_model = load_score_model(model_version, model_name, mode, device)

        elif((range_estimate >= 1.5)):
            model_version = "model9"
            print(model_version)
            model_name = "model9_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_1.4_2._channel_mask.pth"
            print(model_name)
            score_model = load_score_model(model_version, model_name, mode, device)
        
        else:
            score_model = None

    elif((smooth_estimate < 1.) & (smooth_estimate >= .5)):
        if((range_estimate >= .5) & (range_estimate < 1.)):
            model_version = "model12"
            print(model_version)
            model_name = "model12_wo_l2_beta_min_max_01_20_01_10_smooth_.4_1.1_range_.4_1.1_channel_mask.pth"
            print(model_name)
            score_model = load_score_model(model_version, model_name, mode, device)

        elif((range_estimate >= 1.) & (range_estimate < 1.5)):
            model_version = "model13"
            print(model_version)
            model_name = "model13_wo_l2_beta_min_max_01_20_01_10_smooth_.4_1.1_range_.9_1.6_channel_mask.pth"
            print(model_name)
            score_model = load_score_model(model_version, model_name, mode, device)
        
        elif((range_estimate >= 1.5)):
            model_version = "model13"
            model_name = "model14_wo_l2_beta_min_max_01_20_01_10_smooth_.4_1.1_range_1.4_2_channel_mask.pth"
            print(model_name)
            score_model = load_score_model(model_version, model_name, mode, device)
        
        else:
            score_model = None
        
    else:
        score_model = None

    return score_model


def produce_near_far_mask(p_near,p_far,n):

    mask = torch.zeros((n,n))
    near_mask = torch.bernoulli(p_near*torch.ones((int(n/2), int(n/2))))
    far_mask = torch.bernoulli(p_far*torch.ones((n,n)))
    mask[int(n/4):int(3*n/4),int(n/4):int(3*n/4)] = near_mask
    mask[0:int(n/4),:] = far_mask[0:int(n/4),:] 
    mask[:,0:int(n/4)] = far_mask[:,0:int(n/4)] 
    mask[int(3*n/4):n,:] = far_mask[int(3*n/4):n,:] 
    mask[:,int(3*n/4):n] = far_mask[:,int(3*n/4):n]
    return mask

def produce_mask(p, n):

    mask = torch.bernoulli(p*torch.ones((1,1,n,n)))
    return mask

def produce_mask_with_boundary(p, n, location_index, all_boundary_masks):

    mask = produce_mask(p,n)
    boundary_mask = all_boundary_masks[location_index,:,:]
    return torch.logical_and(mask, boundary_mask)

def produce_near_far_mask_with_boundary(p_near,p_far,n,boundary_mask):

    near_far_mask = produce_near_far_mask(p_near,p_far,n)
    return torch.logical_and(near_far_mask, boundary_mask)

def large_scale_map(cell_size, large_cell_size, residuals_type):
    
    centers = return_all_large_scale_centers(cell_size, large_cell_size, residuals_type)
    df = pd.DataFrame(data = np.random.random(len(centers[0])))
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
    gdf.columns = ["random", "geometry"]
    ax = gdf.plot(column = "random", figsize = (10,10), markersize = 5, cmap = "viridis", vmin = 0, vmax = 1)
    fig = ax.get_figure()
    #im = gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
    #plt.autoscale(False)
    #ax.axis("off")
    cax = fig.add_axes([0.9, 0.1, 0.03, 0.8])
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0.,
                                                                    vmax=1.))
    # fake up the array of the scalar mappable. Urgh...
    sm._A = []
    fig.colorbar(sm, cax=cax)
    plt.savefig("visualizations/large_scale_map_" + str(large_cell_size) + ".png")
    plt.clf()

def apply_log(image):

    image[image != 0] = np.log(image[image != 0])
    return image

def process_maxima_and_mask(location_index, center_longitudes, center_latitudes, large_center_longitudes,
                            large_center_latitudes, cell_size, n, residuals_type, mask,
                            all_boundary_masks, padded_n, year_index, device):
    

    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(location_index, center_longitudes, center_latitudes,
                                                                               large_center_longitudes, large_center_latitudes,
                                                                               cell_size, n, residuals_type)
    maxima = maxima_and_mask[0]
    maxima = process_maxima(maxima, year_index, n, padded_n)
    boundary_mask = torch.from_numpy(all_boundary_masks[location_index,:,:])
    mask = torch.logical_and(mask, boundary_mask)
    mask = pad_array(mask, n, padded_n)
    y = np.multiply(maxima, mask)
    mask = (torch.from_numpy(mask.reshape((1,1,padded_n,padded_n)))).float().to(device)
    y = torch.from_numpy(y.reshape((1,1,padded_n,padded_n))).float().to(device)
    return y, mask, maxima

def process_y_and_mask(maxima, mask, year_index, all_boundary_masks, location_index, n, padded_n, device):

    boundary_mask = torch.from_numpy(all_boundary_masks[location_index,:,:])
    mask = torch.logical_and(mask, boundary_mask)
    mask = pad_array(mask, n, padded_n)
    y = np.multiply(maxima, mask)
    mask = (torch.from_numpy(mask.reshape((1,1,padded_n,padded_n)))).float().to(device)
    y = torch.from_numpy(y.reshape((1,1,padded_n,padded_n))).float().to(device)
    return y, mask, maxima



def unpad_array(images, n, padded_n):

    pad_size = int((padded_n - n)/2)
    return images[:,:,pad_size:(n+pad_size),pad_size:(n+pad_size)]


def visualize_maxima_and_ncs_image(location_index, year_index, irep, near_far_mask,
                                   boundary_mask, maxima, ncs_images, nl_type):

    n = 20
    padded_n = 24
    mask = np.logical_and(boundary_mask, near_far_mask)
    ncs_images = unpad_array(ncs_images, n, padded_n)
    fig, ax = plt.subplots(ncols = 3, figsize = (10,4))
    pad_size = int((padded_n-n)/2)
    maxima = maxima[pad_size:(n+pad_size),pad_size:(n+pad_size)]
    ax[0].imshow(maxima, vmin = -2, vmax = 6, alpha = boundary_mask)
    ax[1].imshow(maxima, vmin = -2, vmax = 6, alpha = mask)
    ax[2].imshow(ncs_images[irep,:,:].reshape((n,n)), vmin = -2, vmax = 6, alpha = boundary_mask)
    figname = ("visualizations/" + nl_type + "/maxima_and_ncs_image_location_" + str(year_index) + "_"
              + str(location_index) + ".png")
    plt.savefig(figname)


def RS_ncs_per_location_and_year(location_index, nl_estimate, center_longitudes, center_latitudes,
                                 large_center_longitudes, large_center_latitudes, mask,
                                 year_index, vpsde, device, cell_size, mode, n, padded_n,
                                 residuals_type, nrep, all_boundary_masks):
    
    score_model = load_score_model_from_nl_estimate(nl_estimate, mode, device)
    if score_model is None:
        return None

    else:
        maxima_and_mask = process_maxima_and_mask(location_index, center_longitudes, center_latitudes, large_center_longitudes,
                                large_center_latitudes, cell_size, n, residuals_type, mask,
                                all_boundary_masks, padded_n, year_index, device)
        y = maxima_and_mask[0]
        mask = maxima_and_mask[1]
        maxima = maxima_and_mask[2]
        print("ncs begin")
        ncs_images = posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, mask, y,
                                                                    padded_n, nrep, nl_estimate[0],
                                                                    nl_estimate[1])
        print("ncs end")
        visualize_mask(mask.detach().cpu().numpy().reshape((padded_n,padded_n)), ("mask_" + str(location_index) + ".png"))
        visualize_image(y.detach().cpu().numpy().reshape((padded_n,padded_n)), ("masked_maxima_" + str(location_index) + ".png"))
        visualize_image(maxima.reshape((padded_n,padded_n)), ("maxima_" + str(location_index) + ".png"))
        visualize_image(ncs_images[0,:,:,:].numpy(), ("ncs_image.png"))
        return ncs_images, maxima
    

def RS_ncs_per_location_and_year_maxima(location_index, maxima, mask, year_index, nl_estimate, mode, vpsde, nrep,
                                        all_boundary_masks, n, padded_n, device):
    
    if((nl_estimate[1] < .5) & (nl_estimate[0] >= 1.5)):
        model_version = "model0"
        model_name = "model0_wo_l2_beta_min_max_01_20_01_10_smooth_1.4_2_range_.1_.6_channel_mask.pth"
        score_model = load_score_model(model_version, model_name, mode, device)
    else:
        score_model = load_score_model_from_nl_estimate(nl_estimate, mode, device)
    if score_model is None:
        print("none")
        return None

    else:
        y_and_mask = process_y_and_mask(maxima, mask, year_index, all_boundary_masks, location_index, n, padded_n, device)
        y = y_and_mask[0]
        mask = y_and_mask[1]
        maxima = y_and_mask[2]
        print("ncs begin")
        print(type(nl_estimate[0]))
        print(nl_estimate[0])
        print(type(nl_estimate[1]))
        print(nl_estimate[1])
        ncs_images = posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, mask, y,
                                                                    padded_n, nrep, nl_estimate[0],
                                                                    nl_estimate[1])
        print("ncs end")
        visualize_mask(mask.detach().cpu().numpy().reshape((padded_n,padded_n)), ("mask_" + str(location_index) + ".png"))
        visualize_image(y.detach().cpu().numpy().reshape((padded_n,padded_n)), ("masked_maxima_" + str(location_index) + ".png"))
        visualize_image(maxima.reshape((padded_n,padded_n)), ("maxima_" + str(location_index) + ".png"))
        visualize_image(ncs_images[0,:,:,:].detach().cpu().numpy().reshape((padded_n, padded_n)), ("ncs_image.png"))
        return ncs_images, maxima
    
def check_RS_ncs_per_location_and_year(location_index, center_longitudes, center_latitudes,
                                 large_center_longitudes, large_center_latitudes, mask,
                                 year_index, device, cell_size, n, padded_n,
                                 residuals_type, all_boundary_masks):
    RS_folder = append_directory(5)
    nl_estimates = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy"))
    maxima_and_mask = process_maxima_and_mask(location_index, center_longitudes, center_latitudes, large_center_longitudes,
                                large_center_latitudes, cell_size, n, residuals_type, mask,
                                all_boundary_masks, padded_n, year_index, device)
    small_location_index = convert_large_to_small_scale_location_index(location_index, center_longitudes, center_latitudes,
                                                                       large_center_longitudes, large_center_latitudes)
    y = maxima_and_mask[0]
    mask = maxima_and_mask[1]
    maxima = maxima_and_mask[2]
    print(nl_estimates[small_location_index,:])
    visualize_mask(mask.detach().cpu().numpy().reshape((padded_n,padded_n)), ("mask_" + str(location_index) + ".png"))
    visualize_image(maxima.reshape((padded_n,padded_n)), ("maxima_" + str(location_index) + ".png"))
    visualize_image(y.detach().cpu().numpy().reshape((padded_n,padded_n)), ("y_" + str(location_index) + ".png"))

def check_RS_ncs_with_variables(location_index, mask_type, nl_type, p):

    RS_folder = append_directory(3)
    device = "cuda:0"
    large_cell_size = .3
    cell_size = .1
    n = 20
    padded_n = 24
    residuals_type = "residuals2"
    alpha = None
    year_index = 0
    if alpha is None:
        ncs_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/location_index_" +
                    str(location_index) + "/ncs_images_year_0_" + str(p) + "_250_0.npy")
        mask_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/location_index_" +
                    str(location_index) + "/mask_year_0_.npy")
    else:
        ncs_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) + 
                    "/location_index_" + str(location_index) + "/ncs_images_year_0_" + str(p) + "_250_0.npy")
        mask_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) + 
                    "/location_index_" + str(location_index) + "/mask_year_0_.npy")
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    mask = torch.from_numpy(np.load(mask_file))
    check_RS_ncs_per_location_and_year(location_index, center_longitudes, center_latitudes,
                                    large_center_longitudes, large_center_latitudes, mask,
                                    year_index, device, cell_size, n, padded_n,
                                    residuals_type, all_boundary_masks)

def convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes):
    
    long = large_center_longitudes[large_location_index]
    lat = large_center_latitudes[large_location_index]
    long_tf = np.array(np.abs(np.array(center_longitudes) - long) < .01)
    lat_tf = np.array(np.abs(np.array(center_latitudes)- lat) < .01)
    value_sum = np.sum(np.logical_and(long_tf,lat_tf))
    values = np.arange(len(center_longitudes))[np.logical_and(long_tf,lat_tf)]
    if(value_sum != 0):
        return int(values)
    else:
        return -1
    
def large_to_small_scale_conversion_array(nl_type, mask_number, large_cell_size):

    RS_folder = append_directory(3)
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_locations = collect_locations(nl_type, mask_number, large_cell_size)
    location_matrix = np.zeros((len(large_locations),2))
    for i,large_location_index in enumerate(large_locations):

        location_matrix[i,0] = large_locations[i]
        location_matrix[i,1] = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
        
    return location_matrix



def RS_CV_per_call(year_index, large_cell_size, cell_size, n, padded_n, near_far_mask,
          residuals_type, nl_type, nrep, call, mask_number, alpha = None):


    RS_folder = append_directory(5)
    nl_estimates = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy"))
    large_coords = return_all_large_scale_centers(cell_size, large_cell_size, residuals_type)
    large_center_longitudes = large_coords[0]
    large_center_latitudes = large_coords[1]
    coords = return_all_centers()
    center_longitudes = coords[0]
    center_latitudes = coords[1]
    device = "cuda:0"
    all_boundary_masks = np.load((RS_ncs_folder + "/data/all_boundary_masks.npy"))
    large_coords_list = return_all_large_scale_centers(cell_size, large_cell_size, residuals_type)
    large_center_longitudes = large_coords_list[0]
    large_center_latitudes = large_coords_list[1]
    number_of_locations = len(large_center_latitudes)
    mode = "eval"
    vpsde = load_sde(beta_min = .1, beta_max = 20, N = 1000)
    for large_scale_location_index in range(number_of_locations):
        small_scale_location_index = convert_large_to_small_scale_location_index(large_scale_location_index,
                                                                                 center_longitudes,
                                                                                 center_latitudes,
                                                                                 large_center_longitudes,
                                                                                 large_center_latitudes)
        ncs_images_and_maxima = RS_ncs_per_location_and_year(large_scale_location_index, nl_estimates[small_scale_location_index,:], center_longitudes, center_latitudes,
                                                  large_center_longitudes, large_center_latitudes,
                                                  torch.from_numpy(near_far_mask), year_index, vpsde, device, cell_size, mode, n, padded_n, residuals_type, nrep,
                                                  all_boundary_masks)
    
        if ncs_images_and_maxima is not None:
            ncs_images = ncs_images_and_maxima[0]
            maxima = ncs_images_and_maxima[1]
            if alpha is not None:
                location_folder = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_scale_location_index))
            else:
                location_folder = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/location_index_" + str(large_scale_location_index))
            if(os.path.exists((location_folder))==False):
                os.makedirs(location_folder)

            ncs_images = ncs_images.detach().cpu().numpy()
            np.save((location_folder + "/ncs_images_year_" + str(year_index) + "_" + str(nrep) + "_" + str(call) + ".npy"), ncs_images)
            irep = 0
            boundary_mask = all_boundary_masks[small_scale_location_index,:,:]
            #visualize_maxima_and_ncs_image(large_scale_location_index, year_index, irep, near_far_mask,
                                                 #boundary_mask, maxima, ncs_images, nl_type)


def RS_CV_changing_masks_per_call(nl_estimates, year_index, large_cell_size, n, padded_n,
                                  nl_type, mask_type, p, nrep, location_indices, call, alpha = None):


    RS_folder = append_directory(5)
    ncs_RS_folder = append_directory(3)
    device = "cuda:0"
    all_boundary_masks = np.load((RS_ncs_folder + "/data/all_boundary_masks.npy"))
    #sampled_large_location_indices = np.random.randint(0, number_of_locations, nlocations)
    mode = "eval"
    vpsde = load_sde(beta_min = .1, beta_max = 20, N = 1000)
    for i in range(55,location_indices.shape[0]):
        large_scale_location_index = int(location_indices[i,0])
        small_scale_location_index = int(location_indices[i,1])
        print(large_scale_location_index)
        print(small_scale_location_index)
        if(small_scale_location_index != -1):
            mask_file = ("mask_year_" + str(year_index) + "_.npy")
            if alpha is None:
                mask_folder = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/location_index_" + str(large_scale_location_index))
            else:
                mask_folder = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_scale_location_index))
            mask_file = (mask_folder + "/" + mask_file)
            print(mask_file)
            if(os.path.exists(mask_file)):
                print("enter")
                mask = torch.from_numpy(np.load(mask_file))
                maxima = np.load((mask_folder + "/maxima_year_" + str(year_index) + ".npy"))
                print(nl_estimates[small_scale_location_index,:])
                print(alpha)
                ncs_images_and_maxima = RS_ncs_per_location_and_year_maxima(large_scale_location_index, maxima, mask, year_index, nl_estimates[small_scale_location_index,:], mode, vpsde, nrep,
                                            all_boundary_masks, n, padded_n, device)
            
                if ncs_images_and_maxima is not None:
                    ncs_images = ncs_images_and_maxima[0]
                    if alpha is not None:
                        location_folder = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(large_scale_location_index))
                    else:
                        location_folder = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/location_index_" + str(large_scale_location_index))
                    if(os.path.exists((location_folder))==False):
                        os.makedirs(location_folder)

                    ncs_images = ncs_images.detach().cpu().numpy()
                    np.save((location_folder + "/debugged_ncs_images_year_" + str(year_index) + "_" + str(p) + "_" + str(nrep) + "_" + str(call) + ".npy"), ncs_images)
                    


def check_large_small_scale_windows(large_location_index):

    cell_size = .1
    large_cell_size = .5
    residuals_type = "residuals2"
    coords = return_all_centers()
    center_longitudes = coords[0]
    center_latitudes = coords[1]
    large_coords_list = return_all_large_scale_centers(cell_size, large_cell_size, residuals_type)
    large_center_longitudes = large_coords_list[0]
    large_center_latitudes = large_coords_list[1]
    n = 20

    small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)

    window_matrix1 = return_large_scale_to_small_scale_window_matrix(large_location_index, large_center_longitudes, large_center_latitudes,
                                                    center_longitudes, center_latitudes, cell_size, n)
    
    window_matrix2 = return_window_matrix(small_location_index, center_longitudes, center_latitudes, cell_size, n)
    return (np.sum(window_matrix1[:,:,2] == window_matrix2[:,:,2]))


def visualize_maxima_large_to_small_scale(large_location_index):

    cell_size = .1
    large_cell_size = .5
    residuals_type = "residuals2"
    padded_n = 24
    device = "cuda:0"
    near_far_mask = torch.from_numpy(np.load("data/mask1/near_0.02_far_0.05_mask.npy"))
    RS_folder = append_directory(3)
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    n = 20
    year_index = 0
    small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                                       large_center_longitudes, large_center_latitudes)
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(large_location_index, center_longitudes, center_latitudes,
                                                                               large_center_longitudes, large_center_latitudes,
                                                                               cell_size, n, residuals_type)
    maxima_and_mask1 = return_yearly_maxima_window_matrix_with_frechet_transformation(small_location_index, center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
    maxima = np.log((maxima_and_mask[0])[:,:,year_index])
    maxima1 = np.log((maxima_and_mask1[0])[:,:,year_index])
    maxima_and_mask2 = process_maxima_and_mask(large_location_index, center_longitudes, center_latitudes, large_center_longitudes,
                            large_center_latitudes, cell_size, n, residuals_type, near_far_mask,
                            all_boundary_masks, padded_n, year_index, device)
    maxima2 = ((maxima_and_mask2[2]).reshape((padded_n,padded_n)))[2:22,2:22]
    fig, ax = plt.subplots(ncols = 3, nrows = 1)
    ax[0].imshow(maxima, vmin = -2., vmax = 6.)
    ax[1].imshow(maxima1, vmin = -2., vmax = 6.)
    ax[2].imshow(maxima2, vmin = -2., vmax =6.)
    plt.show()


def return_large_scale_locations():

    RS_folder = append_directory(3)
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
    
    large_locations = np.zeros((large_center_longitudes.shape[0],3))
    for i in range(large_center_longitudes.shape[0]):

        large_locations[i,0] = large_center_longitudes[i]
        large_locations[i,1] = large_center_latitudes[i]
        large_locations[i,2] = convert_large_to_small_scale_location_index(i, center_longitudes, center_latitudes,
                                                                           large_center_longitudes, large_center_latitudes)
    np.save(("data/large_small_.3_.1.npy"), large_locations)


def multiple_RS_changing_masks(year_index, call, nrep, nlocations):

    large_cell_size = .3
    cell_size = .1
    n = 20
    padded_n = 24
    residuals_type = "residuals2"
    mask_types = ["dense", "sparse"]
    nl_types = ["mean", "fixed"]
    ps =[.1,.01]
    alphas = [1.,1.5,1.8]
    for i,mask_type in enumerate(mask_types):
        p = ps[i]
        for nl_type in nl_types:

            if(nl_type == "mean"):
                alpha = None
                RS_CV_changing_masks_per_call(year_index, large_cell_size, cell_size, n, padded_n,
                              residuals_type, nl_type, mask_type, p, nrep, nlocations, call, alpha = alpha)
            else:
                for alpha in alphas:
                    RS_CV_changing_masks_per_call(year_index, large_cell_size, cell_size, n, padded_n,
                                    residuals_type, nl_type, mask_type, p, nrep, nlocations, call, alpha = alpha)
                    

def RS_changing_mask_with_variables_mean_sparse(location_indices, year_index):

    large_cell_size = .3
    n = 20
    padded_n = 24
    nrep = 250
    call = 0
    RS_folder = append_directory(5)
    nl_estimates = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy"))
    print(nl_estimates.shape)
    print(nl_estimates[1000:1010,:])
    nl_type = "mean"
    mask_type = "sparse"
    p = .01
    RS_CV_changing_masks_per_call(nl_estimates,year_index, large_cell_size, n, padded_n,
                                 nl_type, mask_type, p, nrep, location_indices, call, alpha = None)
    
def RS_changing_mask_with_variables_mean_dense(location_indices, year_index):

    large_cell_size = .3
    n = 20
    padded_n = 24
    nrep = 250
    call = 0
    RS_folder = append_directory(5)
    nl_estimates = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy"))
    print(nl_estimates.shape)
    print(nl_estimates[1000:1010,:])
    nl_type = "mean"
    mask_type = "dense"
    p = .1
    RS_CV_changing_masks_per_call(nl_estimates, year_index, large_cell_size, n, padded_n,
                                  nl_type, mask_type, p, nrep, location_indices, call, alpha = None)
    
def save_maxima_window_for_RS_NCS_CV(year_index):

    residuals_type = "residuals2"
    RS_folder = append_directory(3)
    large_cell_size = .3
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size)
                                        + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size)
                                       + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    cell_size = .1
    n = 20
    all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
    padded_n = 24
    n = 20
    device = "cuda:0"
    total_locations = center_longitudes.shape[0]
    mask_types = ["dense"]
    nl_types = ["mean", "fixed", "global_mean"]
    alphas = [1.,1.5,1.8]

    for location_index in range(total_locations):
        print(location_index)
        for mask_type in mask_types:
            for nl_type in nl_types:
                if(nl_type != "fixed"):
                    local_folder = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" 
                                    + nl_type + "/location_index_" +
                                    str(location_index))
                    mask_file = (local_folder + "/mask_year_" + str(year_index) + "_.npy")
                    if(os.path.exists(mask_file)):
                        mask = torch.from_numpy(np.load(mask_file))
                        maxima_and_mask = process_maxima_and_mask(location_index, center_longitudes, center_latitudes, large_center_longitudes,
                                    large_center_latitudes, cell_size, n, residuals_type, mask,
                                    all_boundary_masks, padded_n, year_index, device)
                        y = maxima_and_mask[0]
                        mask = maxima_and_mask[1]
                        maxima = maxima_and_mask[2]
                        np.save((local_folder + "/maxima_year_" + str(year_index) + ".npy"), maxima)
                        visualize_image(maxima, (local_folder + "/maxima_year_" + str(year_index) + ".png"))
                else:
                    for alpha in alphas:
                        local_folder = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type +
                                        "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(location_index))
                        mask_file = (local_folder + "/mask_year_" + str(year_index) + "_.npy")
                        if(os.path.exists(mask_file)):
                            mask = torch.from_numpy(np.load(mask_file))
                            maxima_and_mask = process_maxima_and_mask(location_index, center_longitudes, center_latitudes, large_center_longitudes,
                                large_center_latitudes, cell_size, n, residuals_type, mask,
                                all_boundary_masks, padded_n, year_index, device)
                            y = maxima_and_mask[0]
                            mask = maxima_and_mask[1]
                            maxima = maxima_and_mask[2]
                            np.save((local_folder + "/maxima_year_" + str(year_index) + ".npy"), maxima)
                            visualize_image(maxima, (local_folder + "/maxima_year_" + str(year_index) + ".png"))

    

def RS_changing_mask_with_variables_fixed_1_sparse(location_indices, year_index):

    large_cell_size = .3
    n = 20
    padded_n = 24
    nrep = 250
    call = 0
    smooth = 1.
    nlocations = 4379
    RS_folder = append_directory(5)
    nl_ranges = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/"
                            + "model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.0.npy"))
    nl_ranges = np.mean(nl_ranges, axis = 1)
    nl_estimates = np.concatenate([(np.repeat(smooth, repeats = nlocations)).reshape((nlocations,1)),
                                    nl_ranges.reshape((nlocations,1))], axis = 1)
    print(nl_estimates.shape)
    print(nl_estimates[1000:1010,:])
    nl_type = "fixed"
    mask_type = "sparse"
    p = .01
    alpha = 1.
    print("abc")
    RS_CV_changing_masks_per_call(nl_estimates, year_index, large_cell_size, n, padded_n,
          nl_type, mask_type, p, nrep, location_indices, call, alpha)
    

def RS_changing_mask_with_variables_fixed_1_dense(location_indices, year_index):

    large_cell_size = .3
    n = 20
    padded_n = 24
    nrep = 250
    call = 0
    smooth = 1.
    nlocations = 4379
    RS_folder = append_directory(5)
    nl_ranges = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/"
                            + "model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.0.npy"))
    nl_ranges = np.mean(nl_ranges, axis = 1)
    nl_estimates = np.concatenate([(np.repeat(smooth, repeats = nlocations)).reshape((nlocations,1)),
                                    nl_ranges.reshape((nlocations,1))], axis = 1)
    print(nl_estimates.shape)
    print(nl_estimates[1000:1002,:])
    print(nl_estimates[2000:2002])
    nl_type = "fixed"
    mask_type = "dense"
    p = .1
    alpha = 1.
    RS_CV_changing_masks_per_call(nl_estimates, year_index, large_cell_size, n, padded_n,
          nl_type, mask_type, p, nrep, location_indices, call, alpha)
    

def RS_changing_mask_with_variables_fixed_1_5_sparse(location_indices, year_index):

    large_cell_size = .3
    n = 20
    padded_n = 24
    nrep = 250
    call = 0
    nlocations = 4379
    smooth = 1.5
    RS_folder = append_directory(5)
    nl_ranges = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/"
                            + "model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.5.npy"))
    nl_ranges = np.mean(nl_ranges, axis = 1)
    nl_estimates = np.concatenate([(np.repeat(smooth, repeats = nlocations)).reshape((nlocations,1)),
                                    nl_ranges.reshape((nlocations,1))], axis = 1)
    print(nl_estimates.shape)
    print(nl_estimates[1000:1010,:])
    nl_type = "fixed"
    mask_type = "sparse"
    p = .01
    alpha = 1.5
    RS_CV_changing_masks_per_call(nl_estimates, year_index, large_cell_size, n, padded_n,
         nl_type, mask_type, p, nrep, location_indices, call, alpha)
    

def RS_changing_mask_with_variables_fixed_1_5_dense(location_indices, year_index):

    large_cell_size = .3
    n = 20
    padded_n = 24
    nrep = 250
    call = 0
    smooth = 1.5
    nlocations = 4379
    RS_folder = append_directory(5)
    nl_ranges = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/"
                            + "model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.5.npy"))
    nl_ranges = np.mean(nl_ranges, axis = 1)
    nl_estimates = np.concatenate([(np.repeat(smooth, repeats = nlocations)).reshape((nlocations,1)),
                                    nl_ranges.reshape((nlocations,1))], axis = 1)
    print(nl_estimates.shape)
    print(nl_estimates[1000:1010,:])
    nl_type = "fixed"
    mask_type = "dense"
    p = .1
    alpha = 1.5
    RS_CV_changing_masks_per_call(nl_estimates, year_index, large_cell_size, n, padded_n,
          nl_type, mask_type, p, nrep, location_indices, call, alpha)
    
    

def RS_changing_mask_with_variables_fixed_1_8_dense(location_indices, year_index):

    large_cell_size = .3
    n = 20
    padded_n = 24
    nrep = 250
    call = 0
    smooth = 1.8
    nlocations = 4379
    RS_folder = append_directory(5)
    nl_ranges = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/"
                            + "model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.8.npy"))
    nl_ranges = np.mean(nl_ranges, axis = 1)
    nl_estimates = np.concatenate([(np.repeat(smooth, repeats = nlocations)).reshape((nlocations,1)),
                                    nl_ranges.reshape((nlocations,1))], axis = 1)
    print(nl_estimates.shape)
    print(nl_estimates[1000:1010,:])
    nl_type = "fixed"
    nl_type = "fixed"
    mask_type = "dense"
    p = .1
    alpha = 1.8
    RS_CV_changing_masks_per_call(nl_estimates, year_index, large_cell_size, n, padded_n,
          nl_type, mask_type, p, nrep, location_indices, call, alpha)



def RS_changing_mask_with_variables_fixed_1_8_sparse(location_indices, year_index):

    large_cell_size = .3
    n = 20
    padded_n = 24
    nrep = 250
    call = 0
    smooth = 1.8
    nlocations = 4379
    RS_folder = append_directory(5)
    nl_ranges = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/"
                            + "model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_1.8.npy"))
    nl_ranges = np.mean(nl_ranges, axis = 1)
    nl_estimates = np.concatenate([(np.repeat(smooth, repeats = nlocations)).reshape((nlocations,1)),
                                    nl_ranges.reshape((nlocations,1))], axis = 1)
    print(nl_estimates.shape)
    print(nl_estimates[1000:1010,:])
    nl_type = "fixed"
    mask_type = "sparse"
    p = .01
    alpha = 1.8
    RS_CV_changing_masks_per_call(nl_estimates, year_index, large_cell_size, n, padded_n,
          nl_type, mask_type, p, nrep, location_indices, call, alpha)

def RS_changing_mask_with_variables_global_mean_sparse(location_indices, year_index):

    large_cell_size = .3
    n = 20
    padded_n = 24
    nrep = 250
    call = 0
    RS_folder = append_directory(5)
    nl_type = "global_mean"
    nlocations = 4379
    nl_estimates = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/"
                            + "model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy"))
    global_nl_estimate = np.mean(nl_estimates, axis = 0)
    nl_estimates = (np.tile(global_nl_estimate, reps = nlocations)).reshape((nlocations,2))
    print(nl_estimates[0:10,:])
    nl_type = "global_mean"
    mask_type = "sparse"
    p = .01
    alpha = None
    RS_CV_changing_masks_per_call(nl_estimates, year_index, large_cell_size, n, padded_n,
          nl_type, mask_type, p, nrep, location_indices, call, alpha)


def RS_changing_mask_with_variables_global_mean_dense(location_indices, year_index):

    large_cell_size = .3
    n = 20
    padded_n = 24
    nrep = 250
    call = 0
    nlocations = 4379
    RS_folder = append_directory(5)
    nl_estimates = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy"))
    global_nl_estimate = np.mean(nl_estimates, axis = 0)
    nl_estimates = (np.tile(global_nl_estimate, reps = nlocations)).reshape((nlocations,2))
    nl_type = "global_mean"
    mask_type = "dense"
    p = .1
    alpha = None
    RS_CV_changing_masks_per_call(nl_estimates, year_index, large_cell_size, n, padded_n,
          nl_type, mask_type, p, nrep, location_indices, call, alpha)


location_indices = np.load("data/cell_size_0.3/NCS_CV_sampled_locations.npy")
year_index = 0
RS_changing_mask_with_variables_fixed_1_5_dense(location_indices, year_index)
