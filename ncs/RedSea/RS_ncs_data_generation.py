import numpy as np
import torch
from helper_functions import *
from produce_global_noise_and_mask import *
import os

def load_nl_estimates():

    RS_folder = append_directory(3)
    n = 20
    image_folder = str(n) + "_by_" + str(n)
    model_version = "model2"
    nl_estimates = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/" + image_folder + "/" + model_version + "/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy"))
    return nl_estimates

def aggregate_nl_estimates(nl_estimates, aggregate_type):

    if(aggregate_type == "mean"):

        aggregate_nl_estimates = np.mean(nl_estimates, axis = 1)

    return aggregate_nl_estimates

def load_global_noise():

    global_noise = np.load("data/global_noise.npy")
    return global_noise

def load_global_mask():

    global_mask = np.load("data/global_mask.npy")
    return global_mask

def load_score_model_from_nl_estimate(nl_estimate, mode, device):

    range_estimate = nl_estimate[0]
    smooth_estimate = nl_estimate[1]

    if(((range_estimate > .5) & (range_estimate < 1.))):
        if((smooth_estimate > 1.5)):
            model_version = "model1"
            model_name = "model1_beta_min_max_01_20_01_10_smooth_1.5_2_range_.5_1_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)

    elif((range_estimate > 1.) & (range_estimate < 1.5)):
        if((smooth_estimate > 1.5)):
            model_version = "model2"
            model_name = "model2_wo_l2_beta_min_max_01_20_01_10_smooth_1.5_2_range_1_1.5_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)

    else:
        score_model = None

    return score_model

#global mask is (1000,4379)
def apply_global_mask(window_matrix, global_mask, all_boundary_masks, n):
    
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            location_index = window_matrix[i,j,2]
            if(location_index != -1):
                mask[i,j] = float(int(global_mask[int(location_index)]) & int(all_boundary_masks[int(location_index),int(n/2),int(n/2)]))

    return mask

def pad_array(m, n, padded_n):

    pad_size = int((padded_n-n)/2)
    m = np.pad(m, ((pad_size,pad_size),(pad_size,pad_size)))
    return m

def process_maxima(yearly_maxima, year_index, n, padded_n):

    maxima = np.log(yearly_maxima[:,:,year_index])
    maxima[np.isnan(maxima)] = 0.
    maxima = pad_array(maxima, n, padded_n)
    return maxima

def produce_mask(window_matrix, global_mask, all_boundary_masks, n, padded_n):
    mask = apply_global_mask(window_matrix,global_mask, all_boundary_masks, n)
    mask = pad_array(mask, n, padded_n)
    return mask

def produce_y_and_mask(location_index, center_longitudes, center_latitudes, cell_size,
                       n, padded_n, residuals_type, global_mask, year_index, device,
                       all_boundary_masks):

    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
    yearly_maxima = maxima_and_mask[0]
    mask = produce_mask(window_matrix,global_mask,all_boundary_masks, n, padded_n)
    maxima = process_maxima(yearly_maxima, year_index, n, padded_n)
    y = np.multiply(maxima, mask)
    mask = (torch.from_numpy(mask.reshape((1,1,padded_n,padded_n)))).float().to(device)
    y = torch.from_numpy(y.reshape((1,1,padded_n,padded_n))).float().to(device)
    return y, mask


def produce_ys_and_masks(location_index, center_longitudes, center_latitudes, cell_size, n,
                         padded_n, residuals_type, global_mask, year_index, device, nrep,
                         all_boundary_masks):

    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
    yearly_maxima = maxima_and_mask[0]
    mask = produce_mask(window_matrix,global_mask,all_boundary_masks,n, padded_n)
    maxima = process_maxima(yearly_maxima, year_index, n, padded_n)
    y = np.multiply(maxima, mask)
    y = y.reshape((1,1,padded_n,padded_n))
    mask = mask.reshape((1,1,padded_n,padded_n))
    y = np.tile(y, (nrep,1,1,1))
    mask = np.tile(mask, (nrep,1,1,1))
    mask = (torch.from_numpy(mask)).float().to(device)
    y = torch.from_numpy(y).float().to(device)
    return y, mask


def single_RS_ncs_per_location_and_year(location_index, nl_estimates, center_longitudes, center_latitudes, global_noise,
                  global_mask, year_index, vpsde, device, cell_size, mode, n, padded_n, residuals_type):

    nl_estimate = nl_estimates[location_index,:,]
    score_model = load_score_model_from_nl_estimate(nl_estimate, mode, device)
    y_and_mask = produce_y_and_mask(location_index, center_longitudes,
                                    center_latitudes, cell_size, n,
                                    padded_n, residuals_type, global_mask,
                                    year_index, device)
    y = y_and_mask[0]
    mask = y_and_mask[1]
    num_samples = 1
    ncs_image = posterior_sample_with_p_mean_variance_via_mask_and_global_noise(vpsde, score_model,
                                                                                device, mask,
                                                                                y, padded_n, num_samples,
                                                                                nl_estimate[0], nl_estimate[1],
                                                                                location_index, global_noise, cell_size,
                                                                                center_longitudes, center_latitudes)
    return ncs_image


def mulitple_RS_ncs_per_location_and_year(location_index, aggregate_nl_estimates, center_longitudes, center_latitudes, global_noise,
                                 global_mask, year_index, vpsde, device, cell_size, mode, n, padded_n, residuals_type, nrep,
                                 all_boundary_masks):

    
    nl_estimate = aggregate_nl_estimates[location_index,:,]
    score_model = load_score_model_from_nl_estimate(nl_estimate, mode, device)
    if(score_model == None):
        return None
    else:
        ys_and_masks = produce_ys_and_masks(location_index, center_longitudes, center_latitudes, cell_size, n,
                                                padded_n, residuals_type, global_mask, year_index, device, nrep,
                                                all_boundary_masks)
        ys = ys_and_masks[0]
        masks = ys_and_masks[1]
        ncs_images = multiple_posterior_sample_with_p_mean_variance_via_mask_and_global_noise(vpsde, score_model,
                                                                                    device, masks,
                                                                                    ys, padded_n, nrep,
                                                                                    nl_estimate[0], nl_estimate[1],
                                                                                    location_index, global_noise, cell_size,
                                                                                    center_longitudes, center_latitudes)
        visualize_mask(masks[0,:,:,:].detach().cpu().numpy().reshape((padded_n,padded_n)), ("mask_" + str(location_index) + ".png"))
        visualize_image(ys[0,:,:,:].detach().cpu().numpy().reshape((padded_n,padded_n)), ("maxima_" + str(location_index) + ".png"))
        return ncs_images

def multiple_RS_ncs_per_location_and_year_with_variables(location_index, nrep, device):

    nl_estimates = load_nl_estimates()
    mean_nl_estimates = aggregate_nl_estimates(nl_estimates, "mean")
    center_longitudes = np.load("data/center_longitudes.npy")
    center_latitudes = np.load("data/center_latitudes.npy")
    all_boundary_masks = np.load("data/all_boundary_masks.npy")
    year_index = 0
    n = 20
    beta_min = .1
    beta_max = 20
    N = 1000
    global_noise = produce_multi_global_noise_across_timesteps(nrep)
    global_mask = np.load("data/global_mask_0.05.npy")
    vpsde = load_sde(beta_min, beta_max, N)
    cell_size = .1
    mode = "eval"
    n = 20
    padded_n = 24
    residuals_type = "residuals2"
    ncs_images = mulitple_RS_ncs_per_location_and_year(location_index, mean_nl_estimates, center_longitudes, center_latitudes, global_noise,
                                 global_mask, year_index, vpsde, device, cell_size, mode, n, padded_n, residuals_type, nrep, all_boundary_masks)
    if(ncs_images != None):
        visualize_image(ncs_images[0,:,:,:].detach().cpu().numpy().reshape((padded_n,padded_n)), ("ncs_" + str(location_index) + ".png"))
    return ncs_images
    

def visualize_image(image, figname):

    fig, ax = plt.subplots()
    ax.imshow(image, vmin = -2, vmax = 6)
    plt.savefig(figname)


def visualize_mask(mask, figname):

    fig, ax = plt.subplots()
    ax.imshow(mask)
    plt.savefig(figname)

def RS_NCS_data_generation_per_location(location_index, calls, reps_per_call, nrep, model_version, device):

    padded_n = 24
    ncs_images = np.zeros((0,1,padded_n,padded_n))
    for call in range(calls):
        current_ncs_images = (multiple_RS_ncs_per_location_and_year_with_variables(location_index, reps_per_call, device))
        if(current_ncs_images != None):
            current_ncs_images = current_ncs_images.detach().cpu().numpy()
            ncs_images = np.concatenate([ncs_images, current_ncs_images], axis = 0)

    location_folder = ("evaluation/data/location_index_" + str(location_index))
    if not os.path.exists(location_folder):
        os.makedirs(location_folder)
    np.save(location_folder + "/ncs_" + model_version + "_mean_nl_" + str(nrep) + ".npy", ncs_images)


def RS_NCS_data_generation_per_window(window_center):

    calls = 2
    reps_per_call = 2
    nrep = 4
    model_version = "model2"
    center_longitudes = np.load("data/center_longitudes.npy")
    center_latitudes = np.load("data/center_latitudes.npy")
    cell_size = .1
    n = 20
    window_matrix = return_window_matrix(window_center, center_longitudes, center_latitudes, cell_size, n)
    location_indices = ((window_matrix[:,:,2]).reshape((n**2))).astype("int")
    for i in range(0, n**2):
        current_location = location_indices[i]
        if(current_location != -1):
            print(current_location)
            device = "cuda:0"
            RS_NCS_data_generation_per_location(current_location, calls, reps_per_call, nrep, model_version, device)


window_center = 1847
RS_NCS_data_generation_per_window(window_center)