import numpy as np
import torch
from helper_functions import *
from produce_global_noise_and_mask import *
import os

def load_mean_nl_estimates():

    RS_folder = append_directory(3)
    n = 20
    image_folder = str(n) + "_by_" + str(n)
    model_version = "model2"
    nl_estimates = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/" + image_folder + "/" + model_version + "/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy"))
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
    print("range")
    print(range_estimate)
    smooth_estimate = nl_estimate[1]
    #smooth estimate is first
    if((smooth_estimate >= 1.5)):
        if((range_estimate < .5)):
            model_version = "model0"
            model_name = "model0_wo_l2_beta_min_max_01_20_01_10_smooth_1.4_2_range_.1_.6_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)
        if(((range_estimate >= .5) & (range_estimate < 1.))):
            model_version = "model1"
            model_name = "model1_beta_min_max_01_20_01_10_smooth_1.5_2_range_.5_1_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)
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


def RS_ncs_per_location_and_year(location_index, nl_estimates, center_longitudes, center_latitudes, global_noise,
                  global_mask, year_index, vpsde, device, cell_size, mode, n, padded_n, residuals_type, nrep,
                  all_boundary_masks):
    print(nrep)
    nl_estimate = nl_estimates[location_index,:]
    score_model = load_score_model_from_nl_estimate(nl_estimate, mode, device)
    print(nl_estimate)
    if((nl_estimate[1] >= 1.5) & (nl_estimate[0] < .5)):
        model_version = "model0"
        model_name = "model0_wo_l2_beta_min_max_01_20_01_10_smooth_1.4_2_range_.1_.6_channel_mask.pth"
        print(model_name)
        score_model = load_score_model(model_version, model_name, mode, device)
    if score_model is None:
        pass
    else:
        y_and_mask = produce_y_and_mask(location_index, center_longitudes,
                                        center_latitudes, cell_size, n,
                                        padded_n, residuals_type, global_mask,
                                        year_index, device, all_boundary_masks)
        y = y_and_mask[0]
        mask = y_and_mask[1]
        ncs_images = posterior_sample_with_p_mean_variance_via_mask_and_global_noise(vpsde, score_model,
                                                                                    device, mask,
                                                                                    y, padded_n, nrep,
                                                                                    nl_estimate[0], nl_estimate[1],
                                                                                    location_index, global_noise, cell_size,
                                                                                    center_longitudes, center_latitudes)
        visualize_mask(mask.detach().cpu().numpy().reshape((padded_n,padded_n)), ("mask_" + str(location_index) + ".png"))
        visualize_mask(all_boundary_masks[location_index,:,:].reshape((n,n)), ("boundary_mask_" + str(location_index) + ".png"))
        visualize_image(y.detach().cpu().numpy().reshape((padded_n,padded_n)), ("maxima_" + str(location_index) + ".png"))
        return ncs_images


def RS_ncs_per_location_and_year_without_global_noise(location_index, nl_estimates, center_longitudes, center_latitudes,
                  year_index, vpsde, device, cell_size, mode, n, padded_n, residuals_type, nrep,
                  all_boundary_masks, global_mask):

    nl_estimate = nl_estimates[location_index,:,]
    score_model = load_score_model_from_nl_estimate(nl_estimate, mode, device)
    y_and_mask = produce_y_and_mask(location_index, center_longitudes,
                                    center_latitudes, cell_size, n,
                                    padded_n, residuals_type, global_mask,
                                    year_index, device, all_boundary_masks)
    y = y_and_mask[0]
    mask = y_and_mask[1]
    print("mean")
    print(nl_estimate)
    ncs_images = posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, mask,
                                                   y, padded_n, nrep, float(nl_estimate[0]), float(nl_estimate[1]))
    visualize_mask(mask.detach().cpu().numpy().reshape((padded_n,padded_n)), ("mask_" + str(location_index) + ".png"))
    visualize_image(y.detach().cpu().numpy().reshape((padded_n,padded_n)), ("maxima_" + str(location_index) + ".png"))
    return ncs_images


def RS_ncs_per_location_and_year_without_global_noise_with_variables(nrep, irep, location_index, year_index, nl_type, alpha = None):


    center_longitudes = np.load("data/center_longitudes.npy")
    center_latitudes = np.load("data/center_latitudes.npy")
    all_boundary_masks = np.load("data/all_boundary_masks.npy")
    global_mask = np.load("data/global_mask_0.05.npy")
    device = "cuda:0"
    cell_size = .1
    mode = "eval"
    n = 20
    padded_n = 24
    beta_min = .1
    beta_max = 20.
    N = 1000
    residuals_type = "residuals2"
    vpsde = load_sde(beta_min, beta_max, N)
    nl_estimates = load_mean_nl_estimates()
    ncs_images = RS_ncs_per_location_and_year_without_global_noise(location_index, nl_estimates, center_longitudes, center_latitudes,
                  year_index, vpsde,
                  device, cell_size, mode, n, padded_n, residuals_type, nrep,
                  all_boundary_masks, global_mask)
    ncs_images = ncs_images.detach().cpu().numpy()
    ncs_images = ncs_images[:,:,2:22,2:22]
    np.save(("evaluation/data/location_index_" + str(location_index) + 
            "/ncs_year_" + str(year_index) + "_model2_mean_nl_no_global_noise_" + str(nrep) + "_" + str(irep) + ".npy" ), ncs_images)


def multiple_RS_ncs_per_location_and_year(location_index, aggregate_nl_estimates, center_longitudes, center_latitudes, global_noise,
                                 global_mask, year_index, vpsde, device, cell_size, mode, n, padded_n, residuals_type, nrep,
                                 all_boundary_masks, grid_longitudes, grid_latitudes):

    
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
                                                                                    center_longitudes, center_latitudes,
                                                                                    grid_longitudes, grid_latitudes)
        visualize_mask(masks[0,:,:,:].detach().cpu().numpy().reshape((padded_n,padded_n)), ("mask_" + str(location_index) + ".png"))
        visualize_mask(all_boundary_masks[location_index,:,:].reshape((n,n)), ("boundary_mask_" + str(location_index) + ".png"))
        visualize_image(ys[0,:,:,:].detach().cpu().numpy().reshape((padded_n,padded_n)), ("maxima_" + str(location_index) + ".png"))
        return ncs_images

def multiple_RS_ncs_per_location_and_year_with_variables(location_index, nrep, device, global_noise):

    nl_estimates = load_nl_estimates()
    mean_nl_estimates = aggregate_nl_estimates(nl_estimates, "mean")
    center_longitudes = np.load("data/center_longitudes.npy")
    center_latitudes = np.load("data/center_latitudes.npy")
    all_boundary_masks = np.load("data/all_boundary_masks.npy")
    grid_longitudes = np.load("data/grid_longitudes.npy")
    grid_latitudes = np.load("data/grid_latitudes.npy")
    year_index = 0
    n = 20
    beta_min = .1
    beta_max = 20
    N = 1000
    global_mask = np.load("data/global_mask_0.05.npy")
    vpsde = load_sde(beta_min, beta_max, N)
    cell_size = .1
    mode = "eval"
    n = 20
    padded_n = 24
    residuals_type = "residuals2"
    ncs_images = multiple_RS_ncs_per_location_and_year(location_index, mean_nl_estimates, center_longitudes, center_latitudes, global_noise,
                                 global_mask, year_index, vpsde, device, cell_size, mode, n, padded_n, residuals_type, nrep, all_boundary_masks,
                                 grid_longitudes, grid_latitudes)
    if(ncs_images != None):
        print(ncs_images[0,0,0,:])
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

def RS_NCS_data_generation_per_location(location_index, reps_per_call, call, model_version, device, global_noise):

    padded_n = 24
    ncs_images = (multiple_RS_ncs_per_location_and_year_with_variables(location_index, reps_per_call, device, global_noise))
    if(ncs_images != None):
        ncs_images = ncs_images.detach().cpu().numpy()
        location_folder = ("evaluation/data/location_index_" + str(location_index))
        if not os.path.exists(location_folder):
            os.makedirs(location_folder)
        np.save((location_folder + "/ncs_" + model_version + "_mean_nl_" + str(call) + "_" + str(reps_per_call) + ".npy"), ncs_images)


def RS_NCS_data_generation_per_window(window_center):

    calls = 20
    reps_per_call = 50
    nrep = 1000
    model_version = "model2"
    center_longitudes = np.load("data/center_longitudes.npy")
    center_latitudes = np.load("data/center_latitudes.npy")
    cell_size = .1
    n = 20
    window_matrix = return_window_matrix(window_center, center_longitudes, center_latitudes, cell_size, n)
    location_indices = ((window_matrix[:,:,2]).reshape((n**2))).astype("int")
    for call in range((calls+40),(calls+45)):
        global_noise = produce_multi_global_noise_across_timesteps(reps_per_call)
        for i in range(0, n**2):
            current_location = location_indices[i]
            if(current_location != -1):
                print(current_location)
                device = "cuda:0"
                RS_NCS_data_generation_per_location(current_location, reps_per_call, call, model_version, device, global_noise)


def local_to_global_NCS_single_replicate(year_index, nl_type, global_noise, index):

    RS_folder = append_directory(3)
    nrep = 1
    device = "cuda:0"
    N = 1000
    beta_min = .1
    beta_max = 20
    center_longitudes = np.load("data/center_longitudes.npy")
    center_latitudes = np.load("data/center_latitudes.npy")

    vpsde = load_sde(beta_min = beta_min, beta_max = beta_max, N= N)
    n = 20
    padded_n = 24
    mode = "eval"
    cell_size = .1
    residuals_type = "residuals2"
    global_mask = np.load("data/global_mask_0.05.npy")
    all_boundary_masks = np.load("data/all_boundary_masks.npy")
    if(nl_type == "mean"):
        nl_estimates = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy"))
        nl_estiamtes = np.mean(nl_estimates)
    elif(nl_type == "global_mean"):
        nl_estimates = np.load((RS_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy"))
        nl_estimates = (np.mean(nl_estimates, axis = (0,1))).reshape((1,2))
    number_of_locations = center_longitudes.shape[0]

    for location_index in range(2500,2750):


        ncs_images = RS_ncs_per_location_and_year(location_index, nl_estimates, center_longitudes, center_latitudes, global_noise,
                                global_mask, year_index, vpsde, device, cell_size, mode, n, padded_n, residuals_type, nrep,
                                all_boundary_masks)
        
        np.save(("evaluation/global/data/ncs_images_replicate_1_" + str(nl_type) + "_location_" + str(location_index) + "_year_" + str(year_index) + "_index_" + str(index) + ".npy"),
                ncs_images.detach().cpu().numpy())


year_index = 0
nrep = 1
#global_noise = np.load("data/global_noise_4_0.npy")
nl_type = "mean"
nrep = 1
#local_to_global_NCS_single_replicate(year_index, nl_type)
global_noise = np.load("data/global_noise_4.npy")
#global_noise = produce_multi_global_noise_across_timesteps(1)
#np.save("data/global_noise_4.npy", global_noise)
index = 4
local_to_global_NCS_single_replicate(year_index, nl_type, global_noise, index)