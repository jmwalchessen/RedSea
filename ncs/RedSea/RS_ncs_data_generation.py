import numpy as np
from helper_functions import *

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

def load_score_model_from_nl_estimate(nl_estimate, mode):

    range_estimate = nl_estimate[0]
    smooth_estimate = nl_estimate[1]

    if(((range_estimate > .5) & (range_estimate < 1.))):
        if((smooth_estimate > 1.5)):
            model_version = "model1"
            model_name = "model1_beta_min_max_01_20_01_10_smooth_1.5_2_range_.5_1_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode)

    return score_model

#global mask is (1000,4379)
def apply_global_mask(window_matrix, global_mask, n):

    mask = (global_mask[window_matrix.flatten()]).reshape((n,n))
    return mask

def pad_array(m, n, padded_n):

    pad_size = int((padded_n-n)/2)
    m = np.pad(m, ((0,0),(0,0),(pad_size,pad_size),(pad_size,pad_size)))
    return m

def RS_ncs_sample(location_index, nl_estimates, center_longitudes, center_latitudes, global_noise,
                  global_mask, year_index):


    cell_size = .1
    device = "cuda:0"
    beta_min = .1
    beta_max = 20
    N = 1000
    vpsde = load_sde(beta_min, beta_max, N)
    mode = "eval"
    print(nl_estimates.shape)
    nl_estimate = nl_estimates[location_index,:,]
    score_model = load_score_model_from_nl_estimate(nl_estimate, mode)
    range_value = nl_estimate[0]
    smooth_value = nl_estimate[1]
    num_samples = 1
    n = 20
    padded_n = 24
    residuals_type = "residuals2"
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type)
    yearly_maxima = maxima_and_mask[0]
    mask = apply_global_mask(window_matrix,global_mask)
    mask = pad_array(mask, n, padded_n)
    maxima = pad_array(yearly_maxima[year_index,:,:], n, padded_n)
    y = np.multiply(maxima, mask)
    ncs_image = posterior_sample_with_p_mean_variance_via_mask_and_global_noise(vpsde, score_model,
                                                                                 device, mask,
                                                   y, padded_n, num_samples, range_value, smooth_value,
                                                   location_index, global_noise, cell_size,
                                                   center_longitudes, center_latitudes)
    return ncs_image


location_index = 1000
nl_estimates = load_nl_estimates()
mean_nl_estimates = aggregate_nl_estimates(nl_estimates, "mean")
centers = return_all_centers()
center_longitudes = centers[0]
center_latitudes = centers[1]
year_index = 0
global_noise = np.load("data/global_noise.npy")
global_mask = np.load("data/global_mask_0.05.npy")
ncs_image = RS_ncs_sample(location_index, mean_nl_estimates, center_longitudes, center_latitudes, global_noise,
                          global_mask, year_index)
print(ncs_image)