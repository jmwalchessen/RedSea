import torch as th
import numpy as np
from append_directories import *
from functools import partial
from brown_resnick_data_generation import *
import matplotlib.pyplot as plt

evaluation_folder = append_directory(2)
sys.path.append(evaluation_folder)
import helper_functions

def load_score_model_from_nl_estimate(nl_estimate, mode, device):

    smooth_estimate = nl_estimate[0]
    range_estimate = nl_estimate[1]
    model_name = "brown"
    if((smooth_estimate >= 1.5)):
        if((range_estimate < .5)):
            model_version = "model0"
            print(model_version)
            model_name = "model0_wo_l2_beta_min_max_01_20_01_10_smooth_1.4_2_range_.1_.6_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)
        if(((range_estimate >= .5) & (range_estimate < 1.))):
            model_version = "model1"
            model_name = "model1_beta_min_max_01_20_01_10_smooth_1.5_2_range_.5_1_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)
        elif((range_estimate >= 1.) & (range_estimate < 1.5)):
            model_version = "model2"
            model_name = "model2_wo_l2_beta_min_max_01_20_01_10_smooth_1.5_2_range_1_1.5_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)
        else:
            score_model = None

    elif((smooth_estimate < 1.5) & (smooth_estimate >= 1.)):
        if((range_estimate >= .5) & (range_estimate < 1.)):
            model_version = "model7"
            print(model_version)
            model_name = "model7_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_.4_1.1_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)

        elif((range_estimate >= 1.) & (range_estimate < 1.5)):
            model_version = "model8"
            print(model_version)
            model_name = "model8_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_.9_1.6_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)

        elif((range_estimate >= 1.5)):
            model_version = "model9"
            print(model_version)
            model_name = "model9_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_1.4_2._channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)
        
        else:
            score_model = None

    elif((smooth_estimate < 1.) & (smooth_estimate >= .5)):
        if((range_estimate >= .5) & (range_estimate < 1.)):
            model_version = "model12"
            model_name = "model12_wo_l2_beta_min_max_01_20_01_10_smooth_.4_1.1_range_.4_1.1_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)

        elif((range_estimate >= 1.) & (range_estimate < 1.5)):
            model_version = "model13"
            model_name = "model13_wo_l2_beta_min_max_01_20_01_10_smooth_.4_1.1_range_.9_1.6_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)
        
        elif((range_estimate >= 1.5)):
            model_version = "model13"
            model_name = "model13_wo_l2_beta_min_max_01_20_01_10_smooth_.4_1.1_range_.9_1.6_channel_mask.pth"
            score_model = load_score_model(model_version, model_name, mode, device)
        
        else:
            score_model = None
        
    else:
        score_model = None

    return score_model
sdevp = helper_functions.load_sde(beta_min = .1, beta_max = 20, N = 1000)
#mask is a True/False (1,32,32) vector with .5 randomly missing pixels
#function gen_mask is in image_utils.py, 50 at end of random50 denotes
#50 percent missing
    
def plot_spatial_field(spatial_field, vmin, vmax, figname):

    fig, ax = plt.subplots()
    ax.imshow(spatial_field, vmin = vmin, vmax = vmax)
    plt.savefig(figname)

def plot_masked_spatial_field(spatial_field, mask, vmin, vmax, figname):

    fig, ax = plt.subplots()
    ax.imshow(spatial_field, vmin = vmin, vmax = vmax, alpha = mask)
    plt.savefig(figname)

def pad_matrix(matrix, n, padded_n):

    pad_size = int((padded_n - n)/2)
    matrix = np.pad(matrix, pad_width = ((pad_size,pad_size), (pad_size,pad_size)))
    return matrix

def generate_validation_data(mask_number, process_type, folder_name, n, padded_n, range_value, smooth_value,
                             replicates_per_call, calls, p, validation_data_name, score_model):

    seed_value = int(np.random.randint(0, 100000))
    number_of_replicates = 1
    NCS_folder = append_directory(3)
    image_name = str(n) + "_by_" + str(n)
    boundary_masks = np.load((NCS_folder + "/data/one_tenth/" + image_name + "/masks/boundary_masks.npy"))
    boundary_mask = boundary_masks[mask_number,:,:]
    increment = .1

    if(os.path.exists(os.path.join(os.getcwd(), folder_name)) == False):
        os.makedirs(folder_name)

    if(os.path.exists(os.path.join(os.getcwd(), folder_name, "diffusion")) == False):
        os.mkdir(os.path.join(os.getcwd(), folder_name, "diffusion"))

    if(process_type == "schlather"):

        ref_img = np.log(helper_functions.generate_schlather_process(range_value, smooth_value, seed_value, number_of_replicates, padded_n))
    else:
        ref_img = np.log(helper_functions.generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, padded_n, increment))

    device = "cuda:0"
    mask = (th.bernoulli(p*th.ones(n,n))).numpy()
    np.save((folder_name + "/ref_image.npy"), ref_img[:,:,2:22,2:22].reshape((n,n)))

    conditional_samples = np.zeros((0,1,padded_n,padded_n))
    np.save((folder_name + "/mask.npy"), mask)
    np.save((folder_name + "/seed_value.npy"), np.array([int(seed_value)]))

    mask = (th.from_numpy(np.logical_and(mask, boundary_mask))).int()
    np.save((folder_name + "/mask.npy"), mask.numpy().reshape((n,n)))
    mask = pad_matrix(mask.numpy(), n, padded_n)
    mask = th.from_numpy(mask.reshape((1,1,padded_n,padded_n)))
    refimage = th.from_numpy(ref_img.reshape((1,1,padded_n,padded_n)))
    y = ((th.mul(mask, refimage)).to(device)).float()
    masks = mask.repeat(replicates_per_call,1,1,1)
    ys = y.repeat(replicates_per_call,1,1,1)
    masks = masks.to(device)

    for i in range(0, calls):

        conditional_samples = np.concatenate([conditional_samples, helper_functions.sample_multi_conditionally_multiple_calls(sdevp, score_model,
                                          device, masks, ys, padded_n, replicates_per_call, calls, range_value, smooth_value)], axis = 0)

    
    conditional_samples = conditional_samples[:,:,2:22,2:22]
    np.save((folder_name + "/diffusion/" + validation_data_name), conditional_samples)

    #plot_spatial_field(ref_img.reshape((n,n)), -2, 6, (folder_name + "/ref_image.png"))
    #plot_spatial_field((conditional_samples[0,:,:,:]).reshape((n,n)), -2, 6, (folder_name + "/diffusion_sample.png"))
    #plot_masked_spatial_field(spatial_field = ref_img.reshape((n,n)),
                   #vmin = -2, vmax = 6, mask = mask.int().float().detach().cpu().numpy().reshape((n,n)), figname = (folder_name + "/partially_observed_field.png"))
    


def generate_validation_data_with_variables(i, range_value, smooth_value, mask_number):

    process_type = "brown"
    folder_name = "data/conditional/ref_image" + str(i)
    n = 20
    padded_n = 24
    range_value = .25
    smooth_value = 1.75
    replicates_per_call = 50
    nrep = 1000
    calls = 20
    p = .05
    device = "cuda:0"
    parameter = np.array([smooth_value, range_value])
    score_model = load_score_model_from_nl_estimate(parameter, "eval", device)
    if((range_value < .5) & (smooth_value > 1.5)):
        model_version = "model0"
        model_name = "model0_wo_l2_beta_min_max_01_20_01_10_smooth_1.4_2_range_.1_.6_channel_mask.pth"
        score_model = load_score_model(model_version, model_name, "eval", device)
    validation_data_name = ("conditional_ncs_range_" + str(range_value) + "_smooth_" + str(smooth_value) + "_"
                            + str(p) + "_mask_" + str(mask_number) + "_nrep_" + str(nrep) + ".npy")
    generate_validation_data(mask_number, process_type, folder_name, n, padded_n, range_value, smooth_value,
                             replicates_per_call, calls, p, validation_data_name, score_model)


i = 40
smooth_value = 1.75
range_value = .25
mask_number = 1938
generate_validation_data_with_variables(i, range_value, smooth_value, mask_number)