import numpy as np
import torch
import subprocess
from append_directories import *
eval_folder = append_directory(2)
import sys
sys.path.append(eval_folder)
import helper_functions

def log_transformation(images):

    images = np.log(np.where(images !=0, images, np.min(images[images != 0])))

    return images

def generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n):

    subprocess.run(["Rscript", "brown_resnick_data_generation.R", str(round(range_value, 2)),
                    str(smooth_value), str(number_of_replicates), str(seed_value)],
                    check = True, capture_output = True, text = False)
    images = np.load("temporary_brown_resnick_samples.npy")
    os.remove("temporary_brown_resnick_samples.npy")
    images = images.reshape((number_of_replicates,1,n,n))
    return images

def search_within_brown_resnick_images(brimages,mask):

    nrep = brimages.shape[0]
    ivalue = -1
    for irep in range(nrep):
        y = ((np.multiply(np.log(brimages[0:1,:,:,:]),mask)).flatten())
        if(np.any(y>3.) == True):
            ivalue = irep
            break
    return ivalue

def generate_masked_extreme_brown_resnick(range_value, smooth_value, seed_value, number_of_replicates, n, mask):

    brimages = generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n)
    value = -1
    while(value == -1):
        brimages = generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n)
        value = search_within_brown_resnick_images(brimages,mask)
    return brimages[value:(value+1),:,:,:]

def produce_mask(p, n):

    mask = (torch.bernoulli(p*torch.ones((1,1,n,n)))).numpy()
    return mask


def load_score_model_from_parameters(parameters, mode, device):

    range_estimate = parameters[0]
    smooth_estimate = parameters[1]

    if((smooth_estimate >= 1.5)):
        if((range_estimate < .5)):
            model_version = "model0"
            model_name = "model0_wo_l2_beta_min_max_01_20_01_10_smooth_.1_.6_range_1.4_2._channel_mask.pth"
        if(((range_estimate >= .5) & (range_estimate < 1.))):
            model_version = "model1"
            model_name = "model1_beta_min_max_01_20_01_10_smooth_1.5_2_range_.5_1_channel_mask.pth"
            score_model = helper_functions.load_score_model(model_version, model_name, mode, device)
        elif((range_estimate >= 1.) & (range_estimate < 1.5)):
            model_version = "model2"
            model_name = "model2_wo_l2_beta_min_max_01_20_01_10_smooth_1.5_2_range_1_1.5_channel_mask.pth"
            score_model = helper_functions.load_score_model(model_version, model_name, mode, device)
        else:
            score_model = None

    elif((smooth_estimate < 1.5) & (smooth_estimate >= 1.)):
        if((range_estimate >= .5) & (range_estimate < 1.)):
            model_version = "model7"
            model_name = "model7_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_.4_1.1_channel_mask.pth"
            score_model = helper_functions.load_score_model(model_version, model_name, mode, device)

        elif((range_estimate >= 1.) & (range_estimate < 1.5)):
            model_version = "model8"
            model_name = "model8_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_.9_1.6_channel_mask.pth"
            score_model = helper_functions.load_score_model(model_version, model_name, mode, device)

        elif((range_estimate >= 1.5)):
            model_version = "model9"
            model_name = "model9_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_.9_1.6_channel_mask.pth"
            score_model = helper_functions.load_score_model(model_version, model_name, mode, device)

    elif((smooth_estimate < 1.) & (smooth_estimate >= .5)):
        if((range_estimate >= .5) & (range_estimate < 1.)):
            model_version = "model12"
            model_name = "model12_wo_l2_beta_min_max_01_20_01_10_smooth_.4_1.1_range_.4_1.1_channel_mask.pth"
            score_model = helper_functions.load_score_model(model_version, model_name, mode, device)

        elif((range_estimate >= 1.) & (range_estimate < 1.5)):
            model_version = "model13"
            model_name = "model13_wo_l2_beta_min_max_01_20_01_10_smooth_.4_1.1_range_.9_1.6_channel_mask.pth"
            score_model = helper_functions.load_score_model(model_version, model_name, mode, device)
        
        elif((range_estimate >= 1.5)):
            model_version = "model13"
            model_name = "model13_wo_l2_beta_min_max_01_20_01_10_smooth_.4_1.1_range_.9_1.6_channel_mask.pth"
            score_model = helper_functions.load_score_model(model_version, model_name, mode, device)
        
        else:
            score_model = None
        
    else:
        score_model = None

    return score_model

def generate_ncs_from_masked_extreme_brown_resnick(range_value, smooth_value, p, nrep, device):

    n = 20
    mask = produce_mask(p, n)
    seed_value = int(np.random.randint(0,10000,1))
    mebr_nrep = 10
    br_image = generate_masked_extreme_brown_resnick(range_value, smooth_value, seed_value, mebr_nrep, n, mask)
    br_image = torch.log(torch.from_numpy(br_image))
    calls = int(nrep/replicates_per_call)
    replicates_per_call = 1000
    y = (torch.mul(mask, br_image).to(device)).float()
    beta_min = .1
    beta_max = 20.
    N = 1000
    sdevp = helper_functions.load_sde(beta_min, beta_max, N)
    parameters = np.array([[range_value, smooth_value]])
    score_model = load_score_model_from_parameters(parameters, "eval", device)

    for i in range(0, calls):

        conditional_samples = np.concatenate([conditional_samples, helper_functions.sample_conditionally_multiple_calls(sdevp, score_model, device, mask, y, n,
                                          replicates_per_call, calls, range_value, smooth_value)], axis = 0)
    return br_image, mask, conditional_samples



