import torch as th
import numpy as np
from append_directories import *
from functools import partial
import matplotlib.pyplot as plt

evaluation_folder = append_directory(2)
sys.path.append(evaluation_folder)
from helper_functions import *
vpsde = load_sde(beta_min = .1, beta_max = 20, N = 1000)

import torch as th
import numpy as np
from append_directories import *
from functools import partial
import matplotlib.pyplot as plt
from helper_functions import *
import scipy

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

vpsde = load_sde(beta_min = .1, beta_max = 20, N = 1000)

def load_npfile(npfile):
    nparray = np.load(npfile)
    return nparray

def generate_mask(p, n, padded_n):

    pad_size = int((padded_n - n)/2)
    mask = th.nn.functional.pad(th.bernoulli(p*th.ones(n,n)), (pad_size,pad_size,pad_size,pad_size))
    return mask

def generate_boundary_mask(p, n, padded_n, all_boundary_masks, location_index):

    boundary_mask = th.from_numpy(all_boundary_masks[location_index,:,:])
    p_mask = th.bernoulli(p*th.ones(n,n))
    mask = th.logical_and(p_mask,boundary_mask)
    pad_size = int((padded_n - n)/2)
    mask = th.nn.functional.pad(mask, (pad_size,pad_size,pad_size,pad_size))
    return mask

def generate_boundary_masks(p, n, padded_n, all_boundary_masks, nmasks):

    number_of_locations = all_boundary_masks.shape[0]
    location_indices = np.random.randint(0, number_of_locations, nmasks)
    masks = np.zeros((nmasks,1,padded_n,padded_n))
    for i,location_index in enumerate(location_indices):
        masks[i,:,:,:] = (generate_boundary_mask(p,n,padded_n,all_boundary_masks,location_index)).reshape((1,1,padded_n,padded_n))
    return masks

def generate_mask(p, n, padded_n):

    pad_size = int((padded_n - n)/2)
    mask = th.nn.functional.pad(th.bernoulli(p*th.ones(n,n)), (pad_size,pad_size,pad_size,pad_size))
    return mask

def generate_masks(p, n, padded_n, nmasks):

    masks = th.zeros((nmasks,1,padded_n,padded_n))
    for i in range(nmasks):
        masks[i,:,:,:] = (generate_mask(p,n, padded_n)).reshape((1,1,padded_n,padded_n))
    return masks

def generate_masks_with_percentage_interval(p_begin, p_end, n, padded_n, nmasks):

    masks = th.zeros((nmasks,1,padded_n,padded_n))
    for i in range(nmasks):
        p = float(np.round(((p_end-p_begin)*np.random.rand(1) + p_begin), decimals = 2))
        masks[i,:,:,:] = (generate_mask(p,n, padded_n)).reshape((1,1,padded_n,padded_n))
    return masks

def generate_boundary_masks_with_percentage_interval(p_begin, p_end, n, padded_n, nmasks,
                                                     all_boundary_masks):

    number_of_locations = all_boundary_masks.shape[0]
    location_indices = np.random.randint(0, number_of_locations, nmasks)
    masks = th.zeros((nmasks,1,padded_n,padded_n))
    for i, location_index in enumerate(location_indices):
        p = float(np.round(((p_end-p_begin)*np.random.rand(1) + p_begin), decimals = 2))
        masks[i,:,:,:] = (generate_boundary_mask(p,n, padded_n, all_boundary_masks, location_index)).reshape((1,1,padded_n,padded_n))
    return masks


def generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n, increment):

    subprocess.run(["Rscript", "brown_resnick_data_generation.R", str(range_value),
                    str(smooth_value), str(number_of_replicates), str(seed_value), str(n**2), str(increment)],
                    check = True, capture_output = True, text = False)
    images = np.load("temporary_brown_resnick_images.npy")
    os.remove("temporary_brown_resnick_images.npy")
    images = images.reshape((number_of_replicates,1,n,n))
    return images

def produce_parameters_via_lhs(number_of_parameters, range_boundary_start, range_boundary_end,
                               smooth_boundary_start, smooth_boundary_end):

    lhs_sampler = scipy.stats.qmc.LatinHypercube(d = 2)
    parameter_matrix = lhs_sampler.random(n = number_of_parameters)
    parameter_matrix[:,0] = (range_boundary_end-range_boundary_start)*parameter_matrix[:,0] + range_boundary_start
    parameter_matrix[:,1] = (smooth_boundary_end-smooth_boundary_start)*parameter_matrix[:,1] + smooth_boundary_start
    parameter_matrix = np.round(parameter_matrix, decimals = 2)
    return parameter_matrix

def produce_parameters_via_lhs_for_evaluation(number_of_parameters, range_boundary_start, range_boundary_end,
                               smooth_boundary_start, smooth_boundary_end):

    parameters = produce_parameters_via_lhs(number_of_parameters, range_boundary_start, range_boundary_end,
                               smooth_boundary_start, smooth_boundary_end)
    parameters = np.round(parameters, decimals = 2)
    range_values = (parameters[:,0]).tolist()
    smooth_values = (parameters[:,1]).tolist()
    return range_values, smooth_values

def generate_ncs_images(ref_folder, vpsde, score_model, range_value,
                        smooth_value, ncs_images_file, batches_per_call, calls, n, device):

    mask = load_npfile((ref_folder + "/mask.npy"))
    ref_image = np.log(load_npfile((ref_folder + "/ref_image.npy")))
    masked_image = np.multiply(mask, ref_image)
    device = "cuda:0"
    ncs_images = np.zeros(((batches_per_call*calls),n,n))

    mask = (th.from_numpy((mask.reshape((1,1,n,n))))).float().to(device)
    masked_image = (th.from_numpy((masked_image.reshape((1,1,n,n))))).float().to(device)

    for i in range(calls):
        ncs_images[i*batches_per_call:(i+1)*batches_per_call,:,:] = ((posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, mask,
                                                                                                                     masked_image, n, batches_per_call,
                                                                                                                     range_value, smooth_value)).detach().cpu().numpy()).reshape((batches_per_call,n,n))
        
    
    np.save(ncs_images_file, ncs_images)


def generate_ncs_images_multiple_files(vpsde, score_model, model_version, model_name, range_value,
                                        smooth_value, batches_per_call, calls, n, device, ref_numbers):
    
    nrep = (batches_per_call * calls)
    score_model = load_score_model("brown", (model_version + "/" + model_name), "eval")
    for ref_number in range(ref_numbers):

        ref_folder = ("data/" + model_version + "/ref_image" + str(ref_number))
        ncs_images_file = (ref_folder + "/ncs_images_range_" + str(range_value) +
                           "_smooth_" + str(smooth_value) + "_" + str(nrep) + ".npy")
        generate_ncs_images(ref_folder, vpsde, score_model, range_value,
                            smooth_value, ncs_images_file, batches_per_call,
                            calls, n, device)

def return_observed_values(masks, brimages, nrep, padded_n):

    observed_images = th.zeros((nrep,1,padded_n,padded_n))
    for irep in range(nrep):
        observed_images[irep,:,:,:] = (th.mul(masks[irep,:,:,:], brimages[irep,:,:,:]))
    return observed_images

def visualize_mask(mask, n):

    fig, ax = plt.subplots()
    ax.imshow(mask.reshape((n,n)))
    plt.savefig("mask.png")

def visualize_masked_image(mask, image, irep, figname):

    fig, ax = plt.subplots()
    ax.imshow(image, alpha = mask, vmin = -2, vmax = 6)
    plt.savefig(figname + str(irep) + ".png")
    plt.clf()

def visualize_masked_images(masks,images, fig):

    n = masks.shape[2]
    for irep in range(masks.shape[0]):
        visualize_masked_image(masks[irep,:,:].reshape((n,n)),images[irep,:,:].reshape((n,n)), irep, fig)


def visualize_images(images, figname):

    for irep in range(images.shape[0]):
        fig, ax = plt.subplots()
        ax.imshow(images[irep,:,:], vmin = -2, vmax = 6)
        plt.savefig(figname + str(irep) + ".png")
        plt.clf()


def generate_unconditional_ncs_images(vpsde, n, range_value, smooth_value, model_name,
                                      model_version, number_of_replicates, p_begin, p_end,
                                      padded_n, increment):

    device = "cuda:0"
    seed_value = int(np.random.randint(0,10000))
    brimages = generate_brown_resnick_process(range_value, smooth_value, seed_value,
                                               number_of_replicates, padded_n, increment)
    masks = generate_masks_with_percentage_interval(p_begin, p_end, n, padded_n, number_of_replicates)
    masks = masks.float()
    brimages = (th.from_numpy(np.log(brimages))).float()
    score_model = load_score_model("brown", (model_version + "/" + model_name), "eval")
    ys = return_observed_values(masks, brimages, number_of_replicates, padded_n)
    ys = ys.float().to(device)
    masks = masks.to(device)
    brimages = brimages.to(device)
    ncs_images = multiple_posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device,
                                                                         masks, ys, padded_n, range_value,
                                                                         smooth_value)
    return ncs_images


def generate_unconditional_ncs_images_multi(vpsde, model_name, model_version, n, range_values, smooth_values,
                                                  number_of_replicates, p_begin, p_end, padded_n, increment):


    for i, range_value in enumerate(range_values):
        ncs_file = ("data/unconditional/" + model_version + "/unconditional_" + model_version +
                    "_ncs_images_range_" + str(range_value) + "_smooth_" + str(smooth_values[i]) + "_p_" 
                    + str(p_begin) + "_" + str(p_end) + "_" + str(number_of_replicates) + ".npy")
        ncs_images = generate_unconditional_ncs_images(vpsde, n, range_value, smooth_values[i], model_name,
                                                       model_version, number_of_replicates, p_begin, p_end,
                                                       padded_n, increment)
        ncs_images = ncs_images.detach().cpu().numpy()
        np.save(ncs_file,ncs_images)


def generate_unconditional_ncs_images_multi_with_variables():

    p_begin = .01
    p_end = .1
    beta_min = .1
    beta_max = 20
    N = 1000
    range_values = [.75,.95,.95,.55,.55]
    smooth_values = [1.75,1.55,1.95,1.95,1.55]
    model_version = "model1"
    model_name = "model1_beta_min_max_01_20_01_10_smooth_1.5_2_range_.5_1_channel_mask.pth"
    vpsde = load_sde(beta_min, beta_max, N)
    number_of_replicates = 4000
    n = 20
    padded_n = 24
    increment = .1
    generate_unconditional_ncs_images_multi(vpsde, model_name, model_version, n, range_values, smooth_values,
                                            number_of_replicates, p_begin, p_end, padded_n, increment)


def generate_unconditional_boundary_ncs_images(vpsde, n, range_value, smooth_value, model_name,
                                      model_version, number_of_replicates, p_begin, p_end,
                                      padded_n, increment, all_boundary_masks):

    device = "cuda:0"
    seed_value = int(np.random.randint(0,10000))
    brimages = generate_brown_resnick_process(range_value, smooth_value, seed_value,
                                               number_of_replicates, padded_n, increment)
    masks = generate_boundary_masks_with_percentage_interval(p_begin, p_end, n, padded_n, number_of_replicates,
                                                             all_boundary_masks)
    masks = masks.float()
    brimages = (th.from_numpy(np.log(brimages))).float()
    score_model = load_score_model("brown", (model_version + "/" + model_name), "eval")
    ys = return_observed_values(masks, brimages, number_of_replicates, padded_n)
    ys = ys.float().to(device)
    masks = masks.to(device)
    brimages = brimages.to(device)
    ncs_images = multiple_posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device,
                                                                         masks, ys, padded_n, range_value,
                                                                         smooth_value)
    return ncs_images


def generate_unconditional_boundary_ncs_images_multi(vpsde, model_name, model_version, n, range_values, smooth_values,
                                                  number_of_replicates, p_begin, p_end, padded_n, increment,
                                                  all_boundary_masks):

    for i, range_value in enumerate(range_values):
        ncs_file = ("data/unconditional/" + model_version + "/unconditional_boundary_" + model_version +
                    "_ncs_images_range_" + str(range_value) + "_smooth_" + str(smooth_values[i]) + "_p_" 
                    + str(p_begin) + "_" + str(p_end) + "_" + str(number_of_replicates) + ".npy")
        ncs_images = generate_unconditional_boundary_ncs_images(vpsde, n, range_value, smooth_values[i], model_name,
                                                       model_version, number_of_replicates, p_begin, p_end,
                                                       padded_n, increment, all_boundary_masks)
        ncs_images = ncs_images.detach().cpu().numpy()
        np.save(ncs_file,ncs_images)


def generate_unconditional_boundary_ncs_images_multi_with_variables():

    p_begin = .01
    p_end = .1
    beta_min = .1
    beta_max = 20
    N = 1000
    range_values = [.5,1.,1.,.5,.75]
    smooth_values = [.5,.5,1.,1.,.75]
    model_version = "model12"
    model_name = "model12_wo_l2_beta_min_max_01_20_01_10_smooth_.4_1.1_range_.4_1.1_channel_mask.pth"
    ncs_folder = append_directory(3)
    all_boundary_masks = np.load((ncs_folder + "/RedSea/data/all_boundary_masks.npy"))
    vpsde = load_sde(beta_min, beta_max, N)
    number_of_replicates = 100
    n = 20
    padded_n = 24
    increment = .1
    generate_unconditional_boundary_ncs_images_multi(vpsde, model_name, model_version, n, range_values, smooth_values,
                                            number_of_replicates, p_begin, p_end, padded_n, increment, all_boundary_masks)

generate_unconditional_boundary_ncs_images_multi_with_variables()