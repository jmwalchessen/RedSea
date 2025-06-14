import torch as th
import numpy as np
import subprocess
import os
from append_directories import *
from process_red_sea_data import *


def visualize_image(image, figname):

    fig, ax = plt.subplots()
    ax.imshow(image, vmin = -2, vmax = 6)
    plt.savefig(figname)


def visualize_mask(mask, figname):

    fig, ax = plt.subplots()
    ax.imshow(mask)
    plt.savefig(figname)

def return_index(long, lat, grid_longitudes, grid_latitudes):
    index = np.argwhere((np.abs(grid_latitudes - lat) < .01) & (np.abs(grid_longitudes - long) < .01))
    return index


def apply_global_noise(window_matrix, global_noise, grid_longitudes, grid_latitudes, n, t,nrep):

    noise = np.zeros((nrep,1,n,n))
    for i in range(n):
        for j in range(n):
            index = return_index(window_matrix[i,j,1], window_matrix[i,j,0],grid_longitudes,grid_latitudes)
            noise[:,0,i,j] = global_noise[:,t,index[0,0],index[0,1]]    

    noise = (th.from_numpy(noise)).float()
    return noise

#get trained score model
def load_score_model(model_version, model_name, mode, device):

    ncs_folder = ((append_directory(2)).split("/RedSea/evaluation"))[0]
    sys.path.append(ncs_folder)
    from models import ncsnpp
    from configs.vp import ncsnpp_config
    config = ncsnpp_config.get_config()
    score_model = th.nn.DataParallel((ncsnpp.NCSNpp(config)).to(device))
    score_model.load_state_dict(th.load((ncs_folder + "/trained_score_models/vpsde/" + model_version
                                         + "/" + model_name)))
    if(model_version == "model2"):
        config = ncsnpp_config_model2.get_config()
    if(mode == "train"):
        score_model.train()
    else:
        score_model.eval()
    return score_model

def load_sde(beta_min, beta_max, N):
    ncs_folder = ((append_directory(2)).split("/RedSea/evaluation"))[0]
    sys.path.append(ncs_folder)
    import sde_lib
    sdevp = sde_lib.VPSDE(beta_min=beta_min, beta_max=beta_max, N=N)
    return sdevp


def p_mean_and_variance_from_score_via_mask(vpsde, score_model, device, masked_xt, mask, y, t,
                                            range_value, smooth_value):

    num_samples = masked_xt.shape[0]
    timestep = ((th.tensor([t])).repeat(num_samples)).to(device)
    reps = masked_xt.shape[0]
    #need mask to be same size as masked_xt
    mask = mask.repeat((reps,1,1,1))
    parameter_masks = th.cat([range_value*mask,smooth_value*mask], dim = 1)
    masked_xt_and_mask = th.cat([masked_xt, parameter_masks], dim = 1)
    with th.no_grad():
        score_and_mask = score_model(masked_xt_and_mask, timestep)
    
    #first channel is score, second channel is mask
    score = score_and_mask[:,0:1,:,:]
    #reduce dimension of mask
    mask = mask[0:1,:,:,:]
    unmasked_p_mean = (1/th.sqrt(th.tensor(vpsde.alphas[t])))*(masked_xt + th.square(th.tensor(vpsde.sigmas[t]))*score)
    masked_p_mean = th.mul((1-mask), unmasked_p_mean) + th.mul(mask, y)
    unmasked_p_variance = (th.square(th.tensor(vpsde.sigmas[t])))*th.ones_like(masked_xt)
    masked_p_variance = th.mul((1-mask), unmasked_p_variance)
    return masked_p_mean, masked_p_variance


def multiple_p_mean_and_variance_from_score_via_mask(vpsde, score_model, device, masked_xt, masks, ys, t,
                                                     range_value, smooth_value):

    num_samples = masked_xt.shape[0]
    timestep = ((th.tensor([t])).repeat(num_samples)).to(device)
    reps = masked_xt.shape[0]
    parameter_masks = th.cat([range_value*masks, smooth_value*masks], dim = 1)
    masked_xt_and_mask = th.cat([masked_xt, parameter_masks], dim = 1)
    with th.no_grad():
        score_and_mask = score_model(masked_xt_and_mask, timestep)
    
    #first channel is score, second channel is mask
    score = score_and_mask[:,0:1,:,:]
    squared_sigmat = (th.square(th.tensor(vpsde.sigmas[t]))).to(device)
    sqrt_alphat = (th.sqrt(th.tensor(vpsde.alphas[t]))).to(device)
    unmasked_p_mean = (1/sqrt_alphat)*(masked_xt + squared_sigmat*score)
    masked_p_mean = th.mul((1-masks), unmasked_p_mean) + th.mul(masks, ys)
    unmasked_p_variance = squared_sigmat*th.ones_like(masked_xt)
    masked_p_variance = th.mul((1-masks), unmasked_p_variance)
    return masked_p_mean, masked_p_variance

def sample_with_p_mean_variance_via_mask(vpsde, score_model, device, masked_xt, mask, y, t, num_samples,
                                         range_value, smooth_value):

    p_mean, p_variance = p_mean_and_variance_from_score_via_mask(vpsde, score_model, device, masked_xt, 
                                                                 mask, y, t, range_value, smooth_value)
    std = th.exp(0.5 * th.log(p_variance))
    noise = th.randn_like(masked_xt)
    #just to make sure that the masked values aren't perturbed by the noise, the variance should already be masked though
    masked_noise = th.mul((1-mask), noise)
    sample = p_mean + std*masked_noise
    return sample

def sample_with_p_mean_variance_via_mask_and_global_noise(vpsde, score_model, device, masked_xt, mask, y, t, num_samples,
                                         range_value, smooth_value, location_index, global_noise, cell_size, n, center_longitudes,
                                         center_latitudes, grid_latitudes, grid_longitudes):

    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    p_mean, p_variance = p_mean_and_variance_from_score_via_mask(vpsde, score_model, device, masked_xt, 
                                                                 mask, y, t, range_value, smooth_value)
    std = th.exp(0.5 * th.log(p_variance))
    noise = (apply_global_noise(window_matrix, global_noise, grid_longitudes, grid_latitudes, n, t, 1)).to(device)
    #just to make sure that the masked values aren't perturbed by the noise, the variance should already be masked though
    masked_noise = th.mul((1-mask), noise)
    sample = p_mean + std*masked_noise
    return sample

def multiple_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, masked_xt, masks, ys, t, range_value, smooth_value):

    p_mean, p_variance = multiple_p_mean_and_variance_from_score_via_mask(vpsde, score_model, device, masked_xt, masks, ys, t, range_value, smooth_value)
    std = th.exp(0.5 * th.log(p_variance))
    noise = th.randn_like(masked_xt)
    #just to make sure that the masked values aren't perturbed by the noise, the variance should already be masked though
    masked_noise = th.mul((1-masks), noise)
    sample = p_mean + std*masked_noise
    return sample


def multiple_sample_with_p_mean_variance_via_mask_and_global_noise(vpsde, score_model, device, masked_xt, masks, ys, t,
                                                                   range_value, smooth_value, location_index, global_noise,
                                                                   cell_size, n, center_longitudes, center_latitudes, grid_longitudes,
                                                                   grid_latitudes):

    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    p_mean, p_variance = multiple_p_mean_and_variance_from_score_via_mask(vpsde, score_model, device, masked_xt, masks, ys, t, range_value, smooth_value)
    std = th.exp(0.5 * th.log(p_variance))
    nrep = masks.shape[0]
    noise = (apply_global_noise(window_matrix, global_noise, grid_longitudes, grid_latitudes, n, t, nrep)).to(device)
    #just to make sure that the masked values aren't perturbed by the noise, the variance should already be masked though
    masked_noise = th.mul((1-masks), noise)
    sample = p_mean + std*masked_noise
    return sample


def posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, mask,
                                                   y, n, num_samples, range_value, smooth_value):

    unmasked_xT = th.randn((num_samples, 1, n, n)).to(device)
    masked_xT = th.mul((1-mask), unmasked_xT) + th.mul(mask, y)
    masked_xt = masked_xT
    for t in range((vpsde.N-1), 0, -1):
        masked_xt = sample_with_p_mean_variance_via_mask(vpsde, score_model, device, masked_xt,
                                                         mask, y, t, num_samples, range_value,
                                                         smooth_value)

    return masked_xt

def posterior_sample_with_p_mean_variance_via_mask_and_global_noise(vpsde, score_model, device, mask,
                                                   y, n, num_samples, range_value, smooth_value,
                                                   location_index, global_noise, cell_size,
                                                   center_longitudes, center_latitudes):

    #RS_folder = append_directory(3)
    grid_longitudes = np.load(("data/grid_longitudes.npy"))
    grid_latitudes = np.load(("data/grid_latitudes.npy"))
    unmasked_xT = th.randn((num_samples, 1, n, n)).to(device)
    masked_xT = th.mul((1-mask), unmasked_xT) + th.mul(mask, y)
    masked_xt = masked_xT

    for t in range((vpsde.N-1), 0, -1):
        masked_xt = sample_with_p_mean_variance_via_mask_and_global_noise(vpsde, score_model, device,
                                                                          masked_xt, mask, y, t,
                                                                          num_samples, range_value,
                                                                          smooth_value, location_index,
                                                                          global_noise, cell_size, n,
                                                                          center_longitudes,
                                                                          center_latitudes,
                                                                          grid_longitudes,
                                                                          grid_latitudes)

    return masked_xt

def multiple_posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, masks,
                                                            ys, n, range_value, smooth_value):

    nrep = masks.shape[0]
    unmasked_xT = th.randn((nrep, 1, n, n)).to(device)
    masked_xT = th.mul((1-masks), unmasked_xT) + th.mul(masks, ys)
    masked_xt = masked_xT
    for t in range((vpsde.N-1), 0, -1):
        masked_xt = multiple_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, masked_xt,
                                                                  masks, ys, t, range_value, smooth_value)

    return masked_xt


def multiple_posterior_sample_with_p_mean_variance_via_mask_and_global_noise(vpsde, score_model, device, masks,
                                                                             ys, n, num_samples, range_value,
                                                                             smooth_value, location_index, global_noise,
                                                                             cell_size, center_longitudes, center_latitudes,
                                                                             grid_longitudes, grid_latitudes):

    nrep = masks.shape[0]
    unmasked_xT = th.randn((nrep, 1, n, n)).to(device)
    masked_xT = th.mul((1-masks), unmasked_xT) + th.mul(masks, ys)
    masked_xt = masked_xT
    for t in range((vpsde.N-1), 0, -1):
        if((t %100) == 0):
            visualize_mask(masks[0,:,:,:].detach().cpu().numpy().reshape((n,n)), ("mask_" + str(t) + ".png"))
            visualize_image(masked_xt[0,:,:,:].detach().cpu().numpy().reshape((n,n)), ("image_" + str(t) + ".png"))
            visualize_image(ys[0,:,:,:].detach().cpu().numpy().reshape((n,n)), ("maxima_" + str(t) + ".png"))
        masked_xt = multiple_sample_with_p_mean_variance_via_mask_and_global_noise(vpsde, score_model, device, masked_xt, masks, ys, t,
                                                                   range_value, smooth_value, location_index, global_noise,
                                                                   cell_size, n, center_longitudes, center_latitudes, grid_longitudes,
                                                                   grid_latitudes)

    return masked_xt
    

def sample_unconditionally_multiple_calls(vpsde, score_model, device, mask, y, n,
                                          num_samples_per_call, calls, range_value,
                                          smooth_value):
    
    diffusion_samples = th.zeros((0, 1, n, n))
    for call in range(0, calls):
        current_diffusion_samples = posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model,
                                                                                   device, mask, y, n,
                                                                                   num_samples_per_call,
                                                                                   range_value,
                                                                                   smooth_value)
        diffusion_samples = th.cat([current_diffusion_samples.detach().cpu(),
                                    diffusion_samples],
                                    dim = 0)
    return diffusion_samples


def generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n, increment):

    subprocess.run(["Rscript", "brown_resnick_data_generation.R", str(range_value),
                    str(smooth_value), str(number_of_replicates), str(seed_value), str(n**2), str(increment)],
                    check = True, capture_output = True, text = False)
    images = np.load("temporary_brown_resnick_images.npy")
    os.remove("temporary_brown_resnick_images.npy")
    images = images.reshape((number_of_replicates,1,n,n))
    return images

def pwd_command():

    subprocess.run(["pwd"], shell = True)