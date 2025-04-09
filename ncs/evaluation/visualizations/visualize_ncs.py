import torch as th
import numpy as np
from append_directories import *
from functools import partial
import matplotlib.pyplot as plt
import subprocess
evaluation_folder = append_directory(2)
sys.path.append(evaluation_folder)
import helper_functions
score_model = helper_functions.load_score_model("brown", "model1/model1_beta_min_max_01_20_01_10_smooth_1.5_2_range_.5_1_channel_mask.pth", "eval")
#mask is a True/False (1,32,32) vector with .5 randomly missing pixels
#function gen_mask is in image_utils.py, 50 at end of random50 denotes
#50 percent missing

def generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n, increment):

    subprocess.run(["Rscript", "brown_resnick_data_generation.R", str(range_value),
                    str(smooth_value), str(number_of_replicates), str(seed_value), str(n**2), str(increment)],
                    check = True, capture_output = True, text = False)
    images = np.load("temporary_brown_resnick_images.npy")
    os.remove("temporary_brown_resnick_images.npy")
    images = images.reshape((number_of_replicates,1,n,n))
    return images

def generate_mask(p, n, padded_n):

    pad_size = int((padded_n - n)/2)
    mask = th.nn.functional.pad(th.bernoulli(p*th.ones(n,n)), (pad_size,pad_size,pad_size,pad_size))
    return mask

def generate_masks(p, n, padded_n, nmasks):

    masks = th.zeros((nmasks,1,padded_n,padded_n))
    for i in range(nmasks):
        masks[i,:,:,:] = (generate_mask(p,n, padded_n)).reshape((1,1,padded_n,padded_n))
    return masks

def generate_boundary_masks(p, n, padded_n, nmasks):

    ncs_folder = append_directory(3)
    all_boundary_masks = np.load((ncs_folder + "/RedSea/data/all_boundary_masks.npy"))
    number_of_locations = all_boundary_masks.shape[0]
    location_indices = np.random.randint(0,number_of_locations,nmasks)
    masks = th.zeros((0,padded_n,padded_n))
    for i,location_index in enumerate(location_indices):
        mask = (th.logical_and(th.from_numpy(all_boundary_masks[location_index,:,:]), th.bernoulli(p*th.ones((n,n))))).int()
        pad_size = int((padded_n-n)/2)
        masks = th.cat([masks, (th.nn.functional.pad(mask, (pad_size,pad_size,pad_size,pad_size))).reshape((1,padded_n,padded_n))], dim = 0)

    masks = masks.reshape((nmasks,1,padded_n,padded_n))
    return masks

def generate_ncs_image(range_value, smooth_value, n, padded_n, nmasks, p, vpsde, device, increment):

    seed_value = int(np.random.randint(0,100000))
    ref_imgs = np.log(generate_brown_resnick_process(range_value, smooth_value, seed_value, nmasks, padded_n, increment))
    ref_imgs = th.from_numpy(ref_imgs)
    masks = generate_masks(p,n,padded_n,nmasks)
    print(masks.shape)
    print(ref_imgs.shape)
    ys = ((th.mul(masks, ref_imgs)).reshape((nmasks,1,padded_n,padded_n)).to(device)).float()
    masks = masks.to(device).float()
    ncs_images = helper_functions.multiple_posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, masks,
                                                                                          ys, padded_n, range_value, smooth_value)

    ref_imgs = ref_imgs.detach().cpu().numpy()
    masks = masks.detach().cpu().numpy()
    ncs_images = ncs_images.detach().cpu().numpy()
    return ref_imgs, masks, ncs_images


def generate_boundary_ncs_image(range_value, smooth_value, n, padded_n, nmasks, p, vpsde, device, increment):

    seed_value = int(np.random.randint(0,100000))
    ref_imgs = np.log(generate_brown_resnick_process(range_value, smooth_value, seed_value, nmasks, padded_n, increment))
    ref_imgs = th.from_numpy(ref_imgs)
    print(ref_imgs.shape)
    masks = generate_boundary_masks(p,n,padded_n,nmasks)
    ys = ((th.mul(masks, ref_imgs)).reshape((nmasks,1,padded_n,padded_n)).to(device)).float()
    masks = masks.to(device).float()
    ncs_images = helper_functions.multiple_posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, masks,
                                                                                          ys, padded_n, range_value, smooth_value)

    ref_imgs = ref_imgs.detach().cpu().numpy()
    masks = masks.detach().cpu().numpy()
    ncs_images = ncs_images.detach().cpu().numpy()
    return ref_imgs, masks, ncs_images


def visualize_ncs_images(range_value, smooth_value, nmasks, p):

    model_version = "model1"
    figname = "figures/" + model_version + "/range_" + str(range_value) + "_smooth_" + str(smooth_value) + "_random" + str(p)
    device = "cuda:0"
    T = 1000
    n = 20
    padded_n = 24
    increment = .1
    vpsde = helper_functions.load_sde(beta_min = .1, beta_max = 20, N = T)
    ncs_list = generate_ncs_image(range_value, smooth_value, n, padded_n, nmasks, p, vpsde, device, increment)
    ref_imgs = ncs_list[0]
    masks = ncs_list[1]
    ncs_images = ncs_list[2]

    for i in range(nmasks):
        fig, axes = plt.subplots(nrows = 1, ncols = 3, figsize = (10,4))
        axes[0].imshow(ref_imgs[i,:,:,:].reshape((padded_n,padded_n)), vmin = -2, vmax = 6)
        axes[1].imshow(ref_imgs[i,:,:,:].reshape((padded_n,padded_n)), alpha = masks[i,:,:,:].reshape((padded_n,padded_n)), vmin = -2, vmax = 6)
        axes[2].imshow(ncs_images[i,:,:,:].reshape((padded_n,padded_n)), vmin = -2, vmax = 6)
        plt.savefig((figname + "_" + str(i) + ".png"))



def visualize_boundary_ncs_images(range_value, smooth_value, nmasks, p):

    model_version = "model1"
    figname = "figures/" + model_version + "/boundary_range_" + str(range_value) + "_smooth_" + str(smooth_value) + "_random" + str(p)
    device = "cuda:0"
    T = 1000
    n = 20
    padded_n = 24
    increment = .1
    vpsde = helper_functions.load_sde(beta_min = .1, beta_max = 20, N = T)
    ncs_list = generate_boundary_ncs_image(range_value, smooth_value, n, padded_n, nmasks, p, vpsde, device, increment)
    ref_imgs = ncs_list[0]
    masks = ncs_list[1]
    ncs_images = ncs_list[2]

    for i in range(nmasks):
        fig, axes = plt.subplots(nrows = 1, ncols = 3, figsize = (10,4))
        axes[0].imshow(ref_imgs[i,:,:,:].reshape((padded_n,padded_n)), vmin = -2, vmax = 6)
        axes[1].imshow(ref_imgs[i,:,:,:].reshape((padded_n,padded_n)), alpha = masks[i,:,:,:].reshape((padded_n,padded_n)), vmin = -2, vmax = 6)
        axes[2].imshow(ncs_images[i,:,:,:].reshape((padded_n,padded_n)), vmin = -2, vmax = 6)
        plt.savefig((figname + "_" + str(i) + ".png"))


range_value = .75
smooth_value = 1.25
nmasks = 10
p = .075
visualize_boundary_ncs_images(range_value, smooth_value, nmasks, p)