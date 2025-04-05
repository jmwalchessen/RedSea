import torch as th
import numpy as np
from append_directories import *
from functools import partial
import matplotlib.pyplot as plt
evaluation_folder = append_directory(2)
sys.path.append(evaluation_folder)
import helper_functions
score_model = helper_functions.load_score_model("brown", "model1/model1_wo_l2_beta_min_max_01_20_01_10_smooth_1.5_2_range_.5_1_channel_mask.pth", "eval")
#mask is a True/False (1,32,32) vector with .5 randomly missing pixels
#function gen_mask is in image_utils.py, 50 at end of random50 denotes
#50 percent missing


def generate_mask(p, n, padded_n):

    pad_size = int((padded_n - n)/2)
    mask = th.nn.functional.pad(th.bernoulli(p*th.ones(n,n)), (pad_size,pad_size,pad_size,pad_size))
    return mask

def generate_masks(p, n, padded_n, nmasks):

    masks = np.zeros((nmasks,n,n))
    for i in range(nmasks):
        masks[i,:,:] = generate_mask(p,n, padded_n)
    return masks

def generate_ncs_image(range_value, smooth_value, n, padded_n, nmasks, p, vpsde, device):

    seed_value = int(np.random.randint(0,100000))
    ref_imgs = th.from_numpy(np.log(helper_functions.generate_brown_resnick_process(range_value, smooth_value, seed_value, nmasks, n)))
    masks = generate_masks(p,n,padded_n,nmasks)

    ys = ((th.mul(masks, ref_imgs)).reshape((nmasks,1,n,n)).to(device)).float()
    ncs_images = helper_functions.multiple_posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, masks,
                                                                                          ys, n, range_value, smooth_value)

    ref_imgs = ref_imgs.detach().cpu().numpy()
    masks = masks.detach().cpu().numpy()
    ncs_images = ncs_images.detach().cpu().numpy()
    return ref_imgs, masks, ncs_images


def visualize_ncs_images(range_value, smooth_value, nmasks, p):

    model_version = "model2"
    figname = "figures/" + model_version + "/range_" + str(range_value) + "_smooth_" + str(smooth_value) + "_random" + str(p)
    device = "cuda:0"
    T = 1000
    n = 20
    padded_n = 24
    nreps_per_mask = 2
    vpsde = helper_functions.load_sde(beta_min = .1, beta_max = 20, N = T)
    ncs_list = generate_ncs_image(range_value, smooth_value, n, padded_n, nmasks, p, vpsde, device)
    ref_imgs = ncs_list[0]
    masks = ncs_list[1]
    ncs_images = ncs_list[2]

    for i in range(nmasks):
        fig, axes = plt.subplots(nrows = 1, ncols = 3)
        axes[0].imshow(ref_images[i,:,:], vmin = -2, vmax = 6)
        axes[1].imshow(ref_images[i,:,:], alpha = masks[i,:,:], vmin = -2, vmax = 6)
        axes[2].imshow(ncs_images[i,:,:], vmin = -2, vmax = 6)
        plt.savefig((figname + "_" + str(i) + ".png"))


range_value = .75
smooth_value = 1.75
nmasks = 10
p = .05
visualize_ncs_images(range_value, smooth_value, nmasks, p)