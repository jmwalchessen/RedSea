import torch as th
import numpy as np
from append_directories import *
from functools import partial
import matplotlib.pyplot as plt

evaluation_folder = append_directory(2)
sys.path.append(evaluation_folder)
import helper_functions

score_model = helper_functions.load_score_model("brown", "model1/model1_wo_l2_beta_min_max_01_20_01_10_smooth_1.5_2_range_.5_1_channel_mask.pth", "eval")

sdevp = helper_functions.load_sde(beta_min = .1, beta_max = 20, N = 1000)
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

def generate_ncs_image(range_value, smooth_value, n, padded_n, nrep_per_masks, nmasks, p, vpsde, device):

    seed_value = int(np.random.randint(0,100000))
    ref_imgs = th.from_numpy(np.log(helper_functions.generate_brown_resnick_process(range_value, smooth_value, seed_value, nmasks, n)))
    masks = generate_masks(p,n,padded_n,nmasks)

    ys = ((th.mul(masks, ref_imgs)).to(device)).float()
    helper_functions.multiple_posterior_sample_with_p_mean_variance_via_mask(vpsde, score_model, device, masks,
                                                   ys, n, range_value, smooth_value)
