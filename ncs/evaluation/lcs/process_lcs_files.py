import numpy as np
import torch as th
import subprocess
import os
from append_directories import *


def extract_integer(filename):
    print(filename)
    print(((filename.split("."))[1]).split('_'))
    return (int(filename.split('.')[1].split('_')[-1]))

def concatenate_lcs_files(ref_number, mask_number):

    nrep = 1000
    n = 20
    eval_folder = append_directory(2)
    NCS_folder = append_directory(3)
    ref_folder = (eval_folder +"/diffusion_generation/data/conditional/ref_image" + str(ref_number))
    all_boundary_masks = np.load((NCS_folder + "/data/one_tenth/20_by_20/masks/boundary_masks.npy"))
    ref_image = np.load((ref_folder + "/ref_image.npy"))
    lcs_folder = (eval_folder +"/diffusion_generation/data/conditional/ref_image" + str(ref_number) + "/lcs")
    mask = np.load((ref_folder + "/mask.npy"))
    boundary_mask = all_boundary_masks[mask_number]
    missing_indices =  np.squeeze(np.argwhere((mask.flatten() == 0) & (boundary_mask.flatten() == 1)))
    print(missing_indices)
    filenames = [f for f in os.listdir(lcs_folder) if os.path.isfile(os.path.join((lcs_folder), f))]
    filenames = sorted(filenames, key = extract_integer)
    lcs_samples = np.zeros((nrep,0))
    lcs_mask = np.ones((n**2))
    lcs_images = np.zeros((nrep,n**2))
    #lcs_images = np.tile(ref_image.reshape(1,n**2), reps = (nrep,1))
    for i,f in enumerate(filenames):

        missing_index = (extract_integer(f)-1)
        current_lcs_samples = np.load((lcs_folder + "/" + f))
        if(current_lcs_samples.size == nrep):
            current_lcs_samples = np.log(current_lcs_samples)
            lcs_samples = np.concatenate([lcs_samples, current_lcs_samples.reshape((nrep,1))],
                                          axis = 1)
            if(missing_index < len(missing_indices)):
                lcs_mask[missing_index] = 0
            else:
                lcs_mask[missing_index] = -1
            print(missing_index)
            lcs_images[:,missing_index] = current_lcs_samples
            print(current_lcs_samples)

    #lcs_images[:,lcs_mask == 0] = lcs_samples
    lcs_images = lcs_images.reshape((nrep,n**2))
    lcs_mask = lcs_mask.reshape((n,n))
    return lcs_images, lcs_mask

ref_number = 2
mask_number = 2707
eval_folder = append_directory(2)
lcs_images, lcs_mask = concatenate_lcs_files(ref_number, mask_number)
print(lcs_images[0:10,171])
np.save((eval_folder +"/diffusion_generation/data/conditional/ref_image" + str(ref_number) + "/lcs/univariate_lcs_images.npy"),
        lcs_images)
