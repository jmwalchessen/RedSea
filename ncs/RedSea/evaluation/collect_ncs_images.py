import numpy as np
import matplotlib.pyplot as plt
import torch as th
import os
from append_directories import *

def collect_ncs_images(location_index):

    eval_folder = append_directory(2)
    padded_n = 24
    n = 20
    location_folder = (eval_folder + "/data/location_index_" + str(location_index))
    ncs_files = os.listdir(location_folder)
    ncs_images = np.zeros((0,1,padded_n,padded_n))
    for ncs_file in ncs_files:
        ncs_images = np.concatenate([ncs_images,np.load((location_folder + "/" + ncs_file))], axis = 0)

    ncs_images = ncs_images[:,:,2:(n+2),2:(n+2)]
    return ncs_images