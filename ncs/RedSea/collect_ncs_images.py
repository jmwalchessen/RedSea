import numpy as np
import matplotlib.pyplot as plt
import torch as th
import os

def collect_ncs_images(location_index):

    ncs_files = os.listdir(("data/location_index_" + str(location_index)))
    for ncs_file in ncs_files:
        ncs_images = np.concatenate([ncs_images,np.load(ncs_file)], axis = 0)

    return ncs_images

location_index = 1487
ncs_images = collect_ncs_images(location_index)