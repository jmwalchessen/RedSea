import numpy as np
import matplotlib.pyplot as plt
import torch as th
import os

def collect_ncs_images(location_index, n):

    ncs_images = np.zeros((0,1,n,n))
    if os.path.exists(("data/location_index_" + str(location_index))):
        ncs_files = os.listdir(("data/location_index_" + str(location_index)))
        for ncs_file in ncs_files:
            ncs_images = np.concatenate([ncs_images,np.load(ncs_file)], axis = 0)
        return ncs_images
    else:
        return None
    
def obtain_index(ncs_file, nrep):

    index = (ncs_file.split(("_" + str(nrep) + ".npy")))[-2:]
    return index

def collect_ncs_images_with_indices(location_index, file_indices, nrep):

    if os.path.exists(("data/location_index_" + str(location_index))):
        ncs_files = os.listdir(("data/location_index_" + str(location_index)))
        for ncs_file in ncs_files:
            index = obtain_index(ncs_file, nrep)
            print(index)
            if index in file_indices:
                ncs_images = np.concatenate([ncs_images,np.load(ncs_file)], axis = 0)
        return ncs_images
    else:
        return None