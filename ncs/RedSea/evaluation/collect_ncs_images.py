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
    if os.path.exists(location_folder):
        ncs_files = os.listdir(location_folder)
        ncs_images = np.zeros((0,1,padded_n,padded_n))
        for ncs_file in ncs_files:
            ncs_images = np.concatenate([ncs_images,np.load((location_folder + "/" + ncs_file))], axis = 0)

        ncs_images = ncs_images[:,:,2:(n+2),2:(n+2)]
        return ncs_images
    else:
        return None
    

def obtain_index(ncs_file, nrep):

    index = int((((ncs_file.split(("_" + str(nrep) + ".npy")))[0]).split("_nl_"))[1])
    print(index)
    return index

def collect_ncs_images_with_indices(location_index, file_indices, nrep, padded_n, n):

    eval_folder = append_directory(2)
    location_folder = (eval_folder + "/data/location_index_" + str(location_index))
    if os.path.exists(location_folder):
        ncs_files = os.listdir(location_folder)
        ncs_images = np.zeros((0,1,padded_n,padded_n))
        for ncs_file in ncs_files:
            index = obtain_index(ncs_file, nrep)
            if index in file_indices:
                ncs_images = np.concatenate([ncs_images,np.load((location_folder + "/" + ncs_file))], axis = 0)
        ncs_images = ncs_images[:,:,2:(n+2),2:(n+2)]
        return ncs_images
    else:
        return None
    


def collect_ncs_images_via_indices(location_index, file_indices, ncs_file, padded_n, n):

    eval_folder = append_directory(2)
    location_folder = (eval_folder + "/data/location_index_" + str(location_index))
    if os.path.exists(location_folder):
        ncs_files = os.listdir(location_folder)
        ncs_images = np.zeros((0,1,padded_n,padded_n))
        for index in file_indices:
            ncs_images = np.concatenate([ncs_images,np.load((location_folder + "/" + ncs_file + "_" + str(index) + "_50.npy"))], axis = 0)
        ncs_images = ncs_images[:,:,2:(n+2),2:(n+2)]
        return ncs_images
    else:
        return None
    
