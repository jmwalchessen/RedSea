import numpy as np
import os
from append_directories import *

eval_folder = append_directory(2)

def extract_location(location_file):

    return int(location_file.split("_")[6])

def collect_global_simulation(rep):

    ncs_files = os.listdir(eval_folder + "/global/data")
    global_image = np.zeros((4397))
    for ncs_file in ncs_files:
        if str(rep) in ncs_file:
            location_index = extract_location(ncs_file)
            ncs_image = np.load(eval_folder + "/global/data/" + ncs_file)
            global_image[location_index] = ncs_image[10,1/0]
    return global_image

rep = 1
collect_global_simulation(rep)
