import numpy as np


import torch as th
import numpy as np
from append_directories import *
from functools import partial
import matplotlib.pyplot as plt

evaluation_folder = append_directory(2)
sys.path.append(evaluation_folder)
from helper_functions import *
vpsde = load_sde(beta_min = .1, beta_max = 20, N = 1000)

import torch as th
import numpy as np
from append_directories import *
from functools import partial
import matplotlib.pyplot as plt
from helper_functions import *
import scipy


vpsde = load_sde(beta_min = .1, beta_max = 20, N = 1000)

def load_npfile(npfile):
    nparray = np.load(npfile)
    return nparray

def generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n, increment):

    subprocess.run(["Rscript", "brown_resnick_data_generation.R", str(range_value),
                    str(smooth_value), str(number_of_replicates), str(seed_value), str(n**2), str(increment)],
                    check = True, capture_output = True, text = False)
    images = np.load("temporary_brown_resnick_images.npy")
    os.remove("temporary_brown_resnick_images.npy")
    images = images.reshape((number_of_replicates,1,n,n))
    return images


def generate_unconditional_brown_resnick_data_with_variables():

    range_values = [.55,.55,.75,.95,.95]
    smooth_values = [1.55,1.95,1.75,1.55,1.95]
    number_of_replicates = 4000
    n = 20
    increment = .1
    seed_value = int(np.random.randint(0, 100000))
    for i in range(0,5):
        images = generate_brown_resnick_process(range_values[i], smooth_values[i], seed_value,
                                                number_of_replicates, n, increment)
        np.save(("data/unconditional/true/brown_resnick_" + str(n) + "_" + str(increment) + "_range_"
                 + str(range_values[i]) + "_smooth_" + str(smooth_values[i]) + ".png"), images)
        

        
        