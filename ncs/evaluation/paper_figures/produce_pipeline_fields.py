import numpy as np
import matplotlib.pyplot as plt
from append_directories import *
eval_folder = append_directory(2)
import subprocess

def generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n, increment):

    subprocess.run(["Rscript", (eval_folder + "/brown_resnick_data_generation.R"), str(range_value),
                    str(smooth_value), str(number_of_replicates), str(seed_value), str(n**2), str(increment)],
                    check = True, capture_output = True, text = False)
    images = np.load("temporary_brown_resnick_images.npy")
    os.remove("temporary_brown_resnick_images.npy")
    images = images.reshape((number_of_replicates,1,n,n))
    return images



def produce_fields(range_value, smooth_value):

    seed_value = int(np.random.randint(0,10000))
    number_of_replicates = 1
    n = 20
    increment = .1
    br_image = generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n, increment)
    mask = (np.random.binomial(n = 1, p = .05, size = (n,n))).astype(float)
    print(br_image)
    fig,ax = plt.subplots()
    ax.imshow(np.log(br_image).reshape((n,n)), alpha = mask, vmin = -2., vmax = 6.)
    plt.savefig("figures/brpartial_field.png")
    fig,ax = plt.subplots()
    ax.imshow(np.log(br_image).reshape((n,n)), vmin = -2., vmax = 6.)
    plt.savefig("figures/brfull_field.png")

range_value = 1.
smooth_value = 1.5
produce_fields(range_value, smooth_value)