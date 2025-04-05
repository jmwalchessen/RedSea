import numpy as np
import matplotlib.pyplot as plt
import torch as th
import subprocess
import os

def generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n, increment):

    subprocess.run(["Rscript", "brown_resnick_data_generation.R", str(range_value),
                    str(smooth_value), str(number_of_replicates), str(seed_value), str(n**2), str(increment)],
                    check = True, capture_output = True, text = False)
    images = np.load("temporary_brown_resnick_images.npy")
    os.remove("temporary_brown_resnick_images.npy")
    images = images.reshape((number_of_replicates,1,n,n))
    return images

def visualize_true_images(range_value, smooth_value, n):

    n = 20
    increment = .1
    image_folder = str(n) + "_by_" + str(n)
    figname = ("visualizations/" + image_folder + "/true/brown_resnick_range_" + str(range_value) +
               "_smooth_" + str(smooth_value))
    seed_value = int(np.random.randint(0,100000))
    number_of_replicates = 50
    images = generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates,
                                            n, increment)
    for irep in range(number_of_replicates):
        fig, ax = plt.subplots()
        ax.imshow(np.log(images[irep,:,:,:]).reshape((n,n)), vmin = -2, vmax = 6)
        current_figname = figname + "_" + str(irep) + ".png"
        plt.savefig(current_figname)
        plt.clf()

range_value = 1.
smooth_value = 1.25
n = 20
visualize_true_images(range_value, smooth_value, n)