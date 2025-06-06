import subprocess
import numpy as np
import os
import matplotlib.pyplot as plt


def generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n):

    subprocess.run(["Rscript", "br_data_generation.R", str(round(range_value, 2)),
                    str(smooth_value), str(number_of_replicates), str(seed_value), str(n**2)],
                    check = True, capture_output = True, text = False)
    images = np.load("temporary_brown_resnick_samples.npy", allow_pickle = True)
    os.remove("temporary_brown_resnick_samples.npy")
    images = images.reshape((number_of_replicates,1,n,n))
    return images

def visualize_brown_resnick(nrep, n, range_value, smooth, figname):

    seed_value = int(np.random.randint(0, 100000))
    images = np.log(generate_brown_resnick_process(range_value, smooth, seed_value, nrep, n))
    for irep in range(nrep):
        current_figname = (figname + "_" + str(irep) + ".png")
        fig, ax = plt.subplots()
        im = ax.imshow(images[irep,:,:,:].reshape((n,n)), vmin = float(np.min(images[irep,:,:,:])),
                  vmax = float(np.max(images[irep,:,:,:])))
        fig.colorbar(im)
        plt.savefig(current_figname)
        #plt.clf()


nrep = 10
n = 20
range_value = .5
smooth = 1.5
figname = ("visualizations/true/log_br_range_" + str(range_value) +
           "_smooth_" + str(smooth) + "_n_" + str(n))
visualize_brown_resnick(nrep, n, range_value, smooth, figname)