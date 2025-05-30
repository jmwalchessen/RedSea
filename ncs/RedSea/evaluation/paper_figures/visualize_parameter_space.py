import numpy as np
import matplotlib.pyplot as plt


def visualize_parameter_space():

    ar = np.zeros((4,4))
    ar[0,1:3] = 1
    ar[1,1:4] = 1
    ar[2,1:4] = 1
    ar[3,3] = 1
    fig, ax = plt.subplots(figsize = (4,4))
    ax.imshow(ar, cmap = "Greys", vmin = 0., vmax = 1.)
    ax.set_xlabel("smooth", fontsize = 15)
    ax.set_ylabel("range", fontsize = 15)
    ax.set_xlim(.1,2)
    ax.set_ylim(.1,2)
    ax.set_xticks([.1,.5,1.,1.5,2.], [.1,.5,1.,1.5,2.], fontsize = 15)
    ax.set_yticks([.1,.5,1.,1.5,2.], [.1,.5,1.,1.5,2.], fontsize = 15)
    plt.grid()
    plt.tight_layout()
    plt.savefig("ncsparamspace.png")


visualize_parameter_space()