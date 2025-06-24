import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def visualize_parameter_space():

    ar = np.ones((4,4))
    #ar[1:2,1:3] = 1
    ar[3,3] = 0
    ar[0,0] = 0
    ar[1,0] = 0
    ar[2,0] = 0
    ar[3,0] = 0
    ar[3,1] = 0
    ar[0,2] = 0
    ar[0,3] = 0
    mask = np.ones((4,4))
    mask[3,3] = 0
    mask[0,0] = 0
    mask[1,0] = 0
    mask[2,0] = 0
    mask[3,0] = 0
    mask[3,1] = 0
    mask[0,2] = 0
    mask[0,3] = 0
    fig, ax = plt.subplots(figsize = (4,4))
    print(ar[3,3])
    ax.set_xlim(0.,2)
    ax.set_ylim(0.,2)
    ax.imshow(ar, alpha = mask, cmap = "Greys", vmin = 0., vmax = .99)
    rect = Rectangle(((2.-.5), (2.-.5)), width=1, height=1, facecolor='white', edgecolor='white')
    ax.add_patch(rect)
    ax.set_xlabel("smooth", fontsize = 15)
    ax.set_ylabel("range", fontsize = 15)
    ax.set_xticks([0.,.5,1.,1.5,2.], [0.,.5,1.,1.5,2.], fontsize = 15)
    ax.set_yticks([0.,.5,1.,1.5,2.], [0.,.5,1.,1.5,2.], fontsize = 15)
    plt.grid()
    plt.tight_layout()
    plt.savefig("ncsparamspace.png")


visualize_parameter_space()