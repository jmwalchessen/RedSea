import numpy as np
import matplotlib.pyplot as plt

images = np.load("i_1.npy")
masks = np.load("m_1.npy")

def visualize_image(image, n):

    fig, ax = plt.subplots()
    ax.imshow(image.reshape((n,n)))
    plt.savefig("image.png")


all_masks = np.load("data/one_tenth/15_by_15/masks/boundary_masks.npy")
visualize_image(images[0,0,:], 15)