import numpy as np
import matplotlib.pyplot as plt



def visualize_image(image, n):

    fig, ax = plt.subplots()
    ax.imshow(np.log(image).reshape((n,n)))
    plt.savefig("image.png")


images = np.load("exact_br.npy")
visualize_image(images[0,:], 15)