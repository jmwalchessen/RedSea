import numpy as np
import matplotlib.pyplot as plt
from append_directories import *

def pad_masks(masks, padded_n, n):

    pad_size = int((padded_n-n)/2)
    padded_masks = np.pad(masks, ((0,0),(0,0), (pad_size,pad_size), (pad_size,pad_size)))
    return padded_masks

def visualize_masking_patterns(p):

    n = 20
    padded_n = 24
    RS_folder = append_directory(3)
    boundary_masks = np.load(RS_folder + "/data/all_boundary_masks.npy")
    print(boundary_masks.shape)
    original_mask = np.random.binomial(n = 1, p = p, size = (1, 1, n, n))
    padmask = pad_masks(original_mask, padded_n, n)
    fig, ax = plt.subplots(figsize = (10,4), nrows = 1, ncols = 3, gridspec_kw={'width_ratios': [1,1,1]})
    ax[0].imshow(original_mask.reshape((n,n)), cmap = "Greys", vmin = 0., vmax = 1.)
    ax[0].set_xticks(ticks = [0,5,10,15,20], labels = np.array([0,5,10,15,20]), fontsize = 12)
    ax[0].set_yticks(ticks = [0,5,10,15,20], labels = np.array([0,5,10,15,20]), fontsize = 12)
    ax[1].imshow(padmask.reshape((padded_n,padded_n)), cmap = "Greys", vmin = 0., vmax = 1.)
    ax[1].set_xticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    ax[1].set_yticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    index = 2732
    boundary_mask = boundary_masks[index,:,:]
    boundary_mask = pad_masks(boundary_mask.reshape((1,1,n,n)), padded_n, n)
    mask = np.logical_and(padmask,boundary_mask)
    ax[2].imshow(mask.reshape((padded_n,padded_n)), cmap = "Greys", vmin = 0., vmax = 1.)
    ax[2].set_xticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    ax[2].set_yticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    plt.savefig("mask_pattern.png")


def visualize_two_masking_patterns(p1,p2):

    n = 20
    padded_n = 24
    RS_folder = append_directory(3)
    boundary_masks = np.load(RS_folder + "/data/all_boundary_masks.npy")
    print(boundary_masks.shape)
    original_mask = np.random.binomial(n = 1, p = p1, size = (1, 1, n, n))
    padmask = pad_masks(original_mask, padded_n, n)
    fig, ax = plt.subplots(figsize = (10,7), nrows = 2, ncols = 3, gridspec_kw={'width_ratios': [1,1,1]})
    ax[0,0].imshow(original_mask.reshape((n,n)), cmap = "Greys", vmin = 0., vmax = 1.)
    ax[0,0].set_xticks(ticks = [0,5,10,15,20], labels = np.array([0,5,10,15,20]), fontsize = 12)
    ax[0,0].set_yticks(ticks = [0,5,10,15,20], labels = np.array([0,5,10,15,20]), fontsize = 12)
    ax[0,0].set_title("Randomly Observed", fontsize = 15)
    ax[0,1].imshow(padmask.reshape((padded_n,padded_n)), cmap = "Greys", vmin = 0., vmax = 1.)
    ax[0,1].set_xticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    ax[0,1].set_yticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    ax[0,1].set_title("Padded", fontsize = 15)
    index = 2732
    boundary_mask = boundary_masks[index,:,:]
    boundary_mask = pad_masks(boundary_mask.reshape((1,1,n,n)), padded_n, n)
    mask = np.logical_and(padmask,boundary_mask)
    ax[0,2].imshow(mask.reshape((padded_n,padded_n)), cmap = "Greys", vmin = 0., vmax = 1.)
    ax[0,2].set_xticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    ax[0,2].set_yticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    ax[0,2].set_title("Coastal Boundary", fontsize = 15)
    original_mask = np.random.binomial(n = 1, p = p2, size = (1, 1, n, n))
    padmask = pad_masks(original_mask, padded_n, n)
    ax[1,0].imshow(original_mask.reshape((n,n)), cmap = "Greys", vmin = 0., vmax = 1.)
    ax[1,0].set_xticks(ticks = [0,5,10,15,20], labels = np.array([0,5,10,15,20]), fontsize = 12)
    ax[1,0].set_yticks(ticks = [0,5,10,15,20], labels = np.array([0,5,10,15,20]), fontsize = 12)
    ax[1,1].imshow(padmask.reshape((padded_n,padded_n)), cmap = "Greys", vmin = 0., vmax = 1.)
    ax[1,1].set_xticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    ax[1,1].set_yticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    index = 2732
    boundary_mask = boundary_masks[index,:,:]
    boundary_mask = pad_masks(boundary_mask.reshape((1,1,n,n)), padded_n, n)
    mask = np.logical_and(padmask,boundary_mask)
    ax[1,2].imshow(mask.reshape((padded_n,padded_n)), cmap = "Greys", vmin = 0., vmax = 1.)
    ax[1,2].set_xticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    ax[1,2].set_yticks(ticks = [0,6,12,18,24], labels = np.array([0,6,12,18,24]), fontsize = 12)
    plt.tight_layout()
    plt.savefig("two_mask_pattern.png")


p = .5
q = .05
visualize_two_masking_patterns(p,q)