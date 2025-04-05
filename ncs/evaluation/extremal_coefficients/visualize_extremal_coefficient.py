import matplotlib.pyplot as plt
import torch as th
import numpy as np
import os
from append_directories import *

def visualize_ncs_and_true_extremal_coefficient(true_extremal_matrix, ncs_extremal_matrix,
                                                range_value, smooth, bins, figname):

    h = true_extremal_matrix[:,0]
    true_ext_coeff = 2-true_extremal_matrix[:,2]
    ncs_ext_coeff = 2-ncs_extremal_matrix[:,2]
    fig, ax = plt.subplots()
    ax.plot(h, true_ext_coeff, "blue")
    ax.plot(h, ncs_ext_coeff, "red")
    ax.set_xlim(0,2.5)
    ax.set_ylim(0,1)
    ax.set_ylim
    ax.set_xlabel("Distance Lag (h)")
    ax.set_ylabel("2-Extremal Coefficient")
    ax.set_title(("2-Extremal Coefficient (range = " + str(range_value) + ", smooth = "
                  + str(smooth) + ", bins = " + str(bins)))
    ax.legend(labels = ['True', 'NCS'])
    plt.savefig(figname)


def visualize_ncs_and_true_extremal_coefficient_with_variables():

    bins = 100
    smooth_values = [1.75,1.55,1.95,1.95,1.55]
    range_values = [.75,.95,.95,.55,.55]
    model_version = "model1"
    p_begin = .01
    p_end = .1

    for i,range_value in enumerate(range_values):

        data_folder = "data/unconditional"
        true_extremal_matrix = np.load((data_folder + "/true/true_extremal_matrix_range_" 
                                       + str(range_values[i]) +  "_smooth_" + str(smooth_values[i]) + ".npy"))
        ncs_extremal_matrix = np.load((data_folder + "/" + model_version + "/ncs_extremal_matrix_range_" 
                                       + str(range_values[i]) + "_smooth_" + str(smooth_values[i]) + "_p_"
                                       + str(p_begin) + "_" + str(p_end) + "_" + str(bins) + ".npy"))
        figname = ("figures/unconditional/" + model_version + "/extremal_coefficient_range_" + str(range_value)
                   + "_smooth_" + str(smooth_values[i]) + "_bins_" + str(bins) + ".png")
        visualize_ncs_and_true_extremal_coefficient(true_extremal_matrix, ncs_extremal_matrix,
                                                range_value, smooth_values[i], bins, figname)


visualize_ncs_and_true_extremal_coefficient_with_variables()