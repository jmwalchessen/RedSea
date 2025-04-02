import matplotlib.pyplot as plt
import torch as th
import numpy as np
import os


def visualize_ncs_and_true_extremal_coefficient(true_extremal_matrix, real_extremal_matrix,
                                                range_value, smooth, bins, figname):

    h = true_extremal_matrix[:,0]
    true_ext_coeff = 2-true_extremal_matrix[:,2]
    real_ext_coeff = 2-real_extremal_matrix[:,2]
    fig, ax = plt.subplots()
    ax.plot(h, true_ext_coeff, "blue")
    ax.plot(h, real_ext_coeff, "red")
    ax.set_xlabel("Distance Lag (h)")
    ax.set_ylabel("2-Extremal Coefficient")
    ax.set_title(("2-Extremal Coefficient (range = " + str(range_value) + ", smooth = "
                  + str(smooth) + ", bins = " + str(bins)))
    ax.legend(labels = ['True', 'Red Sea'])
    plt.savefig(figname)


def visualize_RS_and_true_extremal_coefficient_with_variables():

    n = 20
    model_version = "model2"
    image_folder = str(n) + "_by_" + str(n)
    RS_folder = "data/one_tenth/" + image_folder + "/RedSea"
    dir_list = os.listdir(RS_folder)
    print(dir_list)

visualize_RS_and_true_extremal_coefficient_with_variables()