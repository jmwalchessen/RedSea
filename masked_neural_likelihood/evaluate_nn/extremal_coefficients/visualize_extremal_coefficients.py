import matplotlib.pyplot as plt
import torch as th
import numpy as np
import os
from append_directories import *


def visualize_RS_and_true_extremal_coefficient(true_extremal_matrix, real_extremal_matrix,
                                                range_value, smooth, bins, figname):

    h = true_extremal_matrix[:,0]
    true_ext_coeff = 2-true_extremal_matrix[:,2]
    real_ext_coeff = 2-real_extremal_matrix[:,2]
    fig, ax = plt.subplots()
    ax.plot(h, true_ext_coeff, "blue")
    ax.plot(h, real_ext_coeff, "red")
    ax.set_xlim(0,2.5)
    ax.set_ylim(0,1)
    ax.set_ylim
    ax.set_xlabel("Distance Lag (h)")
    ax.set_ylabel("2-Extremal Coefficient")
    ax.set_title(("2-Extremal Coefficient (range = " + str(range_value) + ", smooth = "
                  + str(smooth) + ", bins = " + str(bins)))
    ax.legend(labels = ['True', 'Red Sea'])
    plt.savefig(figname)

def visualize_true_extremal_coefficient(true_extremal_matrix, range_value, smooth, bins, figname):

    h = true_extremal_matrix[:,0]
    true_ext_coeff = 2-true_extremal_matrix[:,2]
    fig, ax = plt.subplots()
    ax.plot(h, true_ext_coeff, "blue")
    ax.set_xlim(0,2.5)
    ax.set_ylim(0,1)
    ax.set_ylim
    ax.set_xlabel("Distance Lag (h)")
    ax.set_ylabel("2-Extremal Coefficient")
    ax.set_title(("2-Extremal Coefficient (range = " + str(range_value) + ", smooth = "
                  + str(smooth) + ", bins = " + str(bins)))
    ax.legend(labels = ['True'])
    plt.savefig(figname)

def extract_location_index(RSfile):

    location_npy = (RSfile.split("location_"))[1]
    location_index = int(location_npy.split(".npy")[0])
    return location_index


def visualize_RS_and_true_extremal_coefficient_with_variables():

    n = 20
    residuals_type = "residuals2"
    model_version = "model2"
    image_folder = str(n) + "_by_" + str(n)
    RS_folder = "data/one_tenth/" + image_folder + "/" + model_version + "/RedSea"
    true_folder = "data/one_tenth/" + image_folder + "/" + model_version + "/true"
    dir_list = os.listdir(RS_folder)
    evaluate_folder = append_directory(2)
    nl_estimates = np.load((evaluate_folder + "/data/one_tenth/" + image_folder +
                            "/" + model_version + "/gumbel_transformed_yearly_maxima_" +
                            residuals_type + "_nl_parameter_estimates.npy"))
    aggregate_type = "mean"
    mean_nl_estimates = np.mean(nl_estimates, axis = 1)
    bins = 100
    for i in range(len(dir_list)):

        RS_ext_matrix = np.load((RS_folder + "/" + dir_list[i]))
        location_index = extract_location_index(dir_list[i])
        true_ext_matrix = np.load((true_folder + "/true_extremal_coefficient_mean_aggregate_location_" + str(location_index) + ".npy"))
        figname = ("figures/RS_and_true_extremal_coefficient_mean_aggregate_location_" + str(location_index) + ".png")
        visualize_RS_and_true_extremal_coefficient(true_ext_matrix, RS_ext_matrix,
                                                   mean_nl_estimates[location_index,0],
                                                   mean_nl_estimates[location_index,1],
                                                   bins, figname)
        
def visualzie_true_extremal_coefficients_with_variables():

    n = 20
    model_version = "model2"
    image_folder = str(n) + "_by_" + str(n)
    true_folder = "data/one_tenth/" + image_folder + "/true"

    bins = 100
    nreps = 4000
    range_values = np.tile(np.array([round(i*.1,1) for i in range(1,20,2)]), 10)
    smooth_values = np.repeat(np.array([round(i*.1,1) for i in range(1,20,2)]), 10)
    for i in range(range_values.shape[0]):

        true_ext_matrix = np.load((true_folder + "/true_extremal_coefficient_range_" + str(range_values[i])
                                   + "_smooth_" + str(smooth_values[i]) + "_bins_" + str(bins) + "_" + str(nreps) + ".npy"))
        figname = ("figures/true_extremal_coefficient_range_" + str(range_values[i]) + "_smooth_" + str(smooth_values[i]) + ".png")
        visualize_true_extremal_coefficient(true_ext_matrix, range_values[i], smooth_values[i], bins, figname)
        

visualzie_true_extremal_coefficients_with_variables()