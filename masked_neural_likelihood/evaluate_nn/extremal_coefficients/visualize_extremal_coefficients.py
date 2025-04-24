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

def visualize_RS_and_true_extremal_coefficient_with_maxima(RS_extremal_matrix, true_extremal_matrix, range_value, smooth_value,
                                                  bins, figname, maxima, n):
    
    h = RS_extremal_matrix[:,0]
    real_ext_coeff = 2-RS_extremal_matrix[:,2]
    true_ext_coeff = 2-true_extremal_matrix[:,2]
    fig, ax = plt.subplots(ncols = 2)
    ax[0].plot(h, real_ext_coeff, "red")
    ax[0].plot(h, true_ext_coeff, "blue")
    ax[0].set_xlim(0,2.5)
    ax[0].set_ylim(0,1)
    ax[0].set_ylim
    ax[0].set_xlabel("Distance Lag (h)")
    ax[0].set_ylabel("2-Extremal Coefficient")
    ax[0].set_title(("2-Extremal Coefficient (range = " + str(range_value) + ", smooth = "
                  + str(smooth_value) + ", bins = " + str(bins)))
    ax[0].legend(labels = ['Red Sea', 'True'])
    ax[1].imshow(np.log(maxima[:,:,0]).reshape((n,n)), vmin = -2, vmax = 6)
    plt.savefig(figname)

def visualize_RS_extremal_coefficient_with_maxima(RS_extremal_matrix, range_value, smooth_value,
                                                  bins, figname, maxima, n):
    
    h = RS_extremal_matrix[:,0]
    real_ext_coeff = 2-RS_extremal_matrix[:,2]
    fig, ax = plt.subplots(ncols = 2)
    ax[0].plot(h, real_ext_coeff, "red")
    ax[0].set_xlim(0,5.5)
    ax[0].set_ylim(0,1)
    ax[0].set_xlabel("Distance Lag (h)")
    ax[0].set_ylabel("2-Extremal Coefficient")
    ax[0].set_title(("2-Extremal Coefficient (range = " + str(range_value) + ", smooth = "
                  + str(smooth_value) + ", bins = " + str(bins)))
    ax[0].legend(labels = ['Red Sea'])
    ax[1].imshow(np.log(maxima[:,:,0]).reshape((n,n)), vmin = -2, vmax = 6)
    plt.savefig(figname)

def visualize_image(images, n):

    image = (np.log(images[:,:,0])).reshape((n,n))
    fig, ax = plt.subplots()
    ax.imshow(image, vmin = -2, vmax = 6)
    plt.show()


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


def visualize_mean_RS_and_true_extremal_coefficient_with_variables():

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
    bins = 50
    for i in range(len(dir_list)):

        RS_ext_matrix = np.load((RS_folder + "/" + dir_list[i]))
        location_index = (extract_location_index(dir_list[i])-1)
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
        

def visualize_mean_RS_and_true_extremal_coefficient_with_maxima_and_variables():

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
    bins = 50
    for i in range(len(dir_list)):

        RS_ext_matrix = np.load((RS_folder + "/" + dir_list[i]))
        print(RS_ext_matrix.shape)
        location_index = (extract_location_index(dir_list[i])-1)
        true_ext_matrix = np.load((true_folder + "/true_extremal_coefficient_mean_aggregate_location_" + str(location_index+1) + ".npy"))
        maxima = np.load((RS_folder + "/maxima/yearly_" + str(residuals_type) + "_maxima__" + str(location_index+1) + ".npy"))
        figname = ("figures/RS_and_true_extremal_coefficient_with_maxima_mean_aggregate_location_" + str(location_index+1) + ".png")
        visualize_RS_and_true_extremal_coefficient_with_maxima(RS_ext_matrix, true_ext_matrix,
                                                   mean_nl_estimates[location_index,0],
                                                   mean_nl_estimates[location_index,1],
                                                   bins, figname, maxima, n)
        

def visualize_RS_extremal_coefficient_with_maxima_and_variables():

    n = 50
    residuals_type = "residuals2"
    model_version = "model2"
    image_folder = str(n) + "_by_" + str(n)
    RS_folder = "data/one_tenth/" + image_folder + "/" + model_version + "/RedSea"
    dir_list = os.listdir(RS_folder)
    evaluate_folder = append_directory(2)
    nl_estimates = np.load((evaluate_folder + "/data/one_tenth/20_by_20" +
                            "/" + model_version + "/gumbel_transformed_yearly_maxima_" +
                            residuals_type + "_nl_parameter_estimates.npy"))
    aggregate_type = "mean"
    mean_nl_estimates = np.mean(nl_estimates, axis = 1)
    bins = 50
    for i in range(len(dir_list)):

        RS_ext_matrix = np.load((RS_folder + "/" + dir_list[i]))
        print(RS_ext_matrix.shape)
        location_index = (extract_location_index(dir_list[i])-1)
        maxima = np.load((RS_folder + "/maxima/yearly_" + str(residuals_type) + "_maxima__" + str(location_index+1) + ".npy"))
        figname = ("figures/RS_extremal_coefficient_50_with_maxima_mean_aggregate_location_" + str(location_index+1) + ".png")
        visualize_RS_extremal_coefficient_with_maxima(RS_ext_matrix,
                                                   mean_nl_estimates[location_index,0],
                                                   mean_nl_estimates[location_index,1],
                                                   bins, figname, maxima, n)
        

def collect_files(RS_folder, smooth):

    items = os.listdir(RS_folder)
    newlist = []
    for names in items:
        if str(smooth) in names:
            newlist.append(names)
    return newlist

def visualize_RS_and_true_extremal_coefficient_with_maxima_and_variables():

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
    bins = 50
    for i in range(len(dir_list)):

        RS_ext_matrix = np.load((RS_folder + "/" + dir_list[i]))
        print(RS_ext_matrix.shape)
        location_index = (extract_location_index(dir_list[i])-1)
        true_ext_matrix = np.load((true_folder + "/true_extremal_coefficient_mean_aggregate_location_" + str(location_index+1) + ".npy"))
        maxima = np.load((RS_folder + "/maxima/yearly_" + str(residuals_type) + "_maxima__" + str(location_index+1) + ".npy"))
        figname = ("figures/RS_and_true_extremal_coefficient_with_maxima_mean_aggregate_location_" + str(location_index+1) + ".png")
        visualize_RS_and_true_extremal_coefficient_with_maxima(RS_ext_matrix, true_ext_matrix,
                                                   mean_nl_estimates[location_index,0],
                                                   mean_nl_estimates[location_index,1],
                                                   bins, figname, maxima, n)
        
def visualize_RS_and_true_extremal_coefficient_with_maxima_fixed_smooths(RS_extremal_matrix, true_extremal_matrix,
                                                                         range_value, smooth_values,
                                                                         bins, figname, maxima, n, colors):
    
    h = RS_extremal_matrix[0,:,0]
    print(h.shape)
    real_ext_coeff = 2-RS_extremal_matrix[:,:,2]
    print(real_ext_coeff.shape)
    true_ext_coeff = 2-true_extremal_matrix[:,:,:,2]
    fig, ax = plt.subplots(ncols = 4, figsize = (10,3))
    ax[0].plot(h, real_ext_coeff[0,:], color = colors[0])
    ax[1].plot(h, real_ext_coeff[1,:], color = colors[1])
    ax[2].plot(h, real_ext_coeff[2,:], color = colors[2])
    for i in range(5):
        ax[0].plot(h, true_ext_coeff[0,i,:], color = colors[0], linestyle = "dashed")
        ax[1].plot(h, true_ext_coeff[1,:], color = colors[1], linestyle = "dashed")
        ax[2].plot(h, true_ext_coeff[2,:], color = colors[2], linestyle = "dashed")
    ax[0].set_xlim(0,2.5)
    ax[0].set_ylim(0,1)
    ax[1].set_xlim(0,2.5)
    ax[1].set_ylim(0,1)
    ax[2].set_xlim(0,2.5)
    ax[2].set_ylim(0,1)
    ax[0].set_xlabel("Distance Lag (h)")
    ax[0].set_ylabel("2-Extremal Coefficient")
    ax[0].set_title(("2-Extremal Coefficient"))
    ax[1].set_xlabel("Distance Lag (h)")
    ax[1].set_ylabel("2-Extremal Coefficient")
    ax[1].set_title(("2-Extremal Coefficient"))
    ax[2].set_xlabel("Distance Lag (h)")
    ax[2].set_ylabel("2-Extremal Coefficient")
    ax[2].set_title(("2-Extremal Coefficient"))
    #ax[0].legend(labels = [str(smooth_values[i]) for i in range(len(smooth_values))])
    ax[3].imshow(np.log(maxima[:,:,0]).reshape((n,n)), vmin = -2, vmax = 6)
    plt.savefig(figname)


def visualize_small_and_large_RS_and_true_extremal_coefficient(RS_extremal_matrix, small_true_extremal_matrix,
                                                               large_true_extremal_matrix, figname):
    
    print(large_true_extremal_matrix.shape)
    h = RS_extremal_matrix[:,0]
    real_ext_coeff = 2-RS_extremal_matrix[:,2]
    large_true_ext_coeff = 2-large_true_extremal_matrix[:,:,2]
    print(large_true_ext_coeff.shape)
    small_true_ext_coeff = 2-small_true_extremal_matrix[:,:,2]
    fig, ax = plt.subplots(figsize = (10,10))
    ax.plot(h, real_ext_coeff, color = "red")
    for i in range(5):
        ax.plot(h, large_true_ext_coeff[i,:], color = "green")
        ax.plot(h, small_true_ext_coeff[i,:], color = "blue")
    ax.set_xlim(0,2.5)
    ax.set_ylim(0,1)
    ax.set_xlabel("Distance Lag (h)")
    ax.set_ylabel("2-Extremal Coefficient")
    ax.set_title(("2-Extremal Coefficient"))
    ax.legend(["RS", "Large", "Small"])
    #ax[0].legend(labels = [str(smooth_values[i]) for i in range(len(smooth_values))])
    plt.savefig(figname)


def visualize_fixed_RS_and_true_extremal_coefficient_with_maxima_and_variables(smooths, colors):

    n = 20
    residuals_type = "residuals2"
    model_version = "model2"
    image_folder = str(n) + "_by_" + str(n)
    RS_folder = "data/one_tenth/" + image_folder + "/" + model_version + "/RedSea"
    true_folder = "data/one_tenth/" + image_folder + "/" + model_version + "/true"
    dir_list = collect_files(RS_folder, smooths[0])
    evaluate_folder = append_directory(2)
    aggregate_type = "mean"
    bins = 50
    for i in range(len(dir_list)):
        print(dir_list[i])
        RS_ext_matrix = np.zeros((len(smooths),(bins+1),3))
        true_ext_matrix = np.zeros((len(smooths),5,(bins+1),3))
        mean_fixed_nl_estimates = np.zeros((len(smooths)))
        for j in range(len(smooths)):
            RS_ext_matrix[j,:,:] = np.load((RS_folder + "/" + dir_list[i]))
            location_index = (extract_location_index(dir_list[i])-1)
            for k in range(0,5):
                true_ext_matrix[j,k,:,:] = np.load((true_folder + "/true_extremal_coefficient_mean_fixed_smooth_" + str(smooths[j]) + "_location_" + str(location_index+1) + ".npy"))
            fixed_nl_estimates = np.load((evaluate_folder + "/data/one_tenth/" + image_folder +
                            "/" + model_version + "/parameter_estimates/calibrated_nl_ranges_fixed_smooth_" 
                            + str(smooths[j]) + ".npy"))
            mean_fixed_nl_estimates[j] = np.mean(fixed_nl_estimates[location_index,], axis = 0)
        maxima = np.load((RS_folder + "/maxima/yearly_" + str(residuals_type) + "_maxima__" + str(location_index+1) + ".npy"))
        figname = ("figures/RS_and_true_extremal_coefficient_with_maxima_mean_fixed_smooth_location_" + str(location_index+1) + ".png")
        visualize_RS_and_true_extremal_coefficient_with_maxima_fixed_smooths(RS_ext_matrix, true_ext_matrix,
                                                                                 fixed_nl_estimates[location_index],
                                                                                 smooths, bins, figname, maxima, n, colors)
def extract_location_from_file(filename):

    return int((((filename.split("_"))[-1]).split("."))[0])


def visualize_small_and_large_RS_and_true_extremal_coefficients_with_variables():

    n = 20
    residuals_type = "residuals2"
    model_version = "model2"
    image_folder = str(n) + "_by_" + str(n)
    RS_folder = "data/one_tenth/" + image_folder + "/" + model_version + "/RedSea"
    true_folder = "data/one_tenth/" + image_folder + "/" + model_version + "/true"
    smallrep = 31
    largerep = 500
    small_dir_list = collect_files(RS_folder, smallrep)
    large_dir_list = collect_files(RS_folder, largerep)
    evaluate_folder = append_directory(2)
    aggregate_type = "mean"
    bins = 50
    print(len(large_dir_list))
    for i in range(len(large_dir_list)):
        location_index = extract_location_from_file(large_dir_list[i])
        small_true_ext_matrix = np.zeros((5,(bins+1),3))
        large_true_ext_matrix = np.zeros((5, (bins+1),3))
        for j in range(1,6):
            small_true_file = ("true_extremal_coefficient_" + str(smallrep) + "__mean_aggregate_location_"
                                + str(location_index) + "_" + str(j) + ".npy")
            large_true_file = ("true_extremal_coefficient_" + str(largerep) + "_mean_aggregate_location_"
                                + str(location_index) + "_" + str(j) + ".npy")
            rs_file = ("RS_extremal_coefficient_mean_aggregate_location_" + str(location_index) + ".npy")
            RS_ext_matrix = np.load((RS_folder + "/" + rs_file))
            small_true_ext_matrix[j-1,:,:] = np.load((true_folder + "/" + small_true_file))
            large_true_ext_matrix[j-1,:,:] = np.load((true_folder + "/" + large_true_file))
            figname = ("figures/small_and_large_sample_size_RS_and_true_extremal_coefficient_mean_aggregate_location_"
                      + str(location_index) + ".png")
            visualize_small_and_large_RS_and_true_extremal_coefficient(RS_ext_matrix, small_true_ext_matrix,
                                                                       large_true_ext_matrix, figname)
            

visualize_small_and_large_RS_and_true_extremal_coefficients_with_variables()