#This script produces uncalibrated neural likelihood surfaces in the single realization case.
import numpy as np
import append_directories
import sys
import scipy
from generate_true_evaluation_data import *
version = "model1"
import torch
nn_folder = (append_directories.append_directory(2) + "/nn")
train_nn_folder = (nn_folder + "/train_nn")
calibration_folder = (nn_folder + "/calibration")
sys.path.append(train_nn_folder)
import torch_nn_architecture
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from process_red_sea_data import *


def logit_transformation(predicted_labels):

    logit_labels = np.log(predicted_labels/(1-predicted_labels))
    return logit_labels


def process_logits(logits):
    
    logits[logits == np.inf] = np.amax(logits[logits != np.inf])
    logits[logits == np.nan] = np.amax(logits[logits != np.inf])
    logits[logits == -1*np.inf] = np.amin(logits[logits != -1*np.inf])
    return logits

def nl_to_probability(nl_value):

    prob = 1/((nl_value**-1)+1)
    return prob

#This is the transformation of the classifier into psi (which is proportional to the likelihood)
#using platt scaling. The function transforms the calibrated classifier output for a pair of spatial
#field and parameters via the psi function
#function parameters:
    #images: numpy matrix of spatial field
    #parameters: numpy matrix of parameters
def produce_calibrated_field(nl_surface, logistic_regression_model):
    #classifier outputs
    
    #logit transformation
    predictions = nl_to_probability(nl_surface)
    z_scores = logit_transformation(predictions)
    z_scores = process_logits(z_scores)
    m = z_scores.shape[0]
    ##get logistic model output
    classifier_outputs = ((logistic_regression_model.predict_proba(z_scores.reshape((m**2,1))))[:,0]).reshape((m,m))
    calibrated_field = (1-classifier_outputs)/classifier_outputs
    return calibrated_field

def produce_calibrated_fields(nl_surfaces, logistic_regression_model):


    calibrated_fields = np.zeros(nl_surfaces.shape)
    for i in range(nl_surfaces.shape[0]):
        calibrated_fields[i,:,:] = produce_calibrated_field(nl_surfaces[i,:,:], logistic_regression_model)
    return calibrated_fields

def process_images(images):

    images = np.log(images)
    inf_tf_array = np.isinf(images)
    images[inf_tf_array] = 0
    return images

def visualize_image(image, mask, n):

    fig, ax = plt.subplots()
    plt.imshow(image.reshape((n,n)))
    plt.savefig("image.png")

def visualize_mask(mask, n):

    fig, ax = plt.subplots()
    plt.imshow(mask.reshape((n,n)))
    plt.savefig("mask.png")

def reshape_yearly_maxima(images):
    #shape n,n, total_years
    n = images.shape[0]
    total_years = images.shape[2]
    reshaped_data = np.zeros((total_years,1,n,n))
    for year in range(total_years):
        reshaped_data[year,:,:,:] = images[:,:,year].reshape((1,n,n))
    return reshaped_data

def visualize_real_image_and_nl_field(log_nl_field, image, filename, n, range_extent, range_number):

    image = image.numpy().reshape((n,n))
    fig, ax = plt.subplots(nrows = 1, ncols = 2, figsize = (10,5))
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, range_extent, range_number)
    X, Y = np.meshgrid(x, y)
    Z = log_nl_field
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    max_indices = np.array([int(int(np.argmax(Z))/range_number), int(int(np.argmax(Z)%range_number))])
    im = ax[0].imshow(image, vmin = -2, vmax = 4)
    divider = make_axes_locatable(ax[0])
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical')
    ax[1].contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    ax[1].scatter(x[max_indices[1]], y[max_indices[0]], color = "red", marker = "*")
    ax[1].set_xlabel("smooth")
    ax[1].set_ylabel("range")
    plt.savefig(filename)
    plt.clf()

def visualize_nl_surfaces_and_calibrated(log_nl_field, log_calibrated_nl_field, filename, n, range_extent, range_number):

    fig, ax = plt.subplots(nrows = 1, ncols = 2, figsize = (10,5))
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, range_extent, range_number)
    X, Y = np.meshgrid(x, y)
    Z = log_nl_field
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    max_indices = np.array([int(int(np.argmax(Z))/range_number), int(int(np.argmax(Z)%range_number))])
    ax[0].contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    ax[0].scatter(x[max_indices[1]], y[max_indices[0]], color = "red", marker = "*")
    ax[0].set_xlabel("smooth")
    ax[0].set_ylabel("range")


    Z = log_calibrated_nl_field
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    max_indices = np.array([int(int(np.argmax(Z))/range_number), int(int(np.argmax(Z)%range_number))])
    ax[1].contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    ax[1].scatter(x[max_indices[1]], y[max_indices[0]], color = "red", marker = "*")
    ax[1].set_xlabel("smooth")
    ax[1].set_ylabel("range")
    plt.savefig(filename)
    plt.clf()

def evaluate_yearly_real_images_per_location_optimized_all_years(version_type, increment, range_number, smooth_number,
                                      location_index, visualize,
                                      residuals_type):

    #shape = years,months,15,15
    n = 20
    cell_size = .1
    image_folder = str(n) + "_by_" + str(n)
    nl_folder = ("data/one_tenth/" + image_folder + "/" + version_type + "/")
    nl_surfaces = np.load((nl_folder + "gumbel_transformed_yearly_maxima_" + residuals_type + "_nl_surfaces_location_"
                           + str(location_index) + ".npy"))
    logistic_regression_model_file_name = (calibration_folder + "/models/one_tenth/" + image_folder + "/" 
                                           + version_type + "/logistic_regression_model_wtih_logit_transformation.pkl")
    with open(logistic_regression_model_file_name, 'rb') as f:
        logistic_regression_model = pickle.load(f)
    calibrated_nl_surfaces = produce_calibrated_fields(nl_surfaces, logistic_regression_model)
    range_extent = 2.
    if(visualize == True):
        filename = "visualizations/"+ image_folder + "/" + str(version_type) + "/RedSea/log_calibrated_nl_surface_yearly_maxima_" + str(location_index) + "_0" + ".png"
        log_nl_field = np.log(nl_surfaces[0,:,:])
        log_calibrated_nl_field = np.log(calibrated_nl_surfaces[0,:,:])
        visualize_nl_surfaces_and_calibrated(log_nl_field, log_calibrated_nl_field, filename, n, range_extent, range_number)
    
    return calibrated_nl_surfaces

def evaluate_yearly_real_images_per_location_with_variables(location_index, visualize, residuals_type):

    version_type = "model1"
    increment = .05
    range_number = 40
    smooth_number = 40
    calibrated_nl_surfaces = evaluate_yearly_real_images_per_location_optimized_all_years(version_type, increment, range_number, 
                                                    smooth_number, location_index, visualize, residuals_type)
    return calibrated_nl_surfaces


def evaluate_yearly_real_images_across_locations_with_variables():

    visualize = True
    n = 20
    model_version = "model1"
    residuals_type = "residuals2"
    location_indices = [i for i in range(4500)]
    for location_index in location_indices:
        print(location_index)
        calibrated_nl_surfaces = evaluate_yearly_real_images_per_location_with_variables(location_index, visualize, residuals_type)
        np.save("data/one_tenth/" + str(n) + "_by_" + str(n) + "/" + model_version + "/gumbel_transformed_yearly_maxima_" + str(residuals_type) + "_calibrated_nl_surfaces_location_" + str(location_index) + ".npy", calibrated_nl_surfaces)


evaluate_yearly_real_images_across_locations_with_variables()