#This script produces uncalibrated neural likelihood surfaces in the single realization case.
import numpy as np
import append_directories
import sys
import scipy
from generate_true_evaluation_data import *
version = "model1"
import torch
nn_folder = (append_directories.append_directory(2) + "/nn")
train_nn_folder = (append_directories.append_directory(2) + "/nn/train_nn")
sys.path.append(train_nn_folder)
import torch_nn_architecture
import matplotlib.pyplot as plt

#This is the transformation of the classifier into psi (which is proportional to the likelihood)
#function parameters:
    #images: numpy matrix of spatial field
    #parameters: numpy matrix of parameters
def multi_psi(images_and_masks, parameters_grid, parameter_classifier):

    classifier_outputs = parameter_classifier.forward(images_and_masks, parameters_grid)
    psi_values = np.zeros(shape = (classifier_outputs.shape[0], 1))
    for i in range(classifier_outputs.shape[0]):
        output = float(classifier_outputs[i,:])
        psi_value = (1-output)/output
        #psi_value = output[1]/(1-output[1])

        psi_values[i,:] = psi_value

    return psi_values

#Produce the neural likelihood surface for the parameter grid over the parameter space
#function parameters:
    #possible_ranges: range values on the parameter grid
    #possible_smooths: smooth values on the parameter grid
    #image: spatial field (numpy matrix)
    #n: the square root of the number of spatial observations
def produce_psi_field(possible_ranges, possible_smooths, image, mask, n, parameter_classifier):

    number_of_parameter_pairs = len(possible_ranges)*len(possible_smooths)
    image_and_mask = np.concatenate([image,mask], axis = 1)
    image_and_mask_matrix = (torch.from_numpy(np.repeat(image_and_mask, number_of_parameter_pairs, axis  = 0))).float()
    ranges = (np.repeat(np.asarray(possible_ranges), 
                               len(possible_smooths), axis = 0)).reshape((number_of_parameter_pairs, 1))
    smooths = []
    smooths = (np.array(sum([(smooths + possible_smooths) for i 
                             in range(0, len(possible_ranges))], []))).reshape((number_of_parameter_pairs,1))
    parameter_matrix = (torch.from_numpy(np.concatenate([ranges, smooths], axis = 1))).float()
    psi_field = (multi_psi(image_and_mask_matrix, parameter_matrix, parameter_classifier)).reshape((len(possible_smooths), len(possible_ranges)))

    return psi_field

def process_images(images):

    #images = np.log(images)
    #inf_tf_array = np.isinf(images)
    #images[inf_tf_array] = 0
    return images

def visualize_image(image, mask):

    fig, ax = plt.subplots()
    plt.imshow(image.reshape((15,15)))
    plt.savefig("image.png")

def visualize_mask(mask):

    fig, ax = plt.subplots()
    plt.imshow(mask.reshape((15,15)))
    plt.savefig("mask.png")


def visualize_nl_field(log_nl_field, figname, range_value, smooth_value):

    fig, ax = plt.subplots()
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, 2, 40)
    X, Y = np.meshgrid(x, y)
    Z = log_nl_field
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    ax.contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    ax.set_title((str(range_value)) + " " + str(smooth_value))
    plt.savefig(figname)
    plt.clf()

def visualize_image_and_nl_field(log_nl_field, image, filename, range_value, smooth_value, n):

    image = (np.log(image.numpy())).reshape((n,n))
    fig, ax = plt.subplots(nrows = 1, ncols = 2, figsize = (10,5))
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, 2, 40)
    X, Y = np.meshgrid(x, y)
    Z = log_nl_field
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    ax[0].imshow(image, vmin = -2, vmax = 6)
    ax[1].contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    ax[1].scatter(smooth_value, range_value, color = "red")
    ax[1].set_xlabel("smooth")
    ax[1].set_ylabel("range")
    plt.savefig(filename)
    plt.clf()

def evaluate_true_images(n, cell_size, number_of_reps, image_file_name, mask_file_name, parameter_file_name,
                         number_of_masks, number_of_parameters, version_type, classifier_name):

    irep = 9
    local_folder = "data/one_tenth/15_by_15/"
    eval_images = np.load((local_folder + "images/" + image_file_name))
    eval_parameters = np.load((local_folder + "parameters/" + parameter_file_name))
    eval_masks = np.load((local_folder + "masks/" + mask_file_name))
    classifier = torch_nn_architecture.Net()
    classifier.load_state_dict(torch.load((train_nn_folder + "/models/one_tenth/15_by_15/" +
                                           version_type + "/" + classifier_name + ".pth")))
    possible_ranges = [round(i*.05,2) for i in range(1,41)]
    possible_smooths = [round(i*.05,2) for i in range(1,41)]
    for iparam in range(70,number_of_parameters):
        range_value = eval_parameters[iparam,0]
        smooth_value = eval_parameters[iparam,1]
        for imask in range(number_of_masks):
            current_image = torch.from_numpy((process_images(eval_images[iparam,imask,:,:,:,:])).reshape((1,1,n,n))).float()
            current_mask = np.transpose(torch.from_numpy((eval_masks[iparam,imask,:,:,:,:])).reshape((n,n))).reshape((1,1,n,n)).float()
            field = produce_psi_field(possible_ranges, possible_smooths, current_image, current_mask, n, classifier)
            file_name = ("visualizations/nl_surface_range_" + str(range_value) + "_smooth_" + str(smooth_value) + "_" + str(imask) + ".png")
            visualize_image_and_nl_field(np.log(field), current_image, file_name, range_value, smooth_value, n)

    #Produce neural likelihood surfaces and parameter estimates for evaluation images
    #for i in range(0, number_of_parameters):
        #for j in range(0, number_of_replications):

        #current_image = evaluation_images[i,j,:,:]
        #psi_fields[i,j,:,:] = produce_psi_field(possible_ranges, possible_smooths, current_image, n)

n = 15
cell_size = .1
number_of_masks = 10
number_of_reps = 1
range_grid_size = 20
smooth_grid_size = 20
increment = .2
parameter_dim = 2
image_file_name = "eval_images_range_2_smooth_2_.2_increment_mask_10_nrep_1.npy"
number_of_parameters = 100
mask_file_name = "eval_masks_range_2_smooth_2_.2_increment_10_masks.npy"
version_type = "model5"
parameter_file_name = "eval_parameters.npy"
classifier_name = "classifier_nonlog_param_3000_masks_10ish_range_3_lr_0005_epochs_10_draws_10_batch_50"
evaluate_true_images(n, cell_size, number_of_reps, image_file_name, mask_file_name, parameter_file_name,
                     number_of_masks, number_of_parameters, version_type, classifier_name)