#This script produces uncalibrated neural likelihood surfaces in the single realization case.
import numpy as np
from append_directories import *
import sys
import scipy
from generate_true_evaluation_data import *
version = "model1"
import torch
nn_folder = append_directory(2) + "/nn"
sys.path.append(nn_folder)
from train_nn.torch_nn_architecture import *

#This is the transformation of the classifier into psi (which is proportional to the likelihood)
#function parameters:
    #images: numpy matrix of spatial field
    #parameters: numpy matrix of parameters
def multi_psi(images, masks, parameters):

    images_and_masks = np.concatenate([images, masks], axis = 1)
    classifier_outputs = parameter_classifier.forward([images_and_masks, parameters])
    psi_values = np.zeros(shape = (classifier_outputs.shape[0], 1))
    for i in range(classifier_outputs.shape[0]):
        output = classifier_outputs[i,:]
        if(output[1] == 1):
            psi_value = (1-output[0])/output[0]
        else:
            psi_value = output[1]/(1-output[1])

        psi_values[i,:] = psi_value

    return psi_values

#Produce the neural likelihood surface for the parameter grid over the parameter space
#function parameters:
    #possible_ranges: range values on the parameter grid
    #possible_smooths: smooth values on the parameter grid
    #image: spatial field (numpy matrix)
    #n: the square root of the number of spatial observations
def produce_psi_field(possible_ranges, possible_smooths, image, mask, n):

    number_of_parameter_pairs = len(possible_ranges)*len(possible_smooths)
    image = image.reshape((1, n, n, 1))
    mask = mask.reshape((1,n,n,1))
    image_and_mask = np.concatenate([image,mask], axis = 1)
    image_and_mask_matrix = np.repeat(image_and_mask, number_of_parameter_pairs, axis  = 0)
    ranges = (np.repeat(np.asarray(possible_ranges), 
                               len(possible_smooths), axis = 0)).reshape((number_of_parameter_pairs, 1))
    smooths = []
    smooths = (np.array(sum([(smooths + possible_smooths) for i 
                             in range(0, len(possible_smooths))], []))).reshape((number_of_parameter_pairs,1))
    parameter_matrix = np.concatenate([ranges, smooths], axis = 1)
    psi_field = (multi_psi(image_and_mask_matrix, parameter_matrix)).reshape((len(possible_smooths), len(possible_ranges)))

    return psi_field

def evaluate_true_images(n, cell_size, number_of_reps, image_file_name, number_of_masks,
                         number_of_parameters, mask_file_name, version_type):

    local_folder = "data/one_tenth/15_by_15/"
    eval_images = np.load((local_folder + "images/eval_images.npy"))
    eval_parameters = np.load((local_folder + "parameters/eval_parameters.npy"))
    eval_masks = np.load((local_folder + "masks/eval_masks.npy"))
    classifier = Net()
    classifier.load_state_dict(th.load((nn_folder + "/models/one_tenth/15_by_15/" + version_type + "/classifier.pth")))

    psi_fields = np.zeros((number_of_parameters, number_of_replications, 40, 40))

    #Produce neural likelihood surfaces and parameter estimates for evaluation images
    for i in range(0, number_of_parameters):
        for j in range(0, number_of_replications):

        current_image = evaluation_images[i,j,:,:]
        psi_fields[i,j,:,:] = produce_psi_field(possible_ranges, possible_smooths, current_image, n)


psi_field_file = ("data/" + image_name + "/" + version +
"/uncalibrated/single/reps/" + str(number_of_replications) +
"uncalibrated_neural_likelihood_surfaces_9_by_9_density_" 
+ image_name + "_image_" + str(number_of_replications) + ".npy")
np.save(psi_field_file, psi_fields)