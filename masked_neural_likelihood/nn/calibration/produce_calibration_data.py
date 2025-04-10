import numpy as np
import subprocess
import os
import scipy
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from scipy.stats.qmc import LatinHypercube as LHS
import sys
from append_directories import *
train_nn_folder = (append_directory(2) + "/train_nn")
sys.path.append(train_nn_folder)
import torch_nn_architecture


def generate_brown_resnick_process_per_parameter(n, cell_size, number_of_reps, range_value, smooth_value, parameter_index,
                                                 image_file_name, number_of_masks):

    subprocess.run(["Rscript", "approximate_brown_resnick_data_generation_per_parameter.R", str(n), str(cell_size),
                    str(number_of_reps), str(image_file_name), str(number_of_masks), str(range_value), str(smooth_value),
                    str(parameter_index)],
                    check = True, capture_output = True, text = False)
    image_file =("data/one_tenth/" + str(n) + "_by_" + str(n) + "/images/" + image_file_name + "_"
                 + str(parameter_index+1) + ".npy")
    images = np.load(image_file)
    os.remove(image_file)
    return images

def generate_brown_resnick_process(n, cell_size, number_of_reps, number_of_parameters,
                                   image_file_name, number_of_masks, parameters_file):

    subprocess.run(["Rscript", "approximate_brown_resnick_data_generation.R", str(n), str(cell_size),
                    str(number_of_reps), str(image_file_name), str(number_of_masks), str(parameters_file)],
                    check = True, capture_output = True, text = False)
    images = np.zeros((0,number_of_masks,number_of_reps,1,n,n))
    for parameter_index in range(number_of_parameters):
        print(parameter_index)
        current_image_file =("data/one_tenth/"+ str(n) + "_by_" + str(n) + "/images/" + image_file_name + "_"
                                  + str(parameter_index+1) + ".npy")
        if(os.path.exists(current_image_file) == False):
            
           subprocess.run(["Rscript", "approximate_brown_resnick_data_generation_per_parameter.R", str(n), str(cell_size),
                    str(number_of_reps), str(image_file_name), str(number_of_masks), str(parameters_file),
                    str(parameter_index+1)],
                    check = True, capture_output = True, text = False) 
        current_images = np.load(current_image_file)
        current_images = current_images.reshape((1,number_of_masks,number_of_reps,1,n,n))
        images = np.concatenate([images, current_images], axis = 0)
        os.remove(current_image_file)
    os.remove(parameters_file)
    return images


def generate_permutations(number_of_reps, number_of_masks, number_of_parameters):

    permutation_file = "temporary_permutations.npy"
    subprocess.run(["Rscript", "generate_permutations.R", str(number_of_reps),
                    str(number_of_masks), str(number_of_parameters), str(permutation_file)],
                    check = True, capture_output = True, text = False)
    permutations = np.load(permutation_file)
    os.remove(permutation_file)
    permutations = permutations.reshape((number_of_masks, number_of_reps, number_of_parameters))
    return permutations


def generate_parameters_and_brown_resnick_images(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters,
                                           cell_size, number_of_masks, parameters_npfile):

    lhs_sampler = scipy.stats.qmc.LatinHypercube(d = 2)
    parameter_matrix = lhs_sampler.random(n = number_of_parameters)
    parameter_matrix[:,0] = range_scalar*parameter_matrix[:,0]
    parameter_matrix[:,1] = smooth_scalar*parameter_matrix[:,1]
    np.save(parameters_npfile, parameter_matrix)
    images = np.zeros((0,number_of_masks,number_of_reps,n,n))
    image_file_name = "temporary_br_images"
    images = generate_brown_resnick_process(n, cell_size, number_of_reps, number_of_parameters, image_file_name,
                                            number_of_masks, parameters_npfile)
    return images, parameter_matrix

def generate_masks(number_of_masks, number_of_reps, number_of_parameters, n):

    sampled_masks = np.zeros((0,number_of_masks,number_of_reps,1,n,n))
    boundary_masks = np.load("data/one_tenth/" + str(n) + "_by_"+ str(n) + "/masks/boundary_masks.npy")
    tnmasks = boundary_masks.shape[0]
    for iparam in range(number_of_parameters):
        sampled_indices = np.random.randint(0, tnmasks, number_of_masks)
        current_sample = np.tile((boundary_masks[sampled_indices,:,:]).reshape((1,number_of_masks,1,1,n,n)), (1,1,number_of_reps,1,1,1))
        sampled_masks = np.concatenate([sampled_masks, current_sample], axis = 0)
    return sampled_masks
    

def resize_images_masks_parameters(images, masks, parameters, n):

    number_of_parameters = images.shape[0]
    number_of_masks = images.shape[1]
    number_of_reps = images.shape[2]
    parameters = np.tile(parameters.reshape(number_of_parameters,1,1,2), reps = (1,number_of_masks,number_of_reps,1))
    return masks,parameters


def permute_parameters(parameters, permutations, number_of_parameters, number_of_masks, number_of_reps):

    permutations = np.subtract(permutations.reshape((number_of_parameters,number_of_masks,number_of_reps)),
                               np.ones((number_of_parameters,number_of_masks,number_of_reps)))
    #parameter shape = (parameter numbner, mask number, rep number, parameter dim)
    parameter_dim = parameters.shape[3]
    permuted_parameters = np.zeros((number_of_parameters,number_of_masks,number_of_reps,parameter_dim))
    for j in range(number_of_masks):
        for k in range(number_of_reps):
            current_permutation = (permutations[:,j,k]).tolist()
            for i in range(number_of_parameters):
                permuted_parameters[i,j,k,:] = parameters[int(current_permutation[i]),j,k,:]
    return permuted_parameters


def resize_permute_and_label(images, masks, parameters, n, permutations):

    number_of_parameters = images.shape[0]
    number_of_masks = images.shape[1]
    number_of_reps = images.shape[2]
    masks, parameters = resize_images_masks_parameters(images, masks, parameters, n)
    permuted_parameters = permute_parameters(parameters, permutations, number_of_parameters, number_of_masks, number_of_reps)
    masks = masks.reshape((number_of_masks*number_of_parameters*number_of_reps,n,n))
    images = images.reshape((number_of_masks*number_of_parameters*number_of_reps,n,n))
    parameters = parameters.reshape((number_of_masks*number_of_parameters*number_of_reps,2))
    permuted_parameters = permuted_parameters.reshape((number_of_masks*number_of_parameters*number_of_reps,2))
    true_classes = np.zeros((number_of_masks*number_of_parameters*number_of_reps))
    false_classes = np.ones((number_of_masks*number_of_parameters*number_of_reps))
    images = (np.concatenate([images, images], axis = 0))
    images = images.reshape((images.shape[0],1,n,n))
    parameters = np.concatenate([parameters, permuted_parameters], axis = 0)
    masks = np.concatenate([masks, masks], axis = 0)
    masks = masks.reshape((masks.shape[0],1,n,n))
    classes = (np.concatenate([true_classes, false_classes], axis = 0))
    classes = classes.reshape((classes.shape[0],1))
    return images, parameters, masks, classes


def transpose_across_axis(images):

    for i in range(images.shape[0]):
        images[i,0,:,:] = np.transpose(images[i,0,:,:])
    return images

#assume dim(images/masks)=total,n,n
def mask_images(images,masks):
    tnrep = images.shape[0]
    for irep in range(tnrep):  
        images[irep,0,:,:] = np.multiply(images[irep,0,:,:], masks[irep,0,:,:])
    images[images == 0] = -50
    return images


def process_images(images, masks):

    images = np.log(images)
    images = mask_images(images, masks)
    inf_tf_array = np.isinf(images)
    nan_tf_array = np.isnan(images)
    images[inf_tf_array] = 0
    images[nan_tf_array] = 0
    return images

def load_classifier(classifier_name, device, image_folder, version_type):

    classifier = (torch_nn_architecture.Net()).to(device)
    classifier.load_state_dict(torch.load((train_nn_folder + "/models/one_tenth/" + image_folder + "/" +
                                           version_type + "/" + classifier_name + ".pth")))
    return classifier


def get_training_and_evaluation_data(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters, cell_size,
                                     number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters):

    matrix_type = str(n) + "_by_" + str(n)
    masks_file = "data/one_tenth/" + matrix_type + "/masks/boundary_masks.npy"
    parameters_npfile = "data/one_tenth/" + matrix_type + "/parameters/temporary_parameters.npy"
    train_images, train_parameters = generate_parameters_and_brown_resnick_images(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters,
                                                          cell_size, number_of_masks, parameters_npfile)
    eval_images, eval_parameters = generate_parameters_and_brown_resnick_images(range_scalar, smooth_scalar, number_of_evaluation_reps,
                                                         n, number_of_evaluation_parameters,
                                                         cell_size, number_of_masks, parameters_npfile)
    
    train_masks = generate_masks(number_of_masks, number_of_reps, number_of_parameters, n)
    eval_masks = generate_masks(number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters, n)
    train_permutations = generate_permutations(number_of_reps, number_of_masks, number_of_parameters)
    eval_permutations = generate_permutations(number_of_evaluation_reps, number_of_masks, number_of_evaluation_parameters)
    train_images, train_parameters, train_masks, train_classes = resize_permute_and_label(train_images, train_masks, train_parameters, n, train_permutations)
    eval_images, eval_parameters, eval_masks, eval_classes = resize_permute_and_label(eval_images, eval_masks, eval_parameters, n, eval_permutations)
    train_images = process_images(train_images, train_masks)
    eval_images = process_images(eval_images, eval_masks)

    return train_images, train_parameters, train_masks, train_classes, eval_images, eval_parameters, eval_masks, eval_classes


def get_evaluation_data(range_scalar, smooth_scalar, n, cell_size,
                        number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters):

    matrix_type = str(n) + "_by_" + str(n)
    masks_file = "data/one_tenth/" + matrix_type + "/masks/boundary_masks.npy"
    parameters_npfile = "data/one_tenth/" + matrix_type + "/parameters/temporary_parameters.npy"
    eval_images, eval_parameters = generate_parameters_and_brown_resnick_images(range_scalar, smooth_scalar, number_of_evaluation_reps,
                                                         n, number_of_evaluation_parameters,
                                                         cell_size, number_of_masks, parameters_npfile)
    eval_masks = generate_masks(number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters, n)
    eval_permutations = generate_permutations(number_of_evaluation_reps, number_of_masks, number_of_evaluation_parameters)
    eval_images, eval_parameters, eval_masks, eval_classes = resize_permute_and_label(eval_images, eval_masks, eval_parameters, n, eval_permutations)
    eval_images = process_images(eval_images, eval_masks)

    return eval_images, eval_parameters, eval_masks, eval_classes
    
    
def produce_classes(probabilities):

    labels = torch.where(probabilities > .5,1,0)
    return labels

def classify_calibration_data(images, parameters, masks, classifier_name, device, image_folder, version_type):

    classifier = load_classifier(classifier_name, device, image_folder, version_type)
    images_and_masks = np.concatenate([images,masks], axis = 1)
    images_and_masks = (torch.from_numpy(images_and_masks)).float().to(device)
    parameters = (torch.from_numpy(parameters)).float().to(device)
    nrep = parameters.shape[0]
    batch_split = 100
    images_and_masks_list = torch.split(images_and_masks, batch_split, dim = 0)
    parameters_list = torch.split(parameters, batch_split, dim = 0)
    predicted_probabilities = torch.zeros((0,1))
    for i in range(len(parameters_list)):
        results = classifier.forward(images_and_masks_list[i], parameters_list[i])
        predicted_probabilities = torch.cat([predicted_probabilities, results.detach().cpu()], dim = 0)
    predicted_probabilities = predicted_probabilities.reshape((nrep,1))
    predicted_classes = produce_classes(predicted_probabilities)
    predicted_classes = predicted_classes.reshape((nrep,1))
    return predicted_probabilities, predicted_classes


def get_calibration_training_and_evaluation_data(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters, cell_size,
                                                 number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters,
                                                 classifier_name, device, image_folder, version_type):

    
    train_and_eval_data = get_training_and_evaluation_data(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters,
                                                           cell_size, number_of_masks, number_of_evaluation_reps,
                                                           number_of_evaluation_parameters)
    
    train_images = train_and_eval_data[0]
    train_parameters = train_and_eval_data[1]
    train_masks = train_and_eval_data[2]
    train_classes = train_and_eval_data[3]
    eval_images = train_and_eval_data[4]
    eval_parameters = train_and_eval_data[5]
    eval_masks = train_and_eval_data[6]
    eval_classes = train_and_eval_data[7]
    print("train images")
    print(train_images.shape)
    print("train masks")
    print(train_masks.shape)
    print("train parameters")
    print(train_parameters.shape)
    print("train classes")
    print(train_classes.shape)

    print("eval images")
    print(eval_images.shape)
    print("eval masks")
    print(eval_masks.shape)
    print("eval parameters")
    print(eval_parameters.shape)
    print("eval classes")
    print(eval_classes.shape)
    train_predicted_probabilities_and_classes = classify_calibration_data(train_images, train_parameters, train_masks,
                                                        classifier_name, device, image_folder, version_type)
    train_predicted_probabilities = train_predicted_probabilities_and_classes[0]
    train_predicted_classes = train_predicted_probabilities_and_classes[1]

    eval_predicted_probabilities_and_classes = classify_calibration_data(eval_images, eval_parameters, eval_masks,
                                                        classifier_name, device, image_folder, version_type)
    eval_predicted_probabilities = eval_predicted_probabilities_and_classes[0]
    eval_predicted_classes = eval_predicted_probabilities_and_classes[1]
    train_predicted_classes = train_predicted_classes.detach().cpu().numpy()
    eval_predicted_classes = eval_predicted_classes.detach().cpu().numpy()
    train_predicted_probabilities = train_predicted_probabilities.detach().cpu().numpy()
    eval_predicted_probabilities = eval_predicted_probabilities.detach().cpu().numpy()
    
    return train_classes, train_predicted_probabilities, train_predicted_classes, eval_classes, eval_predicted_probabilities, eval_predicted_classes
