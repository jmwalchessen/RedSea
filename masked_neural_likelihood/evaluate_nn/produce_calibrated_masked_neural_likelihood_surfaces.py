import numpy as np
import matplotlib.pyplot as plt
import append_directories
import sys
import torch
nn_folder = (append_directories.append_directory(2) + "/nn")
train_nn_folder = (append_directories.append_directory(2) + "/nn/train_nn")
sys.path.append(train_nn_folder)
import torch_nn_architecture
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable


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
    psi_field = (multi_psi(image_and_mask_matrix, parameter_matrix, parameter_classifier)).reshape((len(possible_ranges), len(possible_smooths)))

    return psi_field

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


def visualize_nl_field(log_nl_field, figname, range_value, smooth_value, range_extent, range_number):

    fig, ax = plt.subplots()
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, range_extent, range_number)
    X, Y = np.meshgrid(x, y)
    Z = log_nl_field
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    ax.contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    ax.set_title((str(range_value)) + " " + str(smooth_value))
    plt.savefig(figname)
    plt.clf()

def visualize_image_and_nl_field(log_nl_field, image, filename, range_value, smooth_value, n, range_extent, range_number):

    image = image.numpy().reshape((n,n))
    fig, ax = plt.subplots(nrows = 1, ncols = 2, figsize = (10,5))
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, range_extent, range_number)
    X, Y = np.meshgrid(x, y)
    Z = log_nl_field
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    im = ax[0].imshow(image, vmin = np.min(image), vmax = np.max(image))
    divider = make_axes_locatable(ax[0])
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical')
    ax[1].contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    ax[1].scatter(smooth_value, range_value, color = "red")
    ax[1].set_xlabel("smooth")
    ax[1].set_ylabel("range")
    plt.savefig(filename)
    plt.clf()

def sample_masks(number_of_masks, n):
    image_name = str(n) + "_by_" + str(n)
    masks = np.load("data/one_tenth/" + image_name + "/masks/flattened_boundary_masks.npy")
    sampled_indices = (np.random.randint(0, masks.shape[0], number_of_masks)).tolist()
    sampled_masks = (masks[sampled_indices,:]).reshape((number_of_masks,1,n,n))
    return sampled_masks

def elementwise_multiplication_image_mask(images, masks, n, number_of_masks, number_of_parameters):

    masked_images = np.zeros((number_of_parameters,number_of_masks,1,n,n))
    for iparam in range(number_of_parameters):
        for imask in range(number_of_masks):
            masked_images[iparam,imask,:,:,:] = np.multiply(images[iparam,imask,:,:,:], masks[imask,:,:,:])
    return masked_images


def evaluate_true_images_masked_vs_unmasked(n, image_file_name, parameter_file_name, number_of_masks,
                                            number_of_parameters, version_type, classifier_name, range_extent,
                                            range_number):
    
    local_folder = "data/one_tenth/" + str(n) + "_by_" + str(n) + "/"
    eval_full_images = np.load((local_folder + "images/" + image_file_name))
    eval_parameters = np.load((local_folder + "parameters/" + parameter_file_name))
    eval_masks = sample_masks(number_of_masks, n)
    eval_images = elementwise_multiplication_image_mask(process_images(eval_full_images), eval_masks, n, number_of_masks, number_of_parameters)
    classifier = torch_nn_architecture.Net()
    classifier.load_state_dict(torch.load((train_nn_folder + "/models/one_tenth/" + str(n) + "_by_" + str(n) + "/" +
                                           version_type + "/" + classifier_name + ".pth")))
    possible_ranges = [round(i*.05,2) for i in range(1,(range_number + 1))]
    possible_smooths = [round(i*.05,2) for i in range(1,41)]
    image_folder = str(n) + "_by_" + str(n)
    unmask = torch.ones((1,1,n,n)).float()
    for iparam in range(0,number_of_parameters,3):
        print(iparam)
        range_value = eval_parameters[iparam,0]
        smooth_value = eval_parameters[iparam,1]
        for imask in range(number_of_masks):
            current_full_image = torch.from_numpy((process_images(eval_full_images[iparam,imask,:,:,:])).reshape((1,1,n,n))).float()
            current_image = torch.from_numpy(eval_images[iparam,imask,:,:,:]).reshape((1,1,n,n)).float()
            current_mask = np.transpose(torch.from_numpy((eval_masks[imask,:,:,:])).reshape((n,n))).reshape((1,1,n,n)).float()
            field = produce_psi_field(possible_ranges, possible_smooths, current_image, current_mask, n, classifier)
            unmasked_field = produce_psi_field(possible_ranges, possible_smooths, current_full_image, unmask, n, classifier)
            file_name = ("visualizations/" + image_folder + "/" + str(version_type) + "/masked_vs_unmasked/nl_surface_range_" + str(range_value) + "_smooth_" + str(smooth_value) + "_" + str(imask) + ".png")
            print(file_name)
            visualize_image_and_unmasked_masked_calibrated_nl_field(np.log(field), np.log(unmasked_field), current_full_image, current_image,
                                                         eval_masks[imask,:,:,:].reshape((n,n)), file_name,
                                                         range_value, smooth_value, n, range_extent, range_number)
            

def evaluate_true_images_masked_vs_unmasked_with_variables():

    n = 20
    image_file_name = "eval_full_images_range_2_smooth_2_.2_increment_nrep_10.npy"
    parameter_file_name = "eval_parameters_range_2_smooth_2_.2_increment.npy"
    number_of_masks = 10
    number_of_parameters = 100
    version_type = "model2"
    classifier_name = "classifier_dropout_rotated_masks_rebalanced_parameters_rebalanced_masked_not_boundary_log_lr_0005_param_3000_masks_50_nrep_10_range_2_epochs_10_draws_1"
    range_extent = 2.
    range_number = 40
    evaluate_true_images_masked_vs_unmasked(n, image_file_name, parameter_file_name, number_of_masks,
                                            number_of_parameters, version_type, classifier_name, range_extent,
                                            range_number)