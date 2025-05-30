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
from mpl_toolkits.axes_grid1 import ImageGrid
from matplotlib.lines import Line2D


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

def logit_transformation(predicted_labels):

    logit_labels = np.log(predicted_labels/(1-predicted_labels))
    return logit_labels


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

    version_type = "model2"
    increment = .05
    range_number = 40
    smooth_number = 40
    calibrated_nl_surfaces = evaluate_yearly_real_images_per_location_optimized_all_years(version_type, increment, range_number, 
                                                    smooth_number, location_index, visualize, residuals_type)
    return calibrated_nl_surfaces


def evaluate_yearly_real_images_across_locations_with_variables():

    visualize = True
    n = 20
    model_version = "model2"
    residuals_type = "residuals2"
    location_indices = [i for i in range(4500)]
    for location_index in location_indices:
        print(location_index)
        calibrated_nl_surfaces = evaluate_yearly_real_images_per_location_with_variables(location_index, visualize, residuals_type)
        np.save("data/one_tenth/" + str(n) + "_by_" + str(n) + "/" + model_version + "/gumbel_transformed_yearly_maxima_" + str(residuals_type) + "_calibrated_nl_surfaces_location_" + str(location_index) + ".npy", calibrated_nl_surfaces)

def visualize_image_and_unmasked_masked_calibrated_nl_field(log_nl_field, masked_log_nl_field, log_calibrated_nl_field,
                                                            masked_log_calibrated_nl_field, image, partial_image, mask,
                                                            filename, range_value, smooth_value, n, range_extent,
                                                            range_number):

    image = image.numpy().reshape((n,n))
    partial_image = partial_image.numpy().reshape((n,n))
    fig, ax = plt.subplots(figsize = (10,6), nrows = 2, ncols = 3, gridspec_kw={'width_ratios': [1,1,1],
                                                              'height_ratios': [1,1]})
    #grid = ImageGrid(fig, 111,  # similar to subplot(111)
                 #nrows_ncols=(2, 3),  # creates 2x2 grid of Axes
                 #axes_pad=0.1,  # pad between Axes in inch.
                 #cbar_mode=None
                 #)
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, range_extent, range_number)
    X, Y = np.meshgrid(x, y)
    possible_ranges = [round(.05*i,2) for i in range(1, 41)]
    possible_smooths = [round(.05*i,2) for i in range(1, 41)]
    
    for i in range(6):
        if(i == 0):
            im = ax[0,0].imshow(partial_image, vmin = -2, vmax = 6, alpha = mask.reshape((n,n)))
            #divider = make_axes_locatable(ax)
            #cax = divider.append_axes('right', size='5%', pad=0.05)
            ax[0,0].set_xticks(ticks = [0,9,19], labels = np.array([0,1,2]), fontsize = 12)
            ax[0,0].set_yticks(ticks = [0, 9,19], labels = np.array([0,1,2]), fontsize = 12)

        elif(i == 1):
            Z = masked_log_nl_field
            Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
            max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
            max_range = possible_ranges[max_indices[0]]
            max_smooth = possible_smooths[max_indices[1]]
            ax[0,1].contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
            #ax[0,1].set_xlabel("smooth", fontsize = 12)
            ax[0,1].set_ylabel("range", fontsize = 15)
            ax[0,1].scatter(smooth_value, range_value, s = 150, marker = "*", c = "black")
            ax[0,1].scatter(max_smooth, max_range, s = 150, marker = "o", c= "red")
            ax[0,1].set_xticks(ticks = [0.05,2.], labels = np.array([0,2]), fontsize = 12)
            ax[0,1].set_yticks(ticks = [0.05,1.,2.], labels = np.array([0,1,2]), fontsize = 12)
            legend_elements = [Line2D([0], [0], marker='*', color='w', label='True',
                          markerfacecolor='black', markersize=18), 
                          Line2D([0], [0], marker='o', color='w', label='Estimate',
                          markerfacecolor='red', markersize=12)]
            ax[0,1].legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="10")

        elif(i == 2):
            Z = masked_log_calibrated_nl_field
            Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
            max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
            max_range = possible_ranges[max_indices[0]]
            max_smooth = possible_smooths[max_indices[1]]
            ax[0,2].contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
            #ax.scatter(smooth_value, range_value, color = "red")
            #ax[0,2].set_xlabel("smooth", fontsize = 12)
            ax[0,2].set_ylabel("range", fontsize = 15)
            ax[0,2].scatter(smooth_value, range_value, s = 150, marker = "*", c = "black")
            ax[0,2].scatter(max_smooth, max_range, s = 150, marker = "o", c= "red")
            ax[0,2].set_xticks(ticks = [0.05,2.], labels = np.array([0,2]), fontsize = 12)
            ax[0,2].set_yticks(ticks = [0.05,1.,2.], labels = np.array([0,1,2]), fontsize = 12)
            legend_elements = [Line2D([0], [0], marker='*', color='w', label='True',
                          markerfacecolor='black', markersize=18), 
                          Line2D([0], [0], marker='o', color='w', label='Estimate',
                          markerfacecolor='red', markersize=12)]
            ax[0,2].legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="10")


        elif(i == 3):
            im = ax[1,0].imshow(image, vmin = -2, vmax = 6)
            ax[1,0].set_xticks(ticks = [0,9,19], labels = np.array([0,1,2]), fontsize = 12)
            ax[1,0].set_yticks(ticks = [0,9,19], labels = np.array([0,1,2]), fontsize = 12)
            #divider = make_axes_locatable(ax)
            #cax = dividar.append_axes('right', size='5%', pad=0.05)

        elif(i == 4):
            Z = log_nl_field
            Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
            ax[1,1].contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
            max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
            max_range = possible_ranges[max_indices[0]]
            max_smooth = possible_smooths[max_indices[1]]
            #ax.scatter(smooth_value, range_value, color = "red")
            #ax[1,1].set_xlabel("smooth", fontsize = 12)
            ax[1,1].set_ylabel("range", fontsize = 15)
            ax[1,1].scatter(smooth_value, range_value, s = 150, marker = "*", c = "black")
            ax[1,1].scatter(max_smooth, max_range, s = 150, marker = "o", c= "red")
            ax[1,1].set_xticks(ticks = [0.05,2.], labels = np.array([0,2]), fontsize = 12)
            ax[1,1].set_yticks(ticks = [0.05,1.,2.], labels = np.array([0,1,2]), fontsize = 12)
            legend_elements = [Line2D([0], [0], marker='*', color='w', label='True',
                          markerfacecolor='black', markersize=18), 
                          Line2D([0], [0], marker='o', color='w', label='Estimate',
                          markerfacecolor='red', markersize=12)]
            ax[1,1].legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="10")

        else:
            Z = log_calibrated_nl_field
            Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
            max_indices = np.unravel_index(np.argmax(Z, axis=None), Z.shape)
            max_range = possible_ranges[max_indices[0]]
            max_smooth = possible_smooths[max_indices[1]]
            ax[1,2].contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
            ax[1,2].scatter(smooth_value, range_value, s = 150, marker = "*", c = "black")
            ax[1,2].scatter(max_smooth, max_range, s = 150, marker = "o", c= "red")
            ax[1,2].set_xticks(ticks = [0.05,2.], labels = np.array([0,2]), fontsize = 12)
            ax[1,2].set_yticks(ticks = [0.05,1.,2.], labels = np.array([0,1,2]), fontsize = 12)
            ax[1,2].set_ylabel("range", fontsize = 15)
            legend_elements = [Line2D([0], [0], marker='*', color='w', label='True',
                          markerfacecolor='black', markersize=18), 
                          Line2D([0], [0], marker='o', color='w', label='Estimate',
                          markerfacecolor='red', markersize=12)]
            ax[1,2].legend(handles = legend_elements, facecolor='white', framealpha=1, fontsize="10")

    fig.text(x = .47, y = .48, s = "smooth", fontsize = 15)
    fig.text(x = .47, y = .07, s = "smooth", fontsize = 15)
    fig.text(x = .75, y = .48, s = "smooth", fontsize = 15)
    fig.text(x = .75, y = .07, s = "smooth", fontsize = 15)
    fig.text(x = .18, y = .9, s = "Spatial Field", fontsize = 15)
    fig.text(x = .4, y = .9, s = "Neural (Uncalibrated)", fontsize = 15)
    fig.text(x = .68, y = .9, s = "Neural (Calibrated)", fontsize = 15)
    #plt.tight_layout()
    plt.savefig(filename)
    plt.clf()


def produce_mask_from_image(image):
    
    mask = np.where(image == 0, 0, 1)
    return mask

def evaluate_true_images_masked_vs_unmasked_calibrated(n, image_file_name, parameter_file_name, number_of_masks,
                                            number_of_parameters, version_type, classifier_name, range_extent,
                                            range_number):
    
    local_folder = "data/one_tenth/" + str(n) + "_by_" + str(n) + "/"
    image_folder = str(n) + "_by_" + str(n)
    eval_full_images = np.load((local_folder + "images/" + image_file_name))
    eval_parameters = np.load((local_folder + "parameters/" + parameter_file_name))
    print(eval_parameters.shape)
    eval_masks = sample_masks(number_of_masks, n)
    eval_images = elementwise_multiplication_image_mask(process_images(eval_full_images), eval_masks, n, number_of_masks, number_of_parameters)
    classifier = torch_nn_architecture.Net()
    classifier.load_state_dict(torch.load((train_nn_folder + "/models/one_tenth/" + str(n) + "_by_" + str(n) + "/" +
                                           version_type + "/" + classifier_name + ".pth")))
    logistic_regression_model_file_name = (calibration_folder + "/models/one_tenth/" + image_folder + "/" 
                                           + version_type + "/logistic_regression_model_wtih_logit_transformation.pkl")
    with open(logistic_regression_model_file_name, 'rb') as f:
        logistic_regression_model = pickle.load(f)
    possible_ranges = [round(i*.05,2) for i in range(1,(range_number + 1))]
    possible_smooths = [round(i*.05,2) for i in range(1,41)]
    image_folder = str(n) + "_by_" + str(n)
    unmask = torch.ones((1,1,n,n)).float()
    for iparam in range(50,100,2):
        print(iparam)
        range_value = eval_parameters[iparam,0]
        smooth_value = eval_parameters[iparam,1]
        for imask in range(5):
            current_full_image = torch.from_numpy((process_images(eval_full_images[iparam,imask,:,:,:])).reshape((1,1,n,n))).float()
            current_image = torch.from_numpy(eval_images[iparam,imask,:,:,:]).reshape((1,1,n,n)).float()
            current_mask = (torch.from_numpy(produce_mask_from_image(current_image))).float()
            current_image[current_image == 0] = -50.
            print(current_image)
            #current_mask = np.transpose(torch.from_numpy((eval_masks[imask,:,:,:])).reshape((n,n))).reshape((1,1,n,n)).float()
            masked_nl_surface = produce_psi_field(possible_ranges, possible_smooths, current_image, current_mask, n, classifier)
            calibrated_masked_nl_surface = produce_calibrated_field(masked_nl_surface, logistic_regression_model)
            nl_surface = produce_psi_field(possible_ranges, possible_smooths, current_full_image, unmask, n, classifier)
            calibrated_nl_surface = produce_calibrated_field(nl_surface, logistic_regression_model)
            file_name = ("visualizations/" + image_folder + "/" + str(version_type) + "/masked_vs_unmasked/calibrated_nl_surface_range_" + str(range_value) + "_smooth_" + str(smooth_value) + "_" + str(imask) + ".png")
            visualize_image_and_unmasked_masked_calibrated_nl_field(np.log(nl_surface), np.log(masked_nl_surface), np.log(calibrated_nl_surface),
                                                            np.log(calibrated_masked_nl_surface), current_full_image, current_image, current_mask,
                                                            file_name, range_value, smooth_value, n, range_extent,
                                                            range_number)

def evaluate_true_images_masked_vs_unmasked_calibrated_with_variables():

    n = 20
    image_file_name = "eval_full_images_range_2_smooth_2_.2_increment_nrep_10.npy"
    parameter_file_name = "eval_parameters_range_2_smooth_2_.2_increment_nrep_10.npy"
    number_of_masks = 10
    number_of_parameters = 100
    version_type = "model2"
    classifier_name = "classifier_dropout_rotated_masks_rebalanced_parameters_rebalanced_masked_not_boundary_log_lr_0005_param_3000_masks_50_nrep_10_range_2_epochs_10_draws_1"
    range_extent = 2.
    range_number = 40
    evaluate_true_images_masked_vs_unmasked_calibrated(n, image_file_name, parameter_file_name, number_of_masks,
                                        number_of_parameters, version_type, classifier_name, range_extent,
                                            range_number)
    

def produce_parameter_estimate(nl_surface, possible_ranges, possible_smooths):

    max_indices = np.unravel_index(np.argmax(nl_surface, axis=None), nl_surface.shape)
    max_range = possible_ranges[max_indices[0]]
    max_smooth = possible_smooths[max_indices[1]]
    return np.array([max_range, max_smooth])

def visualize_masked_vs_unmasked_parameter_estimates(true_parameters, neural_parameters, masked_neural_parameters,
                                                     figname):

    fig, ax = plt.subplots(figsize = (10,4), nrows = 1, ncols = 3, gridspec_kw={'width_ratios': [1,1,1]})
    neural_parameters = neural_parameters + np.random.normal(0, .02, (3, 10, 2))
    masked_neural_parameters = masked_neural_parameters + np.random.normal(0, .02, (3, 10, 2))
    for i in range(3):
    
        ax[i].scatter(neural_parameters[i,:,1], neural_parameters[i,:,0],
                            s = 20, marker = 'o', c = 'purple')
        ax[i].scatter(masked_neural_parameters[i,:,1], masked_neural_parameters[i,:,0],
                            s = 20, marker = 'o', c = 'lime')
        ax[i].scatter(true_parameters[i,1], true_parameters[i,0], s = 150, marker = "*", c = "black")
        ax[i].set_xticks(ticks = [0.05,.5,1.,1.5,2.], labels = np.array([0,.5,1.,1.5,2.]), fontsize = 12)
        ax[i].set_yticks(ticks = [0.05,.5,1.,1.5,2.], labels = np.array([0,.5,1.,1.5,2.]), fontsize = 12)
        legend_elements = [Line2D([0], [0], marker='*', color='w',
                                markerfacecolor='black', markersize = 14),
                                Line2D([0], [0], marker='o', color='w',
                                markerfacecolor='purple', markersize=9), 
                                Line2D([0], [0], marker='o', color='w',
                                markerfacecolor='lime', markersize = 9)]
        ax[i].legend(handles=legend_elements, labels = ["True", "NL", "MNL"], fontsize = 12)

    ax[0].set_ylabel("range", fontsize = 15)
    fig.text(x = .46, y = .01, s = "smooth", fontsize = 15)
    #plt.tight_layout()
    plt.savefig(figname)
    plt.clf()


def evaluate_true_masked_vs_unmasked_parameter_estimates(n, image_file_name, parameter_file_name, number_of_masks,
                                                         version_type, classifier_name, range_number):

    
    local_folder = "data/one_tenth/" + str(n) + "_by_" + str(n) + "/"
    image_folder = str(n) + "_by_" + str(n)
    eval_full_images = np.load((local_folder + "images/" + image_file_name))
    eval_parameters = np.load((local_folder + "parameters/" + parameter_file_name))
    eval_masks = sample_masks(number_of_masks, n)
    number_of_parameters = 100
    eval_images = elementwise_multiplication_image_mask(process_images(eval_full_images), eval_masks, n, number_of_masks, number_of_parameters)
    classifier = torch_nn_architecture.Net()
    classifier.load_state_dict(torch.load((train_nn_folder + "/models/one_tenth/" + str(n) + "_by_" + str(n) + "/" +
                                           version_type + "/" + classifier_name + ".pth")))
    possible_ranges = [round(i*.05,2) for i in range(1,(range_number + 1))]
    possible_smooths = [round(i*.05,2) for i in range(1,41)]
    image_folder = str(n) + "_by_" + str(n)
    unmask = torch.ones((1,1,n,n)).float()
    masked_neural_parameters = np.zeros((100,10,2))
    neural_parameters = np.zeros((100,10,2))
    for iparam in range(number_of_parameters):
        print(iparam)
        range_value = eval_parameters[iparam,0]
        smooth_value = eval_parameters[iparam,1]
        for imask in range(number_of_masks):
            current_full_image = torch.from_numpy((process_images(eval_full_images[iparam,imask,:,:,:])).reshape((1,1,n,n))).float()
            current_image = torch.from_numpy(eval_images[iparam,imask,:,:,:]).reshape((1,1,n,n)).float()
            current_mask = (torch.from_numpy(produce_mask_from_image(current_image))).float()
            current_image[current_image == 0] = -50.
            masked_nl_surface = produce_psi_field(possible_ranges, possible_smooths, current_image, current_mask, n, classifier)
            nl_surface = produce_psi_field(possible_ranges, possible_smooths, current_full_image, unmask, n, classifier)
            masked_neural_parameters[iparam,imask,:] = produce_parameter_estimate(masked_nl_surface, possible_ranges, possible_smooths)
            print(masked_neural_parameters[iparam,imask,:])
            neural_parameters[iparam,imask,:] = produce_parameter_estimate(nl_surface, possible_ranges, possible_smooths)

    np.save("data/one_tenth/20_by_20/model2/masked_vs_unmasked/true_unmasked_neural_estimates_range_2_smooth_2_.2_increment_nrep_10.npy", neural_parameters)
    np.save("data/one_tenth/20_by_20/model2/masked_vs_unmasked/true_masked_neural_estimates_range_2_smooth_2_.2_increment_nmask_10.npy", masked_neural_parameters)

def evaluate_true_masked_vs_unmasked_parameter_estimates_with_variables():

    n = 20
    image_file_name = "eval_full_images_range_2_smooth_2_.2_increment_nrep_10.npy"
    parameter_file_name = "eval_parameters_range_2_smooth_2_.2_increment_nrep_10.npy"
    number_of_masks = 10
    version_type = "model2"
    classifier_name = "classifier_dropout_rotated_masks_rebalanced_parameters_rebalanced_masked_not_boundary_log_lr_0005_param_3000_masks_50_nrep_10_range_2_epochs_10_draws_1"
    range_number = 40
    evaluate_true_masked_vs_unmasked_parameter_estimates(n, image_file_name, parameter_file_name, number_of_masks,
                                                         version_type, classifier_name, range_number)
    

def visualize_masked_vs_unmasked_parameter_estimates_with_variables():

    n = 20
    local_folder = "data/one_tenth/" + str(n) + "_by_" + str(n) + "/"
    version_type = "model2"
    parameter_file_name = "eval_parameters_range_2_smooth_2_.2_increment_nrep_10.npy"
    true_parameters = np.load((local_folder + "parameters/" + parameter_file_name))
    image_folder = str(n) + "_by_" + str(n)
    neural_parameters = np.load("data/one_tenth/20_by_20/model2/masked_vs_unmasked/true_unmasked_neural_estimates_range_2_smooth_2_.2_increment_nrep_10.npy")
    masked_neural_parameters = np.load("data/one_tenth/20_by_20/model2/masked_vs_unmasked/true_masked_neural_estimates_range_2_smooth_2_.2_increment_nmask_10.npy")
    figname = ("visualizations/" + image_folder + "/" + str(version_type) + "/masked_vs_unmasked/true_masked_vs_unmasked_parameter_estimates.png")
    true_parameters = true_parameters[[82,45,27],:]
    neural_parameters = neural_parameters[[82,44,27],:]
    masked_neural_parameters = masked_neural_parameters[[82,44,27],:]
    visualize_masked_vs_unmasked_parameter_estimates(true_parameters, neural_parameters, masked_neural_parameters,
                                                     figname)
    
visualize_masked_vs_unmasked_parameter_estimates_with_variables()