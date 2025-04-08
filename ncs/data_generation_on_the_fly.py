import numpy as np
import sys
from numpy import linalg
import torch
from torch.utils.data import Dataset, DataLoader
import subprocess
import os
import scipy
from scipy.stats.qmc import LatinHypercube as LHS
import matplotlib.pyplot as plt

def log_transformation(images):

    images = np.log(np.where(images !=0, images, np.min(images[images != 0])))

    return images

def generate_brown_resnick_process(range_value, smooth_value, number_of_replicates, seed_value, n):

    subprocess.run(["Rscript", "brown_resnick_data_generation.R", str(round(range_value, 2)),
                    str(smooth_value), str(number_of_replicates), str(seed_value), str(n**2)],
                    check = True, capture_output = True, text = False)
    images = np.load("temporary_brown_resnick_samples.npy")
    os.remove("temporary_brown_resnick_samples.npy")
    images = images.reshape((number_of_replicates,1,n,n))
    return images



def generate_brown_resnick_process_multiple_parameters(cell_size, number_of_replicates, n, image_file_name, parameter_file_name,
                                                       number_of_parameters):

    subprocess.run(["Rscript", "brown_resnick_data_generation_multiple_parameters.R", str(n), str(cell_size), 
                    str(number_of_replicates), str(image_file_name), str(parameter_file_name)],
                    check = True, capture_output = True, text = False)
    
    images = np.zeros((0,n**2))
    for parameter_index in range(number_of_parameters):
        current_image_file =("data/one_tenth/" + str(n) + "_by_" + str(n) + "/images/" + image_file_name + "_"
                                  + str(parameter_index+1) + ".npy")
        current_images = np.load(current_image_file)
        images = np.concatenate([images, current_images], axis = 0)
        os.remove(current_image_file)
    images = images.reshape((images.shape[0],1,n,n))
    return images


def load_boundary_masks(n):

    boundary_masks = np.load(("data/one_tenth/" + str(n) + "_by_" + str(n) + "/masks/boundary_masks.npy"))
    return boundary_masks


def generate_random_boundary_masks_on_the_fly(n, number_of_random_replicates, random_missingness_percentages):

    mask_matrices = np.zeros((0,1,n,n))
    boundary_masks = load_boundary_masks(n)
    for idx in range(0, len(random_missingness_percentages)):
        missingness_percentage = random_missingness_percentages[idx]
        sampled_mask_indices = np.random.randint(0, boundary_masks.shape[0], number_of_random_replicates)
        sampled_boundary_masks = (boundary_masks[sampled_mask_indices,:,:]).reshape((number_of_random_replicates,1,n,n))
        #larger p means more ones, and more ones means more missing values (unobserved values)
        current_mask_matrices = np.random.binomial(n = 1, p = missingness_percentage,
                                                   size = (number_of_random_replicates, 1, n, n))
        current_mask_matrices = np.logical_and(sampled_boundary_masks, current_mask_matrices)
        mask_matrices = np.concatenate([mask_matrices, current_mask_matrices])
    return mask_matrices

def generate_random_masks_via_observed_numbers_on_the_fly(n, number_of_random_replicates, observed_numbers):
    
    mask_matrices = np.zeros((len(observed_numbers),number_of_random_replicates,n**2))
    for i,m in enumerate(observed_numbers):
        print("obs in random masks generation")
        print(m)
        for irep in range(number_of_random_replicates):
            #if there are replicates that is ok because range from 1 to 10 observed
            obs_indices = [int((n**2)*np.random.random(size = 1)) for i in range(0,m)]
            mask_matrices = mask_matrices.astype('float')
            mask_matrices[i,irep,obs_indices] = 1
    
    mask_matrices = mask_matrices.reshape((len(observed_numbers)*number_of_random_replicates,1,n,n))
    return mask_matrices




def generate_train_and_evaluation_brown_resnick_process(range_value, smooth_value, seed_values,
                                                        number_of_replicates,
                                                        number_of_evaluation_replicates, n):

    subprocess.run(["Rscript", "brown_resnick_data_generation.R", str(range_value),
                    str(smooth_value), str(number_of_replicates), str(seed_values[0])],
                    check = True, capture_output = True, text = False)
    train_images = np.load("temporary_brown_resnick_samples.npy")
    os.remove("temporary_brown_resnick_samples.npy")
    subprocess.run(["Rscript", "brown_resnick_data_generation.R", str(range_value),
                    str(smooth_value), str(number_of_evaluation_replicates), str(seed_values[1])],
                    check = True, capture_output = True, text = False)
    eval_images = np.load("temporary_brown_resnick_samples.npy")
    os.remove("temporary_brown_resnick_samples.npy")
    train_images = train_images.reshape((number_of_replicates,1,n,n))
    eval_images = eval_images.reshape((number_of_evaluation_replicates,1,n,n))
    return train_images, eval_images



    
class CustomSpatialImageMaskandParameterDataset(Dataset):

    def __init__(self, images, masks, parameters):
        self.images = images
        self.masks = masks
        self.parameters = parameters

    def __len__(self):
        return ((self.images).shape[0])
    
    def __getitem__(self, idx):
        image = self.images[idx,:,:,:]
        mask = self.masks[idx,:,:,:]
        parameter = self.parameters[idx,:]
        image_and_mask = np.concatenate([image, mask], axis = 0)
        return image_and_mask, parameter
    


def get_next_batch(image_mask_and_parameter_iterator, config):

    images_and_masks, parameters = (next(image_mask_and_parameter_iterator))
    images_and_masks= images_and_masks.to(config.device).float()
    parameters = parameters.to(config.device).float()
    return images_and_masks, parameters


def produce_percentages_via_uniform(number_of_percentages, boundary_start, boundary_end):

    uniform_generator = scipy.stats.uniform()
    percentages = ((boundary_end - boundary_start)*uniform_generator.rvs(number_of_percentages)) + boundary_start
    percentages = np.round(percentages,2)
    return percentages


def produce_parameters_via_lhs(number_of_parameters, range_boundary_start, range_boundary_end,
                               smooth_boundary_start, smooth_boundary_end):

    lhs_sampler = scipy.stats.qmc.LatinHypercube(d = 2)
    parameter_matrix = lhs_sampler.random(n = number_of_parameters)
    parameter_matrix[:,0] = (range_boundary_end-range_boundary_start)*parameter_matrix[:,0] + range_boundary_start
    parameter_matrix[:,1] = (smooth_boundary_end-smooth_boundary_start)*parameter_matrix[:,1] + smooth_boundary_start
    parameter_matrix = np.round(parameter_matrix, decimals = 2)
    return parameter_matrix

def produce_parameters_via_lhs_for_evaluation(number_of_parameters, range_boundary_start, range_boundary_end,
                               smooth_boundary_start, smooth_boundary_end):

    parameters = produce_parameters_via_lhs(number_of_parameters, range_boundary_start, range_boundary_end,
                               smooth_boundary_start, smooth_boundary_end)
    parameters = np.round(parameters, decimals = 2)
    range_values = (parameters[:,0]).tolist()
    smooth_values = (parameters[:,1]).tolist()
    return range_values, smooth_values


def visualize_image(image, parameter, n, figname):

    fig, ax = plt.subplots()
    ax.imshow(image.reshape((n,n)), vmin = -2, vmax = 6)
    ax.set_title(str(parameter[0]) + " " + str(parameter[1]))
    plt.savefig(figname)

def visualize_mask(mask, n, figname):

    fig, ax = plt.subplots()
    ax.imshow(mask.reshape((n,n)))
    plt.savefig(figname)


#seeds values list is a list of lists of tuples of length equal to number of missing percentages
def get_training_and_evaluation_data_per_percentages_and_parameters(number_of_random_replicates,
                                                                    random_missingness_percentages, 
                                                                    number_of_evaluation_random_replicates,
                                                                    number_of_masks_per_image,
                                                                    number_of_evaluation_masks_per_image,
                                                                    batch_size, eval_batch_size,
                                                                    seed_values_list, number_of_parameters,
                                                                    number_of_evaluation_parameters, range_boundary_start,
                                                                    range_boundary_end, smooth_boundary_start, smooth_boundary_end):
    
    n = 20
    cell_size = .1
    train_images = np.zeros((0,1,n,n))
    eval_images = np.zeros((0,1,n,n))
    train_parameters = np.zeros((0,2))
    eval_parameters = np.zeros((0,2))
    image_file_name = "temporary_images"
    for i, p in enumerate(random_missingness_percentages):
        seed_values = seed_values_list[i]
        train_params = produce_parameters_via_lhs(number_of_parameters,range_boundary_start, range_boundary_end,
                                                      smooth_boundary_start, smooth_boundary_end)
        param_folder = "data/one_tenth/" + str(n) + "_by_" + str(n) + "/parameters"
        np.save((param_folder + "/temporary_parameters.npy"), train_params)
        parameter_file_name = "temporary_parameters.npy"
        timages = generate_brown_resnick_process_multiple_parameters(cell_size, number_of_random_replicates, n, image_file_name,
                                                           parameter_file_name, number_of_parameters)
        train_images = np.concatenate([train_images, timages], axis = 0)
        os.remove((param_folder + "/temporary_parameters.npy"))
        train_parameters = np.concatenate([train_parameters, np.repeat(train_params, repeats = number_of_random_replicates, axis = 0)], axis = 0)
        eval_params = produce_parameters_via_lhs(number_of_evaluation_parameters,range_boundary_start, range_boundary_end,
                                                      smooth_boundary_start, smooth_boundary_end)
        param_folder = "data/one_tenth/" + str(n) + "_by_" + str(n) + "/parameters"
        parameter_file_name = "temporary_parameters.npy"
        np.save((param_folder + "/" + parameter_file_name), eval_params)
        eimages = generate_brown_resnick_process_multiple_parameters(cell_size, number_of_evaluation_random_replicates, n, image_file_name,
                                                           parameter_file_name, number_of_evaluation_parameters)
        eval_images = np.concatenate([eval_images, eimages], axis = 0)
        eval_parameters = np.concatenate([eval_parameters, np.repeat(eval_params, repeats = number_of_evaluation_random_replicates, axis = 0)], axis = 0)
        os.remove((param_folder + "/" + parameter_file_name))
        

    train_images = np.tile(train_images, (number_of_masks_per_image,1,1,1))
    eval_images = np.tile(eval_images, (number_of_evaluation_masks_per_image,1,1,1))
    train_parameters = np.tile(train_parameters, (number_of_masks_per_image,1))
    eval_parameters = np.tile(eval_parameters, (number_of_evaluation_masks_per_image,1))
    train_images = np.log(train_images)
    eval_images = np.log(eval_images)
    train_masks = generate_random_boundary_masks_on_the_fly(n, train_images.shape[0], random_missingness_percentages)
    eval_masks = generate_random_boundary_masks_on_the_fly(n, eval_images.shape[0], random_missingness_percentages)
    train_dataset = CustomSpatialImageMaskandParameterDataset(train_images, train_masks, train_parameters)
    eval_dataset = CustomSpatialImageMaskandParameterDataset(eval_images, eval_masks, eval_parameters)
    train_dataloader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
    eval_dataloader = DataLoader(eval_dataset, batch_size = eval_batch_size, shuffle = True)
    return train_dataloader, eval_dataloader


def get_training_and_evaluation_data(number_of_percentages, range_boundary_start, range_boundary_end,
                                    smooth_boundary_start, smooth_boundary_end, number_of_random_replicates, 
                                    number_of_evaluation_random_replicates, number_of_masks_per_image,
                                    number_of_evaluation_masks_per_image, number_of_parameters,
                                    number_of_evaluation_parameters, batch_size, eval_batch_size,
                                    seed_values_list, percentage_start, percentage_end):
    
    if(percentage_start != percentage_end):
        random_missingness_percentages = produce_percentages_via_uniform(number_of_percentages, percentage_start, percentage_end)
    else:
        random_missingness_percentages = [percentage_start]

    train_dataloader, eval_dataloader = get_training_and_evaluation_data_per_percentages_and_parameters(number_of_random_replicates,
                                                                                                        random_missingness_percentages, 
                                                                                                        number_of_evaluation_random_replicates,
                                                                                                        number_of_masks_per_image,
                                                                                                        number_of_evaluation_masks_per_image,
                                                                                                        batch_size, eval_batch_size,
                                                                                                        seed_values_list, number_of_parameters,
                                                                                                        number_of_evaluation_parameters,
                                                                                                        range_boundary_start,
                                                                                                        range_boundary_end, smooth_boundary_start,
                                                                                                        smooth_boundary_end)
    return train_dataloader, eval_dataloader

def pad_masks(masks, padded_n, n):

    pad_size = int((padded_n-n)/2)
    padded_masks = np.pad(masks, ((0,0),(0,0),(pad_size,pad_size),(pad_size,pad_size)))
    return padded_masks


def get_training_and_evaluation_data_per_percentages_and_parameters_with_padding(number_of_random_replicates,
                                                                    random_missingness_percentages, 
                                                                    number_of_evaluation_random_replicates,
                                                                    number_of_masks_per_image,
                                                                    number_of_evaluation_masks_per_image,
                                                                    batch_size, eval_batch_size,
                                                                    number_of_parameters,
                                                                    number_of_evaluation_parameters, range_boundary_start,
                                                                    range_boundary_end, smooth_boundary_start, smooth_boundary_end):
   
    n = 20
    padded_n = 24
    cell_size = .1
    train_images = np.zeros((0,1,padded_n,padded_n))
    eval_images = np.zeros((0,1,padded_n,padded_n))
    train_parameters = np.zeros((0,2))
    eval_parameters = np.zeros((0,2))
    image_file_name = "temporary_images"
    for i, p in enumerate(random_missingness_percentages):
        train_params = produce_parameters_via_lhs(number_of_parameters,range_boundary_start, range_boundary_end,
                                                      smooth_boundary_start, smooth_boundary_end)
        param_folder = "data/one_tenth/" + str(padded_n) + "_by_" + str(padded_n) + "/parameters"
        np.save((param_folder + "/temporary_parameters.npy"), train_params)
        parameter_file_name = "temporary_parameters.npy"
        timages = generate_brown_resnick_process_multiple_parameters(cell_size, number_of_random_replicates, padded_n, image_file_name,
                                                           parameter_file_name, number_of_parameters)
        train_images = np.concatenate([train_images, timages], axis = 0)
        os.remove((param_folder + "/temporary_parameters.npy"))
        train_parameters = np.concatenate([train_parameters, np.repeat(train_params, repeats = number_of_random_replicates, axis = 0)], axis = 0)
        eval_params = produce_parameters_via_lhs(number_of_evaluation_parameters,range_boundary_start, range_boundary_end,
                                                      smooth_boundary_start, smooth_boundary_end)
        param_folder = "data/one_tenth/" + str(padded_n) + "_by_" + str(padded_n) + "/parameters"
        parameter_file_name = "temporary_parameters.npy"
        np.save((param_folder + "/" + parameter_file_name), eval_params)
        eimages = generate_brown_resnick_process_multiple_parameters(cell_size, number_of_evaluation_random_replicates, padded_n, image_file_name,
                                                           parameter_file_name, number_of_evaluation_parameters)
        eval_images = np.concatenate([eval_images, eimages], axis = 0)
        eval_parameters = np.concatenate([eval_parameters, np.repeat(eval_params, repeats = number_of_evaluation_random_replicates, axis = 0)], axis = 0)
        os.remove((param_folder + "/" + parameter_file_name))
        

    train_images = np.tile(train_images, (number_of_masks_per_image,1,1,1))
    eval_images = np.tile(eval_images, (number_of_evaluation_masks_per_image,1,1,1))
    train_parameters = np.tile(train_parameters, (number_of_masks_per_image,1))
    eval_parameters = np.tile(eval_parameters, (number_of_evaluation_masks_per_image,1))
    train_images = np.log(train_images)
    eval_images = np.log(eval_images)
    train_masks = generate_random_boundary_masks_on_the_fly(n, train_images.shape[0], random_missingness_percentages)
    eval_masks = generate_random_boundary_masks_on_the_fly(n, eval_images.shape[0], random_missingness_percentages)
    visualize_mask(train_masks[0,0,:,:], n, "mask_0.png")
    visualize_mask(train_masks[10,0,:,:], n, "mask_10.png")
    visualize_mask(train_masks[20,0,:,:], n, "mask_20.png")
    train_masks = pad_masks(train_masks,padded_n,n)
    eval_masks = pad_masks(eval_masks,padded_n,n)
    train_dataset = CustomSpatialImageMaskandParameterDataset(train_images, train_masks, train_parameters)
    eval_dataset = CustomSpatialImageMaskandParameterDataset(eval_images, eval_masks, eval_parameters)
    train_dataloader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
    eval_dataloader = DataLoader(eval_dataset, batch_size = eval_batch_size, shuffle = True)
    return train_dataloader, eval_dataloader


def get_training_and_evaluation_data_with_padding(number_of_percentages, range_boundary_start, range_boundary_end,
                                    smooth_boundary_start, smooth_boundary_end, number_of_random_replicates, 
                                    number_of_evaluation_random_replicates, number_of_masks_per_image,
                                    number_of_evaluation_masks_per_image, number_of_parameters,
                                    number_of_evaluation_parameters, batch_size, eval_batch_size,
                                    percentage_start, percentage_end):
    
    if(percentage_start != percentage_end):
        random_missingness_percentages = produce_percentages_via_uniform(number_of_percentages, percentage_start, percentage_end)
    else:
        random_missingness_percentages = [percentage_start]

    train_dataloader, eval_dataloader = get_training_and_evaluation_data_per_percentages_and_parameters_with_padding(number_of_random_replicates,
                                                                                                        random_missingness_percentages, 
                                                                                                        number_of_evaluation_random_replicates,
                                                                                                        number_of_masks_per_image,
                                                                                                        number_of_evaluation_masks_per_image,
                                                                                                        batch_size, eval_batch_size,
                                                                                                        number_of_parameters,
                                                                                                        number_of_evaluation_parameters,
                                                                                                        range_boundary_start,
                                                                                                        range_boundary_end, smooth_boundary_start,
                                                                                                        smooth_boundary_end)
    return train_dataloader, eval_dataloader