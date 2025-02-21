import numpy as np
import subprocess
import os
import scipy
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


def generate_brown_resnick_process(range_value, smooth_value, n, cell_size, number_of_reps,
                                   image_file_name, number_of_masks):

    subprocess.run(["Rscript", "generate_images_with_boundaries.R", str(round(range_value, 2)),
                    str(round(smooth_value, 2)), str(n), str(cell_size),
                    str(number_of_reps), str(image_file_name)],
                    check = True, capture_output = True, text = False)
    images = np.load(image_file_name)
    os.remove(image_file_name)
    images = images.reshape((number_of_masks,number_of_reps,1,n,n))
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


def generate_brown_resnick_data_on_the_fly(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters,
                                           cell_size, number_of_masks):

    lhs_sampler = scipy.stats.qmc.LatinHypercube(d = 2)
    parameter_matrix = lhs_sampler.random(n = number_of_parameters)
    parameter_matrix[:,0] = range_scalar*parameter_matrix[:,0]
    parameter_matrix[:,1] = smooth_scalar*parameter_matrix[:,1]
    images = np.zeros((0,number_of_masks,number_of_reps,n,n))
    nparam = parameter_matrix.shape[0]

    for i in range(0, nparam):
        print(i)
        range_value = parameter_matrix[i,0]
        smooth_value = parameter_matrix[i,1]
        image_file_name = "temporary_br_images.npy"
        current_images = generate_brown_resnick_process(range_value, smooth_value, n, cell_size,
                                                        number_of_reps, image_file_name, number_of_masks)
        print(current_images.shape)
        images = np.concatenate([images, current_images.reshape((1,number_of_masks,number_of_reps,n,n))], axis = 0)

    return images, parameter_matrix


class CustomSpatialImageParameterandMaskDataset(Dataset):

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
        return image, mask, parameter
    
class CustomSpatialImageMaskParameterandClassDataset(Dataset):

    def __init__(self, images, masks, parameters, classes):
        self.images = images
        self.masks = masks
        self.parameters = parameters
        self.classes = classes

    def __len__(self):
        return ((self.images).shape[0])
    
    def __getitem__(self, idx):
        image = self.images[idx,:,:,:]
        mask = self.masks[idx,:,:,:]
        parameter = self.parameters[idx,:]
        class_label = self.classes[idx]
        return image, mask, parameter, class_label
    
def resize_images_masks_parameters(images, masks, parameters, n):

    number_of_parameters = images.shape[0]
    number_of_masks = images.shape[1]
    number_of_reps = images.shape[2]
    print("masks")
    print(masks.shape)
    parameters = np.tile(parameters.reshape(number_of_parameters,1,1,2), reps = (1,number_of_masks,number_of_reps,1))
    masks = np.tile(masks.reshape((1,number_of_masks,1,n,n)), reps = (number_of_parameters,1,number_of_reps,1,1))
    print("masks")
    print(masks.shape)
    return masks,parameters

def permute_parameters(parameters, permutations, number_of_parameters, number_of_masks, number_of_reps):

    permutations = np.subtract(permutations.reshape((number_of_parameters,number_of_masks,number_of_reps)),
                               np.ones((number_of_parameters,number_of_masks,number_of_reps)))
    #parameter shape = (parameter numbner, mask number, rep number, parameter dim)
    print("parameter shape")
    print(parameters.shape)
    parameter_dim = parameters.shape[3]
    permuted_parameters = np.zeros((number_of_parameters,number_of_masks,number_of_reps,parameter_dim))
    for j in range(number_of_masks):
        for k in range(number_of_reps):
            current_permutation = (permutations[:,j,k]).tolist()
            for i in range(number_of_parameters):
                print(current_permutation[i])
                print("p shape")
                print(parameters[:,j,k,:].shape)
                permuted_parameters[i,j,k,:] = parameters[int(current_permutation[i]),j,k,:]
    print("permuted parameter")
    print(permuted_parameters.shape)
    return permuted_parameters

def resize_permute_and_label(images, masks, parameters, n, permutations):

    number_of_parameters = images.shape[0]
    number_of_masks = images.shape[1]
    number_of_reps = images.shape[2]
    masks, parameters = resize_images_masks_parameters(images, masks, parameters, n)
    permuted_parameters = permute_parameters(parameters, permutations, number_of_parameters, number_of_masks, number_of_reps)
    print("masks")
    print(masks.shape)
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
    classes = np.concatenate([true_classes, false_classes], axis = 0)
    return images, parameters, masks, classes
    



    
def get_training_and_evaluation_data(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters, cell_size,
                                     number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters,
                                     batch_size, eval_batch_size):

    masks_file = "data/one_tenth/15_by_15/masks/boundary_masks.npy"
    print("a")
    train_images, train_parameters = generate_brown_resnick_data_on_the_fly(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters,
                                                          cell_size, number_of_masks)
    print("b")
    eval_images, eval_parameters = generate_brown_resnick_data_on_the_fly(range_scalar, smooth_scalar, number_of_evaluation_reps,
                                                         n, number_of_evaluation_parameters,
                                                         cell_size, number_of_masks)
    train_permutations = generate_permutations(number_of_reps, number_of_masks, number_of_parameters)
    eval_permutations = generate_permutations(number_of_evaluation_reps, number_of_masks, number_of_evaluation_parameters)
    masks = np.load(masks_file)
    train_images, train_parameters, train_masks, train_classes = resize_permute_and_label(train_images, masks, train_parameters, n, train_permutations)
    eval_images, eval_parameters, eval_masks, eval_classes = resize_permute_and_label(eval_images, masks, eval_parameters, n, eval_permutations)
    train_dataset = CustomSpatialImageMaskParameterandClassDataset(train_images, train_masks, train_parameters, train_classes)
    eval_dataset = CustomSpatialImageMaskParameterandClassDataset(eval_images, eval_masks, eval_parameters, eval_classes)
    train_dataloader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
    eval_dataloader = DataLoader(eval_dataset, batch_size = eval_batch_size, shuffle = True)
    return train_dataloader, eval_dataloader

def visualize_data(train_dataloader):

    train_iter = iter(train_dataloader)
    image, mask, parameter, label = next(train_iter)
    fig, ax = plt.subplots()
    ax.imshow(image[0,:,:].reshape((n,n)))
    plt.show()