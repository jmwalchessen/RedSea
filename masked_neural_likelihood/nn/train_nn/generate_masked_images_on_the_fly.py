import numpy as np
import subprocess
import os
import scipy
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from scipy.stats.qmc import LatinHypercube as LHS

def generate_brown_resnick_process_per_parameter(n, cell_size, number_of_reps, range_value, smooth_value, parameter_index,
                                                 image_file_name, number_of_masks):

    subprocess.run(["Rscript", "approximate_brown_resnick_data_generation_per_parameter.R", str(n), str(cell_size),
                    str(number_of_reps), str(image_file_name), str(number_of_masks), str(range_value), str(smooth),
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


def visualize_image(image, n):

    fig, ax = plt.subplots()
    ax.imshow(image.reshape((n,n)), vmin = -2, vmax = 6)
    plt.savefig("image.png")


def generate_exact_brown_resnick_process(n, cell_size, number_of_reps, number_of_parameters,
                                   image_file_name, number_of_masks, parameters_file):

    subprocess.run(["Rscript", "exact_brown_resnick_data_generation.R", str(n), str(cell_size),
                    str(number_of_reps), str(image_file_name), str(number_of_masks), str(parameters_file)],
                    check = True, capture_output = True, text = False)
    images = np.zeros((0,number_of_masks,number_of_reps,1,n,n))
    for parameter_index in range(number_of_parameters):
        print(parameter_index)
        current_image_file =("data/one_tenth/" + str(n) + "_by_" + str(n) + "/images/" + image_file_name + "_"
                                  + str(parameter_index+1) + ".npy")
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


def generate_brown_resnick_data_on_the_fly(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters,
                                           cell_size, number_of_masks, parameters_npfile):

    lhs_sampler = scipy.stats.qmc.LatinHypercube(d = 2)
    parameter_matrix1 = lhs_sampler.random(n = int(number_of_parameters/4))
    parameter_matrix1[:,0] = range_scalar*parameter_matrix1[:,0]
    parameter_matrix2 = lhs_sampler.random(n = int(3*number_of_parameters/4))
    parameter_matrix2[:,0] = range_scalar*parameter_matrix2[:,0]
    parameter_matrix2[:,1] = parameter_matrix2[:,1]  + np.ones((int(3*number_of_parameters/4)))
    parameter_matrix = np.concatenate([parameter_matrix1,parameter_matrix2], axis = 0)
    np.save(parameters_npfile, parameter_matrix)
    images = np.zeros((0,number_of_masks,number_of_reps,n,n))
    image_file_name = "temporary_br_images"
    images = generate_brown_resnick_process(n, cell_size, number_of_reps, number_of_parameters, image_file_name,
                                            number_of_masks, parameters_npfile)
    return images, parameter_matrix

def generate_masks_on_the_fly(number_of_masks, number_of_reps, number_of_parameters, n):

    sampled_masks = np.zeros((0,number_of_masks,number_of_reps,1,n,n))
    boundary_masks = np.load("data/one_tenth/" + str(n) + "_by_"+ str(n) + "/masks/boundary_masks.npy")
    tnmasks = boundary_masks.shape[0]
    for iparam in range(number_of_parameters):
        sampled_indices = np.random.randint(0, tnmasks, number_of_masks)
        current_sample = np.tile((boundary_masks[sampled_indices,:,:]).reshape((1,number_of_masks,1,1,n,n)), (1,1,number_of_reps,1,1,1))
        sampled_masks = np.concatenate([sampled_masks, current_sample], axis = 0)
    return sampled_masks


def generate_rebalanced_masks_on_the_fly(number_of_masks, number_of_reps, number_of_parameters, n):

    sampled_masks = np.zeros((0,number_of_masks,number_of_reps,1,n,n))
    boundary_masks = np.load("data/one_tenth/" + str(n) + "_by_" + str(n) + "/masks/rebalanced_boundary_masks_2000_less_than_200_2000_ow.npy")
    tnmasks = boundary_masks.shape[0]
    for iparam in range(number_of_parameters):
        sampled_indices = np.random.randint(0, tnmasks, number_of_masks)
        current_sample = np.tile((boundary_masks[sampled_indices,:,:]).reshape((1,number_of_masks,1,1,n,n)), (1,1,number_of_reps,1,1,1))
        sampled_masks = np.concatenate([sampled_masks, current_sample], axis = 0)
    return sampled_masks


def generate_rebalanced_and_sparse_masks_on_the_fly(number_of_masks, number_of_reps, number_of_parameters, n, p):

    sampled_masks = np.zeros((0,number_of_masks,number_of_reps,1,n,n))
    boundary_masks = np.load("data/one_tenth/" + str(n) + "_by_" + str(n) + "/masks/rebalanced_boundary_masks_2000_less_than_200_2000_ow.npy")
    tnmasks = boundary_masks.shape[0]
    for iparam in range(number_of_parameters):
        sampled_indices = np.random.randint(0, tnmasks, number_of_masks)
        current_sample = np.tile((boundary_masks[sampled_indices,:,:]).reshape((1,number_of_masks,1,1,n,n)), (1,1,number_of_reps,1,1,1))
        current_mask_matrices = (np.random.binomial(n = 1, p = p,
                                                   size = (number_of_masks*number_of_reps, 1, n, n))).reshape((1,number_of_masks,number_of_reps,1,n,n))
        sampled_masks = np.logical_and(current_mask_matrices,sampled_masks)
        sampled_masks = np.concatenate([sampled_masks, current_sample], axis = 0)

    return sampled_masks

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
        class_label = self.classes[idx,:]
        return image, mask, parameter, class_label
    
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

def generate_parameters_in_python(range_scalar, smooth_scalar, number_of_parameters,
                                  parameters_file, parameter_dim):

    
    LHS(d = parameter_dim)
    parameters = LHS.random(n = number_of_parameters)
    parameters[:,0] = range_scalar*parameters[:,0]
    parameters[:,1] = smooth_scalar*parameters[:,1]
    np.save(parameters_file, parameters)
    return parameters

def generate_rebalanced_parameters_in_python(range_scalar, smooth_scalar, number_of_parameters, parameters_file, parameter_dim):

    LHS(d = parameter_dim)
    parameters1 = LHS.random(n = int(number_of_parameters/3))
    parameters1[:,0] = range_scalar*parameters1[:,0]
    parameters2 = LHS.random(n = int(2*number_of_parameters/3))
    parameters2[:,0] = range_scalar*parameters2[:,0]
    parameters2[:,1] = parameters2[:,1] + np.ones((int(2*number_of_parameters/3)))
    parameters = np.concatenate([parameters1,parameters2], axis = 0)
    np.save(parameters_file, parameters)
    return parameters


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
    images[inf_tf_array] = -50
    images[nan_tf_array] = -50
    return images

def rotate_images_and_masks(images, masks, n):

    for i in range(images.shape[0]):
        if((i % 5) == 0):
            images[i,:,:,:] = (np.rot90(images[i,:,:,:].reshape((n,n)), k = 1, axes = (0,1))).reshape((1,n,n))
            masks[i,:,:,:] = (np.rot90(masks[i,:,:,:].reshape((n,n)), k = 1, axes = (0,1))).reshape((1,n,n))
        elif((i % 5) == 1):
            images[i,:,:,:] = (np.rot90(images[i,:,:,:].reshape((n,n)), k = 1, axes = (1,0))).reshape((1,n,n))
            masks[i,:,:,:] = (np.rot90(masks[i,:,:,:].reshape((n,n)), k = 1, axes = (1,0))).reshape((1,n,n))
        elif((i % 5) == 2):
            images[i,:,:,:] = (np.rot90(images[i,:,:,:].reshape((n,n)), k = 2, axes = (0,1))).reshape((1,n,n))
            masks[i,:,:,:] = (np.rot90(masks[i,:,:,:].reshape((n,n)), k = 2, axes = (0,1))).reshape((1,n,n))
        elif((i % 5) == 3):
            images[i,:,:,:] = (np.rot90(images[i,:,:,:].reshape((n,n)), k = 2, axes = (1,0))).reshape((1,n,n))
            masks[i,:,:,:] = (np.rot90(masks[i,:,:,:].reshape((n,n)), k = 2, axes = (1,0))).reshape((1,n,n))
        else:
            images[i,:,:,:] = images[i,:,:,:]
            masks[i,:,:,:] = masks[i,:,:,:]

    return images, masks

def visualize_mask(mask, n):

    fig, ax = plt.subplots()
    ax.imshow(mask.reshape((n,n)))
    plt.savefig("mask.png")

def visualize_masked_image(mask,image, irep, figname):

    fig, ax = plt.subplots()
    print(image)
    ax.imshow(image, alpha = mask, vmin = -2, vmax = 6)
    plt.savefig(figname + str(irep) + ".png")
    plt.clf()

def visualize_masked_images(masks,images, fig):

    n = masks.shape[2]
    for irep in range(masks.shape[0]):
        visualize_masked_image(masks[irep,:,:].reshape((n,n)),images[irep,:,:].reshape((n,n)), irep, fig)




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
def produce_psi_field(possible_ranges, possible_smooths, image, mask, parameter_classifier):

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


def visualize_nl_field(log_nl_field, figname, param):

    fig, ax = plt.subplots()
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, 2, 40)
    X, Y = np.meshgrid(x, y)
    Z = log_nl_field
    if((np.amax(Z)-np.amin(Z))>5):
        ax.contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 500)
        ax.set_title((str(float(param[0])) + " " + str(float(param[1]))))
        plt.savefig(figname)

def evaluate_nl_surface_with_eval_data(eval_batch, state, n):

    batch_images = (eval_batch[0].float()).numpy()
    batch_masks = (eval_batch[1].float()).numpy()
    batch_params = (eval_batch[2]).float().numpy()
    batch_labels = (eval_batch[3]).numpy()
    classifier = state['classifier']
    possible_ranges = [round(i*.05,2) for i in range(1,41)]
    possible_smooths = [round(i*.05,2) for i in range(1,41)]
    if(int(batch_labels[0,0]) == 0):
        psi_field = produce_psi_field(possible_ranges, possible_smooths, batch_images[0:1,:,:,:], batch_masks[0:1,:,:,:],
                                  classifier)
        log_psi_field = np.log(psi_field)
        visualize_image(batch_images[0,:,:,:], n)
        visualize_mask(batch_masks[0,:,:,:], n)
        visualize_nl_field(log_psi_field, "nl_field.png", batch_params[0,:])




def get_training_and_evaluation_data(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters, cell_size,
                                     number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters,
                                     batch_size, eval_batch_size):

    matrix_type = str(n) + "_by_" + str(n)
    masks_file = "data/one_tenth/" + matrix_type + "/masks/boundary_masks.npy"
    parameters_npfile = "data/one_tenth/" + matrix_type + "/parameters/temporary_parameters.npy"
    train_images, train_parameters = generate_brown_resnick_data_on_the_fly(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters,
                                                          cell_size, number_of_masks, parameters_npfile)
    eval_images, eval_parameters = generate_brown_resnick_data_on_the_fly(range_scalar, smooth_scalar, number_of_evaluation_reps,
                                                         n, number_of_evaluation_parameters,
                                                         cell_size, number_of_masks, parameters_npfile)
    train_masks = generate_rebalanced_masks_on_the_fly(number_of_masks, number_of_reps, number_of_parameters, n)
    eval_masks = generate_rebalanced_masks_on_the_fly(number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters, n)
    train_permutations = generate_permutations(number_of_reps, number_of_masks, number_of_parameters)
    eval_permutations = generate_permutations(number_of_evaluation_reps, number_of_masks, number_of_evaluation_parameters)
    train_images, train_parameters, train_masks, train_classes = resize_permute_and_label(train_images, train_masks, train_parameters, n, train_permutations)
    eval_images, eval_parameters, eval_masks, eval_classes = resize_permute_and_label(eval_images, eval_masks, eval_parameters, n, eval_permutations)
    train_images = process_images(train_images, train_masks)
    eval_images = process_images(eval_images, eval_masks)
    indices = np.random.randint(0,400,20)
    visualize_masked_images(train_masks[indices,:,:],train_images[indices,:,:], "imagemask")
    rotation_list = rotate_images_and_masks(train_images, train_masks, n)
    train_images = rotation_list[0]
    train_masks = rotation_list[1]
    rotation_list = rotate_images_and_masks(eval_images, eval_masks, n)
    eval_images = rotation_list[0]
    eval_masks = rotation_list[1]
    visualize_masked_images(train_masks[indices,:,:],train_images[indices,:,:], "rotateimagemask")
    train_dataset = CustomSpatialImageMaskParameterandClassDataset(train_images, train_masks, train_parameters, train_classes)
    eval_dataset = CustomSpatialImageMaskParameterandClassDataset(eval_images, eval_masks, eval_parameters, eval_classes)
    train_dataloader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
    eval_dataloader = DataLoader(eval_dataset, batch_size = eval_batch_size, shuffle = True)
    return train_dataloader, eval_dataloader


def get_sparse_training_and_evaluation_data(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters, cell_size,
                                     number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters,
                                     batch_size, eval_batch_size, p):
    
    matrix_type = str(n) + "_by_" + str(n)
    masks_file = "data/one_tenth/" + matrix_type + "/masks/boundary_masks.npy"
    parameters_npfile = "data/one_tenth/" + matrix_type + "/parameters/temporary_parameters.npy"
    train_images, train_parameters = generate_brown_resnick_data_on_the_fly(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters,
                                                          cell_size, number_of_masks, parameters_npfile)
    eval_images, eval_parameters = generate_brown_resnick_data_on_the_fly(range_scalar, smooth_scalar, number_of_evaluation_reps,
                                                         n, number_of_evaluation_parameters,
                                                         cell_size, number_of_masks, parameters_npfile)
    train_masks = generate_rebalanced_and_sparse_masks_on_the_fly(number_of_masks, number_of_reps, number_of_parameters, n, p)
    eval_masks = generate_rebalanced_and_sparse_masks_on_the_fly(number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters, n, p)
    train_permutations = generate_permutations(number_of_reps, number_of_masks, number_of_parameters)
    eval_permutations = generate_permutations(number_of_evaluation_reps, number_of_masks, number_of_evaluation_parameters)
    train_images, train_parameters, train_masks, train_classes = resize_permute_and_label(train_images, train_masks, train_parameters, n, train_permutations)
    eval_images, eval_parameters, eval_masks, eval_classes = resize_permute_and_label(eval_images, eval_masks, eval_parameters, n, eval_permutations)
    train_images = process_images(train_images, train_masks)
    eval_images = process_images(eval_images, eval_masks)
    indices = np.random.randint(0,400,20)
    visualize_masked_images(train_masks[indices,:,:],train_images[indices,:,:], "imagemask")
    rotation_list = rotate_images_and_masks(train_images, train_masks, n)
    train_images = rotation_list[0]
    train_masks = rotation_list[1]
    rotation_list = rotate_images_and_masks(eval_images, eval_masks, n)
    eval_images = rotation_list[0]
    eval_masks = rotation_list[1]
    visualize_masked_images(train_masks[indices,:,:],train_images[indices,:,:], "rotateimagemask")
    train_dataset = CustomSpatialImageMaskParameterandClassDataset(train_images, train_masks, train_parameters, train_classes)
    eval_dataset = CustomSpatialImageMaskParameterandClassDataset(eval_images, eval_masks, eval_parameters, eval_classes)
    train_dataloader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
    eval_dataloader = DataLoader(eval_dataset, batch_size = eval_batch_size, shuffle = True)
    return train_dataloader, eval_dataloader