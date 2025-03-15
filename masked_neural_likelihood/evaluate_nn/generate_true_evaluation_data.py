import numpy as np
import subprocess
import os

def generate_brown_resnick_process(n, cell_size, number_of_reps,
                                   image_file_name, number_of_masks, parameter_dim,
                                   number_of_parameters, mask_file_name):
    
    subprocess.run(["Rscript", "generate_images_with_boundaries.R", str(n), str(cell_size),
                    str(number_of_reps), str(image_file_name), str(number_of_masks), str(parameter_dim),
                    str(number_of_parameters), str(mask_file_name)],
                    check = True, capture_output = True, text = False)
    images = np.zeros((0,number_of_masks,number_of_reps,1,n,n))
    masks = np.zeros((0,number_of_masks,number_of_reps,1,n,n))
    for parameter_index in range(number_of_parameters):
        print(parameter_index)
        current_image_file =("data/one_tenth/" +str(n) + "_by_" + str(n) + "/images/" + image_file_name + "_"
                                  + str(parameter_index+1) + ".npy")
        current_images = np.load(current_image_file)
        current_images = current_images.reshape((1,number_of_masks,number_of_reps,1,n,n))
        current_mask_file = ("data/one_tenth/" + str(n) + "_by_" + str(n) + "/masks/" + mask_file_name + "_"
                                  + str(parameter_index+1) + ".npy")
        current_masks = np.load(current_mask_file)
        os.remove(current_image_file)
        os.remove(current_mask_file)
        images = np.concatenate([images, current_images], axis = 0)
        masks = np.concatenate([masks, current_masks.reshape((1,number_of_masks,number_of_reps,1,n,n))], axis = 0)
    return images, masks

def generate_brown_resnick_process_without_masks(n, cell_size, number_of_reps, number_of_parameters,
                                                 parameter_file):
    
    subprocess.run(["Rscript", "generate_images_without_boundaries.R", str(n), str(cell_size),
                    str(number_of_reps), str(parameter_file)],
                    check = True, capture_output = True, text = False)
    images = np.zeros((0,number_of_reps,1,n,n))
    for parameter_index in range(number_of_parameters):
        current_image_file =("data/one_tenth/" +str(n) + "_by_" + str(n) + "/images/eval_images_"
                                  + str(parameter_index+1) + ".npy")
        current_images = np.load(current_image_file)
        current_images = current_images.reshape((1,number_of_reps,1,n,n))
        os.remove(current_image_file)
        images = np.concatenate([images, current_images], axis = 0)
    return images

def generate_evaluation_parameters(range_grid_size, smooth_grid_size, increment):

    range_values = np.array([round(i*increment,2) for i in range(1,(range_grid_size+1))])
    smooth_values = np.array([round(i*increment,2) for i in range(1,(smooth_grid_size+1))])
    if(smooth_values[-1] ==2):
        smooth_values[-1] = 1.99
    grid_values = np.meshgrid(range_values,smooth_values)
    range_values = (grid_values[0]).reshape((range_grid_size*smooth_grid_size,1))
    smooth_values = (grid_values[1]).reshape((range_grid_size*smooth_grid_size,1))
    parameter_matrix = np.concatenate([range_values,smooth_values], axis = 1)
    return parameter_matrix

def generate_evaluation_data(n, cell_size, number_of_masks, number_of_reps,
                             range_grid_size, smooth_grid_size, increment, parameter_dim):
    

    mask_file_name = "eval_masks"
    image_file_name = "eval_images"
    parameters_file = "eval_parameters"
    number_of_parameters = range_grid_size*smooth_grid_size
    parameters_matrix = generate_evaluation_parameters(range_grid_size, smooth_grid_size, increment)
    np.save(("data/one_tenth/" + str(n) + "_by_" + str(n) + "/parameters/" + parameters_file), parameters_matrix)
    images, masks = generate_brown_resnick_process(n, cell_size, number_of_reps,
                                   image_file_name, number_of_masks, parameter_dim,
                                   number_of_parameters, mask_file_name)
    return images, masks, parameters_matrix

def generate_full_evaluation_data_without_masks(n, cell_size, number_of_reps, range_grid_size,
                                                smooth_grid_size, increment, parameters_file):

    parameters = generate_evaluation_parameters(range_grid_size, smooth_grid_size, increment)
    np.save(("data/one_tenth/" + str(n) + "_by_" + str(n) + "/parameters/" + parameters_file), parameters)
    number_of_parameters = range_grid_size*smooth_grid_size
    images = generate_brown_resnick_process_without_masks(n, cell_size, number_of_reps, number_of_parameters, parameters_file)
    return images, parameters


def generate_full_evaluation_data_without_masks_with_variables():
    n = 20
    cell_size = .1
    number_of_reps = 10
    range_grid_size = 10
    smooth_grid_size = 10
    increment = .2
    parameters_file = "eval_parameters_range_2_smooth_2_.2_increment_nrep_" + str(number_of_reps) + ".npy"
    imparam = generate_full_evaluation_data_without_masks(n, cell_size, number_of_reps, range_grid_size,
                                                smooth_grid_size, increment, parameters_file)
    images = imparam[0]
    np.save("data/one_tenth/" + str(n) + "_by_" + str(n) + "/images/eval_full_images_range_2_smooth_2_.2_increment.npy", images)

def generate_multi_full_evaluation_data_without_masks(n, cell_size, number_of_reps, range_grid_size,
                                                      smooth_grid_size, increment, parameters_file,
                                                      number_of_masks):
    parameters = generate_evaluation_parameters(range_grid_size, smooth_grid_size, increment)
    np.save(("data/one_tenth/" +str(n) + "_by_" + str(n) + "/parameters/" + parameters_file + ".npy"), parameters)
    number_of_parameters = range_grid_size*smooth_grid_size
    images = generate_brown_resnick_process_without_masks(n, cell_size, number_of_reps*number_of_masks, number_of_parameters)
    images = images.reshape((number_of_parameters,number_of_masks,number_of_reps,1,n,n))
    return images, parameters

def generate_multi_full_evaluation_data_without_masks_with_variables():
    
    n = 20
    cell_size = .1
    number_of_reps = 31*12
    number_of_masks = 10
    range_grid_size = 10
    smooth_grid_size = 10
    increment = .2
    parameters_file = "eval_parameters_range_2_smooth_2_.2_increment"
    imageparam = generate_multi_full_evaluation_data_without_masks(n, cell_size, number_of_reps, range_grid_size,
                                                    smooth_grid_size, increment, parameters_file,
                                                    number_of_masks)
    images = imageparam[0]
    np.save(("data/one_tenth/" + str(n) + "_by_" + str(n) + "/images/eval_full_images_range_2_smooth_2_.2_increment_nmask_" + str(number_of_masks) + "_nrep_" + str(number_of_reps) + ".npy"),
            images)
    


    
