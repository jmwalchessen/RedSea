library(SpatialExtremes)
library(jsonlite)
library(lhs)
library(parallel)
library(reticulate)

nn <- 15
cell_size <- .1
n.beginning <- .1
n.end <- 1.5
x <- y <- seq(n.beginning, n.end, length = nn)
window_coordinates <- expand.grid(x,y)
cov.type <- "brown"
number_of_reps <- 50
version <- "model1"

number_of_parameters <- 3000
local_folder <- "data/one_tenth/15_by_15"
parameters_file_name <- "data/one_tenth/15_by_15/parameters/true_parameters_range_0_6_smooth_0_2.npy"
false_parameters_file_name <- "data/one_tenth/15_by_15/parameters/false_parameter_indices_3000_nrep_50_masks_3451.npy"
masks_file <- "data/one_tenth/15_by_15/masks/boundary_masks.npy"
number_of_masks <- 3451
np <- import("numpy")

parameters <- np$load(parameters_file_name)
masks <- np$load(masks_file)
image_name <- paste(paste(as.character(nn), "by", sep = "_"), as.character(nn), sep = "_")
false_indices_matrix <- np$load(false_parameters_file_name)

produce_square_window_coordinates <- function(n, cell_size)
{
    window_longs <- seq(.1,(n*cell_size), cell_size)
    window_lats <- seq(.1, (n*cell_size), cell_size)
    window_matrix <- array(NA, dim = c(n,n,2))
    for(i in 1:n)
    {
        for(j in 1:n)
        {
            window_matrix[i,j,1] <- window_longs[j]
            window_matrix[i,j,2] <- window_lats[i]
        }
    }
    return(window_matrix)
}

produce_spatial_coordinates_from_mask <- function(mask, window_matrix)
{
    print(mask)
    print(sum(mask))
    spatial_coordinates <- array(NA, dim = c(sum(mask),2))
    n <- dim(window_matrix)[1]
    mask_counter <- 0
    for(i in 1:n)
    {
        for(j in 1:n)
        {
            if(mask[i,j] == 1)
            {   
                mask_counter <- mask_counter+1
                long <- window_matrix[i,j,1]
                lat <- window_matrix[i,j,2]
                spatial_coordinates[mask_counter,] <- c(long,lat)
            }
        }
    }
    return(spatial_coordinates)
}


simulate_images_per_parameter_and_mask <- function(parameters, masks, false_indices_matrix, parameter_and_mask_index,
                                                   number_of_reps, nn, window_matrix)
{
  number_of_parameters <- dim(parameters)[1]
  parameter_index <- as.integer((parameter_and_mask_index/number_of_parameters)+1)
  mask_index <- as.integer(parameter_and_mask_index %% number_of_parameters)
  data_list_name <- paste(paste(paste("data/one_tenth/15_by_15/images/train_images_15_by_15_3000_3451_reps_50", 
                        as.character(parameter_index), sep = "_"), as.character(mask_index), sep = "_"),
                         "json", sep = ".")
  mask <- masks[mask_index,,]
  if((!file.exists(data_list_name)) & (sum(mask)!=0))
  {
    simu.data <- list()
    spatial_coordinates <- produce_spatial_coordinates_from_mask(mask, window_matrix)
    observed_number <- dim(spatial_coordinates)[1]

    y_matrix <- array(rmaxstab(number_of_reps, spatial_coordinates, cov.mod = cov.type, range = parameters[parameter_index,1], 
                                smooth = parameters[parameter_index, 2]), dim = c(number_of_reps, observed_number))
    for(j in 1:number_of_reps)
    {
        simu.data[[j]] <- list("image" = y_matrix[j,], "parameters" = c(parameters[parameter_index,1], 
                                                                    parameters[parameter_index,2]), "class" = c(1))
        false_index <- false_indices_matrix[mask_index,j, parameter_index]
        simu.data[[number_of_reps + j]] <- list("y" = y_matrix[j,], "parameters" = c(parameters[false_index,1], parameters[false_index, 2]), 
                                                "class" = c(0))
    }
    
    data_list_name <- paste(paste(paste("data/one_tenth/15_by_15/images/train_images_15_by_15_3000_3451_reps_50", 
                            as.character(parameter_index), sep = "_"), as.character(mask_index), sep = "_"),
                            "json", sep = ".")
    write_json(simu.data, data_list_name)
  }
  
}

produce_parameter_and_mask_indices <- function(number_of_parameters, number_of_masks)
{
    return(seq(1,number_of_parameters*number_of_masks))
}

parallelize_simulated_data <- function()
{
    cores <- (detectCores(logical = TRUE)-1)
    cluster <- makeCluster(cores)
    clusterCall(cluster, function() library(SpatialExtremes))
    clusterExport(cluster, c("nn", "window_matrix", "parameters", "simulate_images_per_parameter_and_mask", "masks",
                             "parameter_and_mask_indices", "number_of_reps", "cov.type", "rmaxstab", "write_json",
                             "false_indices_matrix", "produce_spatial_coordinates_from_mask"))

    start_time <- Sys.time()
    parSapply(cluster, parameter_and_mask_indices, function(parameter_and_mask_index)
    {simulate_images_per_parameter_and_mask(parameters, masks, false_indices_matrix, parameter_and_mask_index,
                                            number_of_reps, nn, window_matrix)})
    stopCluster(cluster)
    end_time <- Sys.time()
    print(end_time - start_time)
}

parameter_and_mask_indices <- produce_parameter_and_mask_indices(number_of_parameters, number_of_masks)
window_matrix <- produce_square_window_coordinates(nn, cell_size)
parallelize_simulated_data()