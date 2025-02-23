library(SpatialExtremes)
library(parallel)
library(reticulate)

args = commandArgs(trailingOnly=TRUE)
n <- as.numeric(args[1])
cell_size <- as.numeric(args[2])
number_of_reps <- as.numeric(args[3])
image_file_name <- args[4]
number_of_masks <- as.numeric(args[5])
parameter_dim <- as.numeric(args[6])
number_of_parameter <- as.numeric(args[7])
mask_file_name <- args[8]
cov.type <- "brown"
local_folder <- "data/one_tenth/15_by_15"
#false_parameters_file_name <- "data/one_tenth/15_by_15/parameters/false_parameter_indices_3000_nrep_50_masks_3451.npy"
masks_file <- "data/one_tenth/15_by_15/masks/flattened_boundary_masks.npy"
parameters_file <- "data/one_tenth/15_by_15/parameters/temporary_parameters.csv"
parameters_npfile <- "data/one_tenth/15_by_15/parameters/temporary_parameters.npy"
image_file_name <- paste("data/one_tenth/15_by_15/images", image_file_name, sep = "/")
mask_file_name <- paste("data/one_tenth/15_by_15/masks", mask_file_name, sep = "/")
mask_coordinates_name <- "data/one_tenth/15_by_15/masks/boundary_masks_spatial_coordinates.RData"
np <- import("numpy")


load_masks <- function(masks_file,n)
{
    df = read.csv(masks_file)  
    lst1 = list()
    indices <- seq(2,(n**2+1))  
    for(i in 1:nrow(df))
    {      
        lst1[[i]] <- (df[i,])[indices]  
    }
    names(lst1) = colnames(df)  
    arr = array(unlist(lst1),
            dim = c(nrow(df),n**2))
    return(arr)
}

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
    spatial_coordinates <- array(NA, dim = c(sum(mask),2))
    n <- dim(window_matrix)[1]
    mask_counter <- 0
    for(i in 1:n)
    {
        for(j in 1:n)
        {
            if(mask[(i-1)*n+j] == 1)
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


simulate_images_per_parameter_across_masks <- function(range, smooth, parameter_index, masks,
                                                       number_of_reps, n,
                                                       window_matrix, image_file_name, number_of_masks,
                                                       mask_file_name, masks_coords)
{
  np <- import("numpy")
  y_matrix <- array(0, dim = c(number_of_masks,number_of_reps,n**2))
  sampled_masks <- array(NA, dim = c(number_of_masks,number_of_reps,n**2))
  number_of_total_masks <- 3451
  mask_indices <- sample(1:number_of_total_masks, number_of_masks)
  image_file_name <- paste(paste(image_file_name, as.character(parameter_index), sep = "_"), "npy", sep = ".")
  mask_file_name <- paste(paste(mask_file_name, as.character(parameter_index), sep = "_"), "npy", sep = ".")
  #mask_indices_file_name <- paste()
  for(i in 1:number_of_masks)
  { 
    idx <- mask_indices[i]
    mask <- masks[idx,]
    for(j in 1:number_of_reps)
    {
        sampled_masks[i,j,] <- mask
    }
    spatial_coordinates <- masks_coords[[idx]]
    observed_number <- dim(spatial_coordinates)[1]
    y <- array(rmaxstab(number_of_reps, spatial_coordinates, cov.mod = cov.type, range = range, 
                                smooth = smooth), dim = c(number_of_reps, observed_number))
    y_matrix[i,,mask==1] <- y
  }
  dim(y_matrix) <- c(number_of_masks,number_of_reps,n,n)
  np$save(image_file_name, y_matrix)
  np$save(mask_file_name, sampled_masks)
}

parallelize_simulated_data <- function()
{
    cores <- (detectCores(logical = TRUE)-1)
    cluster <- makeCluster(cores)
    clusterCall(cluster, function() library(SpatialExtremes))
    clusterExport(cluster, c("n", "window_matrix", "simulate_images_per_parameter_across_masks", "masks",
                             "number_of_reps", "cov.type", "rmaxstab", "parameters", "mask_file_name",
                             "produce_spatial_coordinates_from_mask", "number_of_masks", "image_file_name", "masks_coords"))

    start_time <- Sys.time()
    mclapply(1:number_of_parameter, function(parameter_index)
                            simulate_images_per_parameter_across_masks(parameters[parameter_index,1],
                                                                       parameters[parameter_index,2],
                                                                       parameter_index,
                                                                       masks, number_of_reps, n,
                                                                       window_matrix, image_file_name,
                                                                       number_of_masks, mask_file_name,
                                                                       masks_coords),
                                                                       mc.cores = cores)
    stopCluster(cluster)
    end_time <- Sys.time()
    print(end_time - start_time)
}

parameters <- np$load(parameters_npfile)
masks <- np$load(masks_file)
masks_coords <- readRDS(mask_coordinates_name)
window_matrix <- produce_square_window_coordinates(n, cell_size)
parallelize_simulated_data()