library(reticulate)
library(parallel)
library(SpatialExtremes)

args = commandArgs(trailingOnly=TRUE)
n <- as.numeric(args[1])
cell_size <- as.numeric(args[2])
number_of_reps <- as.numeric(args[3])
image_file_name <- args[4]
number_of_masks <- as.numeric(args[5])
parameter_dim <- as.numeric(args[6])
number_of_parameter <- as.numeric(args[7])
cov.type <- "brown"
local_folder <- "data/one_tenth/15_by_15"
#false_parameters_file_name <- "data/one_tenth/15_by_15/parameters/false_parameter_indices_3000_nrep_50_masks_3451.npy"
parameters_file <- "data/one_tenth/15_by_15/parameters/temporary_parameters.csv"
parameters_npfile <- "data/one_tenth/15_by_15/parameters/temporary_parameters.npy"
image_file_name <- paste("data/one_tenth/15_by_15/images", image_file_name, sep = "/")
np <- import("numpy")


produce_coordinates <- function(n, cell_size)
{
    x <- seq(.1, n*cell_size, cell_size)
    y <- seq(.1, n*cell_size, cell_size)
    coords <- expand.grid(x,y)
    return(coords)
}

simulate_images_per_parameter <- function(range, smooth, parameter_index,
                                          number_of_reps, n, image_file_name,
                                          number_of_masks, coords)
{
  np <- import("numpy")
  nrep <- number_of_reps*number_of_masks
  image_file_name <- paste(paste(image_file_name, as.character(parameter_index), sep = "_"), "npy", sep = ".")
  y <- array(rmaxstab(nrep, coords, cov.mod = cov.type, range = range, 
                                smooth = smooth), dim = c(number_of_masks,number_of_reps,n**2))
  np$save(image_file_name, y)
}

parallelize_simulated_data <- function()
{
    cores <- (detectCores(logical = TRUE)-1)
    cluster <- makeCluster(cores)
    clusterCall(cluster, function() library(SpatialExtremes))
    clusterExport(cluster, c("n",  "simulate_images_per_parameter", "number_of_parameter",
                             "number_of_reps", "cov.type", "rmaxstab", "parameters",
                             "number_of_masks", "image_file_name", "coords"))

    start_time <- Sys.time()
    mclapply(1:number_of_parameter, function(parameter_index)
                            simulate_images_per_parameter(parameters[parameter_index,1],
                                                          parameters[parameter_index,2],
                                                          parameter_index,
                                                          number_of_reps, n,
                                                          image_file_name,
                                                          number_of_masks,
                                                          coords),
                                                          mc.cores = cores)
    stopCluster(cluster)
    end_time <- Sys.time()
    print(end_time - start_time)
}

parameters <- np$load(parameters_npfile)
coords <- produce_coordinates(n, cell_size)
parallelize_simulated_data()