library(SpatialExtremes)
library(parallel)
library(reticulate)

args = commandArgs(trailingOnly=TRUE)
n <- as.numeric(args[1])
cell_size <- as.numeric(args[2])
number_of_reps <- as.numeric(args[3])
parameter_file <- args[4]
cov.type <- "brown"
image_folder <- paste(paste(as.numeric(n), "by", sep = "_"), as.numeric(n), sep = "_")
local_folder <- paste("data/one_tenth", image_folder, sep = "/")
parameters_npfile <- paste(paste(local_folder, "parameters", sep = "/"), parameter_file, sep = "/")
image_file_name <- paste(local_folder, "images/eval_images", sep = "/")
np <- import("numpy")


produce_coordinates <- function(n, cell_size)
{
    window_longs <- seq(.1,(n*cell_size), cell_size)
    window_lats <- seq(.1, (n*cell_size), cell_size)
    coord <- expand.grid(window_longs, window_lats)
    return(coord)
}


simulate_images_per_parameter_across_masks <- function(range, smooth, parameter_index,
                                                       number_of_reps, n, image_file_name, coords)
{
  np <- import("numpy")
  current_image_file_name <- paste(paste(image_file_name, as.character(parameter_index), sep = "_"), "npy", sep = ".")
  y <- array(rmaxstab(number_of_reps, coords, cov.mod = cov.type, range = range, 
                                smooth = smooth), dim = c(number_of_reps, n**2))
  np$save(current_image_file_name, y)
}

parallelize_simulated_data <- function()
{
    cores <- (detectCores(logical = TRUE)-1)
    cluster <- makeCluster(cores)
    clusterCall(cluster, function() library(SpatialExtremes))
    clusterExport(cluster, c("n","number_of_reps", "cov.type", "rmaxstab", "parameters",
                             "image_file_name", "coords"))

    start_time <- Sys.time()
    mclapply(1:number_of_parameter, function(parameter_index)
                            simulate_images_per_parameter_across_masks(parameters[parameter_index,1],
                                                                       parameters[parameter_index,2],
                                                                       parameter_index,
                                                                       number_of_reps, n,
                                                                       image_file_name,
                                                                       coords),
                                                                       mc.cores = cores)
    stopCluster(cluster)
    end_time <- Sys.time()
    print(end_time - start_time)
}

parameters <- np$load(parameters_npfile)
number_of_parameter <- dim(parameters)[1]
coords <- produce_coordinates(n, cell_size)
parallelize_simulated_data()