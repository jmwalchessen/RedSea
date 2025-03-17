library(SpatialExtremes)
library(reticulate)
library(parallel)

args = commandArgs(trailingOnly=TRUE)
n <- as.numeric(args[1])
cell_size <- as.numeric(args[2])
number_of_reps <- as.numeric(args[3])
image_file_name <- args[4]
parameter_file <- args[5]
np <- import("numpy")
matrix_folder <- paste(paste(as.character(n), "by", sep = "_"), as.character(n), sep = "_")
image_folder <- paste(paste("data/one_tenth", matrix_folder, sep = "/"), "images", sep = "/")
param_folder <- paste(paste("data/one_tenth", matrix_folder, sep = "/"), "parameters", sep = "/")
parameters <- np$load(paste(param_folder, parameter_file, sep = "/"))
number_of_parameter <- dim(parameters)[1]
parameter_dim <- dim(parameters)[2]
image_file_name <- paste(image_folder, image_file_name, sep = "/")

produce_coordinates <- function(n, cell_size)
{
  x <- seq(cell_size, n*cell_size, cell_size)
  y <- seq(cell_size, n*cell_size, cell_size)
  coord <- as.matrix(expand.grid(x,y))
  return(coord)  
}


approximate_simulation <- function(coord, range, smooth, parameter_index, nrep, npfile)
{
    y <- rmaxstab(n = nrep, coord = coord, cov.mod = "brown", range = range, smooth = smooth)
    dim(y) <- c(nrep, n**2)
    npfile <- paste(paste(npfile, as.character(parameter_index), sep = "_"),  "npy", sep = ".")
    np$save(npfile, y)
}

parallelize_simulated_data <- function()
{
    cores <- (detectCores(logical = TRUE)-1)
    cluster <- makeCluster(cores)
    clusterCall(cluster, function() library(SpatialExtremes))
    clusterExport(cluster, c("n", "approximate_simulation",
                             "number_of_reps", "parameters",
                             "image_file_name", "coords", "image_file_name"))

    start_time <- Sys.time()
    mclapply(1:number_of_parameter, function(parameter_index)
                            approximate_simulation(coords, parameters[parameter_index,1], parameters[parameter_index,2],
                                                   parameter_index, number_of_reps, image_file_name), mc.cores = cores)
    stopCluster(cluster)
    end_time <- Sys.time()
    print(end_time - start_time)
}

coords <- produce_coordinates(n, cell_size)
parallelize_simulated_data()