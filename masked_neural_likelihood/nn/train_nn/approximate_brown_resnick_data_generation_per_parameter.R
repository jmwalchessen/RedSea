library(SpatialExtremes)
library(reticulate)
library(parallel)

args = commandArgs(trailingOnly=TRUE)
n <- as.numeric(args[1])
cell_size <- as.numeric(args[2])
number_of_reps <- as.numeric(args[3])
image_file_name <- args[4]
number_of_masks <- as.numeric(args[5])
parameter_file <- args[6]
parameter_index <- as.numeric(args[7])
np <- import("numpy")
parameters <- np$load(parameter_file)
number_of_parameter <- dim(parameters)[1]
parameter_dim <- dim(parameters)[2]
np <- import("numpy")
print("b")
matrix_folder <- paste(paste(as.character(n), "by", sep = "_"), as.character(n), sep = "_")
image_file_name <- -paste(paste(paste("data/one_tenth", matrix_folder, sep = "/"), "images", sep = "/"), image_file_name, sep = "/")

produce_coordinates <- function(n, cell_size)
{
  x <- seq(cell_size, n*cell_size, cell_size)
  y <- seq(cell_size, n*cell_size, cell_size)
  coord <- as.matrix(expand.grid(x,y))
  return(coord)  
}


approximate_simulation <- function(coord, range, smooth, parameter_index, nrep, nmask, npfile)
{
    tnrep <- nrep*nmask
    y <- rmaxstab(n = tnrep, coord = coord, cov.mod = "brown", range = range, smooth = smooth)
    dim(y) <- c(nmask,nrep, n**2)
    npfile <- paste(paste(npfile, as.character(parameter_index), sep = "_"),  "npy", sep = ".")
    np$save(npfile, y)
}



coords <- produce_coordinates(n, cell_size)
range <- parameters[parameter_index,1]
smooth <- parameters[parameter_index,2]
approximate_simulation(coords, range, smooth, parameter_index, number_of_reps, number_of_masks, image_file_name)