eval_directory <- getwd()
setwd(eval_directory)
renv::load(eval_directory)
library(SpatialExtremes)
library(reticulate)
library(parallel)

args = commandArgs(trailingOnly=TRUE)
n <- as.numeric(args[1])
cell_size <- as.numeric(args[2])
number_of_reps <- as.numeric(args[3])
image_file_name <- args[4]
range <- as.numeric(args[5])
smooth <- as.numeric(args[6])
np <- import("numpy")
image_file_name <- paste(paste("data/one_tenth/15_by_15/images", image_file_name, sep = "/"), "npy", sep = ".")

produce_coordinates <- function(n, cell_size)
{
  x <- seq(cell_size, n*cell_size, cell_size)
  y <- seq(cell_size, n*cell_size, cell_size)
  coord <- as.matrix(expand.grid(x,y))
  return(coord)  
}


approximate_simulation <- function(coord, range, smooth, nrep, npfile)
{
    y <- rmaxstab(n = nrep, coord = coord, cov.mod = "brown", range = range, smooth = smooth)
    dim(y) <- c(nrep, n**2)
    np$save(npfile, y)
}

coords <- produce_coordinates(n, cell_size)
approximate_simulation(coords, range, smooth, number_of_reps, image_file_name)