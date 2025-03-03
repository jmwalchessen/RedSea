library(reticulate)
library(parallel)
library(SpatialExtremes)

args = commandArgs(trailingOnly=TRUE)
n <- as.numeric(args[1])
cell_size <- as.numeric(args[2])
number_of_reps <- as.numeric(args[3])
image_file_name <- args[4]
range <- as.numeric(args[5])
smooth <- as.numeric(args[6])
np <- import("numpy")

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