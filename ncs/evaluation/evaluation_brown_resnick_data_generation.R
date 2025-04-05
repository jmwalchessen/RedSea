library(SpatialExtremes)
library(reticulate)
library(parallel)

args = commandArgs(trailingOnly=TRUE)
range_value <- as.numeric(args[1])
smooth_value <- as.numeric(args[2])
nrep <- as.numeric(args[3])
seed_value <- as.numeric(args[4])
nn <- as.numeric(args[5])
n <- sqrt(nn)
cell_size <- as.numeric(args[6])
np <- import("numpy")

produce_coordinates <- function(n, cell_size)
{
  x <- seq(cell_size, n*cell_size, cell_size)
  y <- seq(cell_size, n*cell_size, cell_size)
  coord <- as.matrix(expand.grid(x,y))
  return(coord)  
}


approximate_simulation <- function(coord, range, smooth, nrep)
{
    y <- rmaxstab(n = nrep, coord = coord, cov.mod = "brown", range = range, smooth = smooth)
    dim(y) <- c(nrep, n**2)
    np$save("eval_temporary_brown_resnick_images.npy", y)
}



coords <- produce_coordinates(n, cell_size)
approximate_simulation(coords, range_value, smooth_value, nrep)