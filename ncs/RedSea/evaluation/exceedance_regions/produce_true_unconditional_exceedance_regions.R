library(parallel)
library(reticulate)
library(SpatialExtremes)

args <- commandArgs(trailingOnly=TRUE)
range <- as.numeric(args[1])
smooth <- as.numeric(args[2])
exceedance_level <- as.numeric(args[3])
number_of_replicates <- as.numeric(args[4])
increment <- .1
n <- 20


simulate_unconditionally <- function(number_of_replicates, range, smooth, increment, n)
{

    x <- y <- seq(.1, round(increment*n,1), length = n)
    coord <- expand.grid(x, y)
    y <- SpatialExtremes::rmaxstab(n = number_of_replicates, coord = coord, cov.mod = "brown", range = range, smooth = smooth)
    return(y)
}


produce_unconditional_images <- function(number_of_replicates, range, smooth,
                                                        exceedance_level)
{
    np <- import("numpy")
    increment <- .1
    n <- 20
    br_images <- simulate_unconditionally(number_of_replicates, range, smooth, increment, n)
    br_images <- log(br_images)
    true_file <- paste(paste(paste(paste(paste("data/true/mean/unconditional_true_images_range", as.character(range), sep = "_"),
                             "smooth", sep = "_"), as.character(smooth), sep = "_"), as.character(number_of_replicates), sep = "_"), 
                             "npy", sep = ".")
    np$save(true_file, br_images)
    
}


produce_unconditional_images(number_of_replicates, range, smooth,
                                            exceedance_level)


