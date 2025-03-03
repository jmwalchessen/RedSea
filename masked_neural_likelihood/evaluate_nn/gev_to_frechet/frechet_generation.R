library(evd)
library(reticulate)

args = commandArgs(trailingOnly=TRUE)
nrep <- as.numeric(args[1])
loc <- as.numeric(args[2])
scale <- as.numeric(args[3])
shape <- as.numeric(args[4])
npfile <- args[5]
np <- import("numpy")

frechet_generation <- function(nrep, loc, scale, shape, npfile)
{
    y <- rfrechet(n = nrep, loc = loc, scale = scale, shape = shape)
    np$save(npfile, y)
}

frechet_generation(nrep, loc, scale, shape, npfile)