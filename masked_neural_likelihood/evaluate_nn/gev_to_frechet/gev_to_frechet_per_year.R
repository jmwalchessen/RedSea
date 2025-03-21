
library(reticulate)
library(SpatialExtremes)
eval_directory <- (strsplit(getwd(), "/gev_to_frechet")[[1]])[1]

args = commandArgs(trailingOnly=TRUE)
idx <- as.numeric(args[1])
unique_idx <- as.numeric(args[2])
residual_type <- args[3]
year_index <- as.numeric(args[4])

np <- import("numpy")
yearly_maxima <- np$load(paste(paste(paste(eval_directory, "data/one_tenth/maxima/unique_yearly_maxima", sep = "/"), residual_type, sep = "_"), "one_tenth.npy", sep = "_"))
yearly_gev_estimates <- np$load(paste(paste(paste(eval_directory, "gev_to_frechet/parameter_estimates/yearly", sep = "/"), residual_type, sep = "_"), "maxima_gev_parameter_estimates_one_tenth.npy", sep = "_"))

transform_to_frechet <- function(x, loc, scale, shape)
{
    frech <- gev2frech(x = x, loc = loc,scale = scale, shape = shape, emp = FALSE)
    return(frech)
}
frech <- transform_to_frechet(yearly_maxima[idx,year_index],yearly_gev_estimates[unique_idx,1],
                              yearly_gev_estimates[unique_idx,2], yearly_gev_estimates[unique_idx,3])
np$save(paste(eval_directory, "temp_frech.npy", sep = "/"), frech)