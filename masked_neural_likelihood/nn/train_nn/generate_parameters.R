library(parallel)
library(lhs)
library(reticulate)
#number_of_parameters = m, number_of_reps = nrep, number_of_masks = n

parameters_file <- "data/one_tenth/15_by_15/parameters/temporary_parameters.npy"
args = commandArgs(trailingOnly=TRUE)
number_of_parameter <- args[1]
parameter_dim <- args[2]
randomLHS(n = number_of_parameter, k = parameter_dim)
np$save(parameters_file, parameters)