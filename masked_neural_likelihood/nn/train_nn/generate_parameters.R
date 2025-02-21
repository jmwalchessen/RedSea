library(parallel)
library(jsonlite)
library(reticulate)
#number_of_parameters = m, number_of_reps = nrep, number_of_masks = n
produce_parameter_permutations <- function()
{
    np <- import("numpy")
    number_of_reps <- 50
    number_of_parameters <- 3000
    number_of_masks <- 3451
    false_indices_matrix <- array(NA, dim = c(number_of_masks, number_of_reps, number_of_parameters))
    for(j in 1:number_of_masks)
    {
        for (k in 1:number_of_reps)
        {
            print(k)
            false_indices_matrix[j,k,] <- sample(number_of_parameters, number_of_parameters)
        }
    }
    np$save("data/one_tenth/15_by_15/parameters/false_parameter_indices_3000_nrep_50_masks_3451.npy", false_indices_matrix)
}

produce_parameter_permutations()