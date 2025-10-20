library(reticulate)

args = commandArgs(trailingOnly=TRUE)
number_of_reps <- as.numeric(args[1])
number_of_masks <- as.numeric(args[2])
number_of_parameters <- as.numeric(args[3])
permutation_file <- args[4]
#number_of_parameters = m, number_of_reps = nrep, number_of_masks = n
produce_parameter_permutations <- function(number_of_reps, number_of_masks, number_of_parameters,
                                           permutation_file)
{
    np <- import("numpy")
    false_indices_matrix <- array(NA, dim = c(number_of_parameters, number_of_masks, number_of_reps))
    for(j in 1:number_of_masks)
    {
        for (k in 1:number_of_reps)
        {
            false_indices_matrix[,j,k] <- sample(number_of_parameters, number_of_parameters)
        }
    }
    np$save(permutation_file, false_indices_matrix)
}

produce_parameter_permutations(number_of_reps, number_of_masks, number_of_parameters, permutation_file)