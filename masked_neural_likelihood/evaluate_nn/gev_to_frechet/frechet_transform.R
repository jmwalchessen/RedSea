library(SpatialExtremes)
eval_directory <- (strsplit(getwd(), "/gev_to_gumbel")[[1]])[1]
setwd(eval_directory)
renv::load(eval_directory)
library(reticulate)
library(evd)
library(SpatialExtremes)

np <- import("numpy")
monthly_maxima <- np$load(paste(eval_directory, "data/one_tenth/15_by_15/images/monthly_maxima_residuals1_one_tenth.npy", sep = "/"))
yearly_maxima <- np$load(paste(eval_directory, "data/one_tenth/15_by_15/images/yearly_maxima_residuals1_one_tenth.npy", sep = "/"))
monthly_gev_estimates <- np$load(paste(eval_directory,"gev_to_frechet/parameter_estimates/monthly_maxima_gev_parameter_estimates_one_tenth_15_by_15.npy", sep = "/"))
yearly_gev_estimates <- np$load(paste(eval_directory,"gev_to_frechet/parameter_estimates/yearly_maxima_gev_parameter_estimates_one_tenth_15_by_15.npy", sep = "/"))



transform_to_frechet <- function(x, loc, scale, shape)
{
    frech <- gev2frech(x, loc,scale,shape)
    return(frech)
}

#field = c(numberlocations,31,12)
frechet_transformation_across_locations <- function(field, parameter_estimates)
{
    n <- dim(field)[1]
    if(length(dim(field))==3)
    {
        frech_data <- array(NA, dim = c(n,dim(field)[2],dim(field)[3]))
        for(i in 1:n)
        {   
            print(i)
            frech_data[i,,] <- transform_to_frechet(x = field[i,,], loc = parameter_estimates[i,1], scale = parameter_estimates[i,2],
                                               shape = parameter_estimates[i,3])
        }
        return(frech_data)
    }
    else{
        nrep <- dim(field)[2]
        frech_data <- array(NA, dim = c(n,nrep))
        for(i in 1:n)
        {
            frech_data[i,] <- transform_to_frechet(x = field[i,], loc = parameter_estimates[i,1], scale = parameter_estimates[i,2],
                                               shape = parameter_estimates[i,3])
        }
    return(frech_data)
    }
}

frech_data <- frechet_transformation_across_locations(monthly_maxima, monthly_gev_estimates)
np$save(paste(eval_directory,"gev_to_frechet/frechet_data/frechet_transformed_monthly_maxima_one_tenth_15_by_15.npy", sep = "/"), frech_data)
frech_data <- frechet_transformation_across_locations(yearly_maxima, yearly_gev_estimates)
np$save(paste(eval_directory,"gev_to_frechet/frechet_data/frechet_transformed_yearly_maxima_one_tenth_15_by_15.npy", sep = "/"), frech_data)