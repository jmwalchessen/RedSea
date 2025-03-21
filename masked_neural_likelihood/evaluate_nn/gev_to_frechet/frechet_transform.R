eval_directory <- (strsplit(getwd(), "/gev_to_frechet")[[1]])[1]
setwd(eval_directory)
renv::load(eval_directory)
library(reticulate)
library(evd)
library(SpatialExtremes)

np <- import("numpy")
residual_type <- "residuals2"
yearly_maxima <- np$load(paste(paste(paste(eval_directory, "data/one_tenth/maxima/unique_yearly_maxima", sep = "/"), residual_type, sep = "_"), 
                        "one_tenth.npy", sep = "_"))
print(yearly_maxima[1941,1])
yearly_gev_estimates <- np$load(paste(paste(paste(eval_directory,"gev_to_frechet/parameter_estimates/unique_yearly", sep = "/"), residual_type, sep = "_"),
                                                  "maxima_gev_parameter_estimates_one_tenth.npy", sep = "_"))


transform_to_frechet <- function(x, loc, scale, shape)
{
    frech <- gev2frech(x = x, loc = loc,scale = scale, shape = shape, emp = FALSE)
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
            frech_data[i,,] <- transform_to_frechet(x = field[i,,], loc = parameter_estimates[i,1], scale = parameter_estimates[i,2],
                                               shape = parameter_estimates[i,3])
        }
        return(frech_data)
    }
    else{
        print(dim(field))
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


frech_data <- frechet_transformation_across_locations(yearly_maxima, yearly_gev_estimates)
np$save(paste(paste(paste(eval_directory,"gev_to_frechet/frechet_data/unique_frechet_transformed_yearly", sep = "/"), residual_type, sep = "_"),
                    "maxima_one_tenth.npy", sep = "_"), frech_data)


#frech_data <- frechet_transformation_across_locations(monthly_maxima, monthly_gev_estimates)
#np$save(paste(paste(paste(eval_directory, "gev_to_frechet/frechet_data/frechet_transformed_monthly", sep = "/"),
              #residuals_type, sep = "_"), "maxima_one_tenth.npy", sep = "/"), frech_data)
#monthly_gev_estimates <- np$load(paste(eval_directory,"gev_to_frechet/parameter_estimates/neighbor_monthly_maxima_gev_parameter_estimates_one_tenth.npy", sep = "/"))
#yearly_gev_estimates <- np$load(paste(eval_directory,"gev_to_frechet/parameter_estimates/neighbor_yearly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy", sep = "/"))
#frech_data <- frechet_transformation_across_locations(monthly_maxima, monthly_gev_estimates)
#np$save(paste(eval_directory,"gev_to_frechet/frechet_data/frechet_transformed_neighbor_monthly_residuals2_maxima_one_tenth_15_by_15.npy", sep = "/"), frech_data)
#frech_data <- frechet_transformation_across_locations(yearly_maxima, yearly_gev_estimates)
#np$save(paste(eval_directory,"gev_to_frechet/frechet_data/frechet_transformed_neighbor_yearly_residuals2_maxima_one_tenth_15_by_15.npy", sep = "/"), frech_data)