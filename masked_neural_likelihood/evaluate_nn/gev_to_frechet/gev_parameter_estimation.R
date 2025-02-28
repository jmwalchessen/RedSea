eval_directory <- (strsplit(getwd(), "/gev_to_frechet")[[1]])[1]
setwd(eval_directory)
renv::load(eval_directory)
library(reticulate)
library(evd)
library(SpatialExtremes)

np <- import("numpy")
monthly_maxima <- np$load(paste(eval_directory, "data/one_tenth/15_by_15/images/monthly_maxima_residuals1_one_tenth.npy", sep = "/"))
yearly_maxima <- np$load(paste(eval_directory, "data/one_tenth/15_by_15/images/yearly_maxima_residuals1_one_tenth.npy", sep = "/"))


gev_parameter_estimation_per_location <- function(values_per_location)
{
    gv <- fgev(values_per_location, nsloc = NULL, prob = NULL, std.err = FALSE,
           corr = FALSE, method = "BFGS", warn.inf = TRUE)
    return(gv$estimate)
}

#dim(field)= c(nrep,n)
gev_parameter_estimation_across_locations <- function(field, n)
{
    #n <- 31*12 if monthly 31 otherwise

    parameters <- array(NA, dim = c(n,3))
    for(i in 1:n)
    {   
        print(i)
        print(dim(field))
        if(i == 3220)
        {
            print(field[i,])
        }
        parameters[i,] <- gev_parameter_estimation_per_location(field[i,])
    }
    return(parameters)
}

gev_parameter_estimation <- function(aggregated_maxima)
{
    number_of_locations <- dim(aggregated_maxima)[1]
    if(length(dim(aggregated_maxima)) == 3)
    {
        months <- dim(aggregated_maxima)[3]
        years <- dim(aggregated_maxima)[2]
        dim(aggregated_maxima) <- c(number_of_locations,months*years)
        gev_parameters <- gev_parameter_estimation_across_locations(aggregated_maxima,number_of_locations)
        return(gev_parameters)
    }
    else{
        gev_parameters <- gev_parameter_estimation_across_locations(aggregated_maxima,number_of_locations)
        return(gev_parameters) 
    }
}

mparams <- gev_parameter_estimation(monthly_maxima)
yparams <- gev_parameter_estimation(yearly_maxima)
np$save(paste(eval_directory,"gev_to_frechet/parameter_estimates/monthly_maxima_gev_parameter_estimates_one_tenth_15_by_15.npy", sep = "/"), mparams)
np$save(paste(eval_directory,"gev_to_frechet/parameter_estimates/yearly_maxima_gev_parameter_estimates_one_tenth_15_by_15.npy", sep = "/"), yparams)
