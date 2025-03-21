eval_directory <- (strsplit(getwd(), "/gev_to_frechet")[[1]])[1]
setwd(eval_directory)
renv::load(eval_directory)
library(reticulate)
library(evd)
library(SpatialExtremes)

np <- import("numpy")
monthly_maxima <- np$load(paste(eval_directory, "data/one_tenth/maxima/monthly_maxima_residuals2_one_tenth.npy", sep = "/"))
yearly_maxima <- np$load(paste(eval_directory, "data/one_tenth/maxima/yearly_maxima_residuals2_one_tenth.npy", sep = "/"))
print(dim(yearly_maxima))
locations <- np$load(paste(eval_directory, "gev_to_frechet/parameter_estimates/locations_cell_size_one_tenth.npy", sep = "/"))

gev_parameter_estimation_per_location <- function(values_per_location)
{
    gv <- fgev(values_per_location, nsloc = NULL, prob = NULL, std.err = FALSE,
           corr = FALSE, method = "BFGS", warn.inf = TRUE)
    return(gv$estimate)
}

produce_neighbors <- function(center_longitude, center_latitude, window_size, longitudes, latitudes)
{
    longitude_indices <- ((longitudes <= (center_longitude+window_size)) & (longitudes >= (center_longitude-window_size)))
    latitude_indices <- ((latitudes <= (center_latitude+window_size)) & (latitudes >= (center_latitude-window_size)))
    indices <- which((longitude_indices & latitude_indices))

    return(indices)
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

gev_parameter_estimation_with_neighbors_across_locations <- function(field, n, window_size)
{
    parameters <- array(NA, dim = c(n,3))
    total_months <- 12
    total_years <- 31
    location_indices <- seq(1,n,1)
    for(i in 1:n)
    {   
        print(i)
        neighbor_indices <- produce_neighbors(locations[i,1], locations[i,2], window_size, locations[,1], locations[,2])
        values <- field[neighbor_indices,]
        if(((dim(values)[2]) %% (total_months*total_years)) != 0)
        {
        break
        }
        else {
        dim(values) <- c(length(neighbor_indices)*total_months*total_years)
        parameters[i,] <- gev_parameter_estimation_per_location(values)
        print(parameters[i,])
        }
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

gev_parameter_estimation_with_neighbors <- function(aggregated_maxima, window_size)
{
    number_of_locations <- dim(aggregated_maxima)[1]
    if(length(dim(aggregated_maxima)) == 3)
    {
        months <- dim(aggregated_maxima)[3]
        years <- dim(aggregated_maxima)[2]
        dim(aggregated_maxima) <- c(number_of_locations,months*years)
        gev_parameters <- gev_parameter_estimation_with_neighbors_across_locations(aggregated_maxima,number_of_locations, window_size)
        return(gev_parameters)
    }
    else{
        gev_parameters <- gev_parameter_estimation_with_neighbors_across_locations(aggregated_maxima,number_of_locations, window_size)
        return(gev_parameters) 
    }
}

window_size <- .1
mparams <- gev_parameter_estimation_with_neighbors(monthly_maxima, window_size)
yparams <- gev_parameter_estimation_with_neighbors(yearly_maxima, window_size)
np$save(paste(eval_directory,"gev_to_frechet/parameter_estimates/neighborly_monthly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy", sep = "/"), mparams)
np$save(paste(eval_directory,"gev_to_frechet/parameter_estimates/neighbor_yearly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy", sep = "/"), yparams)
