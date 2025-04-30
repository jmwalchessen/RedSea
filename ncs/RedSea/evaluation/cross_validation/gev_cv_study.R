library(reticulate)
library(SpatialExtremes)


np <- import("numpy")
masked_nl_folder <- paste((strsplit(getwd(), "/ncs/RedSea")[[1]])[1], "masked_neural_likelihood", sep = "/")

load_yearly_maxima <- function()
{
    yearly_maxima_file <- paste(masked_nl_folder, "evaluate_nn/gev_to_frechet/frechet_data/unique_frechet_transformed_yearly_residuals2_maxima_one_tenth.npy",
                                sep = "/")
    yearly_maxima <- np$load(yearly_maxima_file)
    return(yearly_maxima)
}

load_untransformed_yearly_maxima <- function()
{
    ym_file <- paste(masked_nl_folder, "evaluate_nn/data/one_tenth/maxima/unique_yearly_maxima_residuals2_one_tenth.npy",
                                sep = "/")
    yearly_maxima <- np$load(ym_file)
    return(yearly_maxima)
}

load_gev_parameters <- function()
{
    gev_file <- paste(masked_nl_folder, "evaluate_nn/gev_to_frechet/parameter_estimates/unique_yearly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy",
                      sep = "/")
    gev_params <- np$load(gev_file)
    print(dim(gev_params))
    return(gev_params)
}

produce_empirical_pit_value_per_location_index <- function(location_index, gev_estimates, yearly_maxima,
                                                           year_index)
{
    print(location_index)
    obs_value <- yearly_maxima[location_index,year_index]
    gev_param <- gev_estimates[location_index,]
    empirical_pit <- pgev(obs_value, loc = gev_param[1], scale = gev_param[2], shape = gev_param[3])
    #print(obs_value)
    return(empirical_pit)

}


produce_empirical_pit_values <- function()
{
    year_index <- 1
    location_indices <- np$load("data/large_small_scale_.3_.1.npy")
    number_of_locations <- dim(location_indices)[1]
    gev_estimates <- load_gev_parameters()
    yearly_maxima <- load_untransformed_yearly_maxima()
    empirical_pits <- array(-1, dim = c(number_of_locations,2))
    for(i in 1:number_of_locations)
    {
        large_location_index <- location_indices[i,1]
        small_location_index <- location_indices[i,2]
        empirical_pits[i,1] <- large_location_index
        if(small_location_index != -1)
        {
            empirical_pits[i,2] <- produce_empirical_pit_value_per_location_index(small_location_index, gev_estimates, yearly_maxima,
                                                       year_index)
        }
    }
    return(empirical_pits)
}

empirical_pits <- produce_empirical_pit_values()
np$save("data/gev_empirical_pits.npy", empirical_pits)