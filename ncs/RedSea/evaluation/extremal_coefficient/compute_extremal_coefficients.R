library(SpatialExtremes)
library(reticulate)
source("process_red_sea_data.R")

np <- import("numpy")

produce_coordinates <- function(n, cell_size)
{
  x <- seq(from = cell_size, to = n*cell_size, by = cell_size)
  y <- seq(cell_size, n*cell_size, cell_size)
  coord <- as.matrix(expand.grid(x,y))
  return(coord)  
}

collect_locations <- function()
{
    eval_folder <- (strsplit(getwd(), "/extremal_coefficient")[[1]])[1]
    file_list <- list.files(path = paste(eval_folder, "data", sep = "/"))
    indices <- c()
    for(i in 1:length(file_list))
    {
        index <- (strsplit(file_list[i], "_index_")[[1]])[2]
        indices <- c(indices, as.integer(index))
    }
    return(indices) 
}


approximate_simulation <- function(coord, range, smooth, nrep, n)
{
    y <- rmaxstab(n = nrep, coord = coord, cov.mod = "brown", range = range, smooth = smooth)
    dim(y) <- c(nrep, n**2)
    return(y)
}

generate_brown_resnick_process <- function(range, smooth, number_of_replicates, n, cell_size)
{
    print(typeof(cell_size))
    coord <- produce_coordinates(n, cell_size)
    brimages <- approximate_simulation(coord, range, smooth, number_of_replicates, n)
    return(brimages)
}


#scale, location, and shape parameters for BR are 1,1,1
compute_true_extremal_coefficient <- function(number_of_replicates,
                                              range, smooth, nbins,
                                              ext_file, n, cell_size)
{
  coord <- produce_coordinates(n, cell_size)
  y <- generate_brown_resnick_process(range, smooth, number_of_replicates, n, cell_size)
  dim(y) <- c(number_of_replicates, n**2)
  mado <- madogram(data = y, coord = as.matrix(coord), which = "ext", n.bins = nbins)
  np$save(ext_file, mado)
}

reshape_matrix <- function(Amatrix)
{
    n <- dim(Amatrix)[1]
    m <- dim(Amatrix)[2]
    Bmatrix <- array(NA, dim = c(m,n))
    for(i in 1:n)
    {
        for(j in 1:m)
        {
            Bmatrix[j,i] <- Amatrix[i,j]
        }
    }
    return(Bmatrix)
}

return_observed_maxima <- function(maxima_fields, mask, total_years, n)
{
    dim(maxima_fields) <- c(n**2,total_years)
    maxima_fields <- as.matrix(maxima_fields[!is.na(maxima_fields[,1]),])
    dim(maxima_fields) <- c(sum(mask),total_years)
    return(maxima_fields)
}
 

return_observed_coordinates <- function(coordinates, mask, n)
{
    dim(mask) <- c(n**2)
    observed_coordinates <- array(NA, dim = c(2,sum(mask)))
    observed_coordinates <- coordinates[mask == 1,]
    return(observed_coordinates)
}

compute_real_extremal_coefficient <- function(range, smooth, nbins, ext_file, n, cell_size,
                                              center_longitudes, center_latitudes, residuals_type,
                                              location_index)
{

    total_years <- 31
    coord <- produce_coordinates(n, cell_size)
    yearly_maxima_list <- return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                    center_latitudes, cell_size, n, 
                                                                                    residuals_type)
    yearly_maxima <- yearly_maxima_list[[1]]
    mask <- yearly_maxima_list[[2]]
    observed_yearly_maxima <- return_observed_maxima(yearly_maxima, mask, total_years, n)
    observed_yearly_maxima <- reshape_matrix(observed_yearly_maxima)
    observed_coords <- return_observed_coordinates(coord,mask,n)
    mado <- madogram(data = observed_yearly_maxima, coord = as.matrix(observed_coords), which = "ext", n.bins = nbins)
    np$save(ext_file, mado)
}



compute_extremal_coefficients_with_variables <- function()
{
    n <- 20
    image_folder <- paste(as.character(n), as.character(n), sep = "_by_")
    ncs_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    center_longitudes <- np$load(paste(ncs_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes <- np$load(paste(ncs_RS_folder, "data/center_latitudes.npy", sep = "/"))

    model_version <- "model2"
    cell_size <- .1
    total_number_of_locations <- 4379
    m <- 50
    nbins <- 50
    total_years <- 31
    aggregate_type <- "mean"
    residuals_type <- "residuals2"


    location_indices <- collect_locations()
    RS_folder <- (strsplit(getwd(), "/ncs")[[1]])[1]
    nl_eval_folder <- paste(RS_folder, "masked_neural_likelihood/evaluate_nn", sep = "/")
    nl_estimates <- np$load(paste(paste(paste(paste(nl_eval_folder, "data/one_tenth",
                            sep = "/"), "20_by_20", sep = "/"),  model_version, sep = "/"),
                            "gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy", sep = "/"))
    counter <- 0
    m <- length(location_indices)
    for(location_index in location_indices)
    {
        print(m-counter)
        counter <- counter + 1
        location_nl_estimates <- nl_estimates[location_index,,]
        mean_range <- mean(location_nl_estimates[,1])
        mean_smooth <- mean(location_nl_estimates[,2])
        RSext_file <- paste(paste(paste(paste(paste(paste(paste(paste("data/one_tenth", image_folder, sep = "/"), model_version, sep = "/"), 
                            "RedSea", sep = "/"),  "RS_extremal_coefficient", sep = "/"), aggregate_type, sep = "_"), "aggregate_location",
                            sep = "_"), as.character(location_index), sep = "_"), ".npy", sep = "")
        for(i in 1:5)
        {
            true_ext_file <- paste(paste(paste(paste(paste(paste(paste(paste(paste("data/one_tenth", image_folder, sep = "/"), model_version, sep = "/"), 
                            "true", sep = "/"), "true_extremal_coefficient", sep = "/"), aggregate_type, sep = "_"), "aggregate_location", sep = "_"),
                             as.character(location_index), as.character(i), sep = "_"), sep = "_"), ".npy", sep = "")
            compute_true_extremal_coefficient(total_years, mean_range, mean_smooth, nbins, true_ext_file, n, cell_size)
        }
        compute_real_extremal_coefficient(mean_range, mean_smooth, nbins, RSext_file, n,
                                          cell_size, center_longitudes, center_latitudes, residuals_type,
                                          location_index)
    }
}


compute_real_extremal_coefficients_with_variables <- function()
{
    n <- 20
    image_folder <- paste(as.character(n), as.character(n), sep = "_by_")
    ncs_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    center_longitudes <- np$load(paste(ncs_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes <- np$load(paste(ncs_RS_folder, "data/center_latitudes.npy", sep = "/"))

    model_version <- "model2"
    cell_size <- .1
    total_number_of_locations <- 4379
    m <- 50
    nbins <- 50
    total_years <- 31
    aggregate_type <- "mean"
    residuals_type <- "residuals2"


    location_indices <- collect_locations()
    RS_folder <- (strsplit(getwd(), "/ncs")[[1]])[1]
    nl_eval_folder <- paste(RS_folder, "masked_neural_likelihood/evaluate_nn", sep = "/")
    nl_estimates <- np$load(paste(paste(paste(paste(nl_eval_folder, "data/one_tenth",
                            sep = "/"), "20_by_20", sep = "/"),  model_version, sep = "/"),
                            "gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy", sep = "/"))
    for(location_index in location_indices)
    {
        location_nl_estimates <- nl_estimates[location_index,,]
        mean_range <- mean(location_nl_estimates[,1])
        mean_smooth <- mean(location_nl_estimates[,2])
        RSext_file <- paste(paste(paste(paste(paste(paste(paste(paste("data/one_tenth", image_folder, sep = "/"), model_version, sep = "/"), 
                            "RedSea", sep = "/"),  "RS_extremal_coefficient", sep = "/"), aggregate_type, sep = "_"), "aggregate_location",
                            sep = "_"), as.character(location_index), sep = "_"), ".npy", sep = "")
        compute_real_extremal_coefficient(mean_range, mean_smooth, nbins, RSext_file, n,
                                          cell_size, center_longitudes, center_latitudes, residuals_type,
                                          location_index)
    }
}


compute_extremal_coefficients_with_variables()