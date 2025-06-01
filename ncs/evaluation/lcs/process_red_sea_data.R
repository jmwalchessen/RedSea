library(SpatialExtremes)
library(reticulate)


populate_spatial_coordinates <- function(window_center, cell_size, n)
{
    window_matrix <- array(data = NA, dim = c(n,n,2))
    if((n%%2)==1)
    {
        begin_int <- -1*(as.integer(n/2))
        end_int <- (as.integer(n/2))
    }
    else
    {
       begin_int <- -1*(as.integer(n/2))
       end_int <- as.integer((n/2)-1)
    }

    window_lats <- array(data = NA, dim = c(n))
    window_longs <- array(0, dim = c(n))
    intervals <- seq(begin_int,end_int)
    for(i in 1:length(intervals))
    {
        window_lats[i] <- round((window_center[2] + round(cell_size*intervals[i],1)), digits = 2)
        window_longs[i] <- round((window_center[1] + round(cell_size*intervals[i],1)), digits = 2)
    }
    window_matrix_lats <- rep(window_longs,times = n)
    dim(window_matrix_lats) <- c(n,n)
    window_matrix[,,1] <- window_matrix_lats
    window_matrix_longs <- rep(window_lats, each = n)
    dim(window_matrix_longs) <- c(n,n)
    window_matrix[,,2] <- window_matrix_longs
    return(window_matrix) 
}


match_indices_to_coordinates <- function(spatial_coordinates, center_longitudes, center_latitudes, n)
{
    window_matrix = -1*array(1, dim = c(n,n,4))
    location_indices <- seq(1,length(center_longitudes))
    for(i in 1:n)
    {
        for(j in 1:n)
        {
            long = spatial_coordinates[i,j,1]
            lat = spatial_coordinates[i,j,2]
            long_tf = (center_longitudes == long)
            lat_tf = (center_latitudes == lat)
            window_matrix[i,j,1] = long
            window_matrix[i,j,2] = lat
            long_lat_tf <- (long_tf & lat_tf)
            value_sum = sum(long_lat_tf)
            values = location_indices[long_lat_tf]
            if(value_sum != 0)
            {
                window_matrix[i,j,3] = as.integer(values)
                window_matrix[i,j,4] = 1.
            }
        }
    }
    return(window_matrix)
}


return_window_matrix <- function(location_index, center_longitudes, center_latitudes, cell_size, n)
{

    window_center <- c(center_longitudes[location_index],center_latitudes[location_index])
    spatial_coordinates <- populate_spatial_coordinates(window_center, cell_size, n)
    window_matrix <- match_indices_to_coordinates(spatial_coordinates, center_longitudes, center_latitudes, n)
    return(window_matrix)
}


return_yearly_maxima_window_matrix_with_frechet_transformation <- function(location_index, center_longitudes,
                                                                           center_latitudes, cell_size, n, 
                                                                           residuals_type)
{
    np <- import("numpy")
    masked_nl_evaluate_folder <- paste((strsplit(getwd(), "/ncs/RedSea")[[1]])[1], "masked_neural_likelihood/evaluate_nn", sep = "/")
    yearly_matrix <- np$load(paste(paste(paste(masked_nl_evaluate_folder, "gev_to_frechet/frechet_data/unique_frechet_transformed_yearly", sep = "/"),
                                  residuals_type, sep = "_"), "maxima_one_tenth.npy", sep = "_"))
    window_matrix <- return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    total_years <- 31
    yearly_window <- array(0, dim = c(n,n,total_years))
    mask <- array(0, dim = c(n,n))
    for(i in 1:n)
    {
        for(j in 1:n)
        {
            idx <- as.integer(window_matrix[i,j,3])
            if(idx == -1)
            {
                yearly_window[i,j,] = NA
            }
            else
            {
                values <- yearly_matrix[idx,]
                dim(values) <- c(total_years)
                yearly_window[i,j,] <- values
                mask[i,j] <- window_matrix[i,j,4]
            }
        }
    }
    return(list(yearly_window, mask))
}