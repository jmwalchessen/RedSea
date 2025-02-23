library(reticulate)

masks_file <- "data/one_tenth/15_by_15/masks/flattened_boundary_masks.npy"
np <- import("numpy")
masks <- np$load(masks_file)

produce_square_window_coordinates <- function(n, cell_size)
{
    window_longs <- seq(.1,(n*cell_size), cell_size)
    window_lats <- seq(.1, (n*cell_size), cell_size)
    window_matrix <- array(NA, dim = c(n,n,2))
    for(i in 1:n)
    {
        for(j in 1:n)
        {
            window_matrix[i,j,1] <- window_longs[j]
            window_matrix[i,j,2] <- window_lats[i]
        }
    }
    return(window_matrix)
}

produce_spatial_coordinates_from_mask <- function(mask, window_matrix)
{
    spatial_coordinates <- array(NA, dim = c(sum(mask),2))
    n <- dim(window_matrix)[1]
    mask_counter <- 0
    for(i in 1:n)
    {
        for(j in 1:n)
        {
            if(mask[(i-1)*n+j] == 1)
            {   
                mask_counter <- mask_counter+1
                long <- window_matrix[i,j,1]
                lat <- window_matrix[i,j,2]
                spatial_coordinates[mask_counter,] <- c(long,lat)
            }
        }
    }
    return(spatial_coordinates)
}

produce_mask_spatial_coordinates <- function(masks, n, cell_size, filename)
{
    window_matrix <- produce_square_window_coordinates(n, cell_size)
    spatial_coords_list <- list()
    number_of_masks <- dim(masks)[1]
    for(i in 1:number_of_masks)
    {
        spatial_coords_list[[i]] <- produce_spatial_coordinates_from_mask(masks[i,], window_matrix)
    }
    saveRDS(spatial_coords_list, file=filename)
}

n <- 15
cell_size <- .1
filename <- "data/one_tenth/15_by_15/masks/boundary_masks_spatial_coordinates.RData"
produce_mask_spatial_coordinates(masks, n, cell_size, filename)

