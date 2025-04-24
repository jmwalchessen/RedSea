library(dbscan)
library("parallel")
library("reticulate")
library(SpatialExtremes)
library(R.utils)
source("process_red_sea_data.R")

produce_mask <- function(observed_indices, n)
{
    mask <- array(0, dim = c((n**2)))
    mask[observed_indices] <- rep(1, length(observed_indices))
    return(mask)
}

flatten_matrix <- function(twodmatrix, n)
{
  onedarray <- c()
  for(i in 1:n)
  {
    onedarray <- c(onedarray, twodmatrix[i,])
  }
  return(onedarray)
}

located_neighboring_pixels <- function(observed_spatial_grid, k, key_location)
{
  m <- dim(observed_spatial_grid)[1]
  if(k == m)
  {
    id_matrix <- 1:m
  }
  else {
    knn <- kNN(observed_spatial_grid, k = k, query = key_location)
    id_matrix <- as.matrix(knn$id)
    print(id_matrix)
  }
  return(id_matrix)
}

lcs_per_pixel <- function(observed_spatial_grid, observations, k, key_location,
                          cov_mod, nugget, range, smooth, nrep)
{
    id_matrix <- located_neighboring_pixels(observed_spatial_grid, k, key_location)
    cond_data <- observations[id_matrix]
    print(log(cond_data))
    cond_coord <- observed_spatial_grid[id_matrix,]
    print(cond_coord)
    output <- SpatialExtremes::condrmaxstab(nrep, coord = key_location,
              cond.coord = cond_coord,
              cond.data = cond_data,
              cov.mod = cov_mod, 
              nugget = nugget, 
              range = range,
              smooth = smooth,
              burnin = 1000)
    condsim <- output$sim
}

interruptor <- function(FUN,args, time.limit, ALTFUN){

  results <- 
    tryCatch({
      withTimeout({FUN(args)}, timeout=time.limit)
    }, error = function(e){
      if(grepl("reached elapsed time limit",e$message))
        ALTFUN(args) else
          paste(e$message,"EXTRACTERROR")
      })

  #if(grepl("EXTRACTERROR",results)){
    #print(gsub("EXTRACTERROR","",results))
    #results <- array(1,args$nrep)
  #} 

  return(results)
} 

alternative_lcs_per_pixel_via_mask <- function(argsList)
{
    return(array(NA, dim = c(1, argsList$nrep)))
}

produce_lcs_per_pixel_via_mask <- function(argsList)
{
    n <- argsList$n
    range <- as.numeric(argsList$range)
    smooth <- argsList$smooth
    nugget <- argsList$nugget
    cov_mod <- argsList$cov_mod
    mask_file_name <- argsList$mask_file_name
    ref_image_name <- argsList$ref_image_name
    neighbors <- argsList$neighbors
    nrep <- argsList$nrep
    missing_index <- argsList$missing_index

    np <- import("numpy")
    s1 <- s2 <- seq(.1, 2., length.out = n)
    s <- cbind(s1, s2)
    spatial_grid <- expand.grid(s1 = s1, 
                  s2 = s2)
    mask <- np$load(mask_file_name)
    ref_image <- exp(np$load(ref_image_name))
    ref_image <- flatten_matrix(ref_image, n)
    mask <- flatten_matrix(mask, n)
    observed_indices <- (1:n**2)[mask == 1]
    print(observed_indices)
    observed_spatial_grid <- spatial_grid[observed_indices,]
    observations <- ref_image[observed_indices]
    unobserved_indices <- (1:n**2)[-observed_indices]
    unobserved_observations <- ref_image[unobserved_indices]
    unobserved_spatial_grid <- spatial_grid[unobserved_indices,]
    key_location <- spatial_grid[missing_index,]
    print(key_location)
    condsim <- lcs_per_pixel(observed_spatial_grid, observations, neighbors,
                             key_location, cov_mod, nugget, range, smooth, nrep)
    return(condsim)
}


produce_lcs_per_pixel_via_mask_interrupted <- function(n, range, smooth, nugget, cov_mod, mask_file_name, ref_image_name,
                                                          neighbors, nrep, missing_index)
{
    arglist <- list(n = n, range = range, smooth = smooth, nugget = nugget, cov_mod = cov_mod,
                    mask_file_name = mask_file_name, ref_image_name = ref_image_name,
                    neighbors = neighbors, nrep = nrep, missing_index = missing_index)
    x <- interruptor(FUN = produce_lcs_per_pixel_via_mask, args = arglist, time.limit = 60, ALTFUN = alternative_lcs_per_pixel_via_mask)
    return(x)
}



produce_local_conditional_simulation_for_multiple_pixels <- function(indices, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, condsim_file_name)
{
  for(missing_index in indices)
  {
    print(missing_index)
    y <- produce_lcs_per_pixel_via_mask_interrupted(n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                   ref_image_name, neighbors, nrep, missing_index)
    current_condsim_file <- paste(paste(condsim_file_name, as.character(missing_index), sep = "_"), "npy", sep = ".")
    np <- import("numpy")
    np$save(current_condsim_file, y)
  }
}

#global mask is (1000,4379)
apply_global_mask <- function(window_matrix, global_mask, boundary_mask, n)
{ 
    mask <- array(0, dim = c(n,n))
    for(i in 1:n)
    {
        for(j in 1:n)
        {
            location_index <- as.integer(window_matrix[i,j,3])
            if(location_index != -1)
            {
                mask[i,j] <- as.numeric(as.integer(global_mask[location_index]) & as.integer(boundary_mask[i,j]))
            }
        }
    }
    return(mask)
}

produce_global_mask <- function(window_matrix, global_mask, n)
{
  mask <- array(0, dim = c(n,n))
  for(i in 1:n)
    {
        for(j in 1:n)
        {
            location_index <- as.integer(window_matrix[i,j,3])
            if(location_index != -1)
            {
                mask[i,j] <- global_mask[location_index]
            }
        }
    }
    mask <- t(mask)
    return(mask)
}

combine_mask <- function(gb_mask, boundary_mask, n)
{
  mask <- array(0, c(n,n))
  for(i in 1:n)
  {
    for(j in 1:n)
    {
      mask[i,j] <- as.numeric(gb_mask[i,j] & boundary_mask[i,j])
    }
  }
  return(mask)
}

return_missing_interior_indices <- function(mask, boundary_mask, n)
{
  indices <- c()
  for(i in 1:n)
  {
    for(j in 1:n)
    {
      if((mask[i,j] == 0) & (boundary_mask[i,j] == 1))
      {
        indices <- c(indices, (i-1)*n+j)
      }
    }
  }
  return(indices)
}


return_missing_indices <- function(mask, n)
{
  indices <- c()
  for(i in 1:n)
  {
    for(j in 1:n)
    {
      if((mask[i,j] == 0))
      {
        indices <- c(indices, (i-1)*n+j)
      }
    }
  }
  return(indices)
}

produce_full_mean_local_conditional_simulation_per_location_index_with_variables <- function(location_index)
{ 
    np <- import("numpy")
    n <- 20
    cell_size <- .1
    nugget <- 1e-1
    nrep <- 500
    neighbors <- 7
    cov_mod <- "brown"
    NCS_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    residuals_type <- "residuals2"
    center_longitudes <- np$load(paste(NCS_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes  <-  np$load(paste(NCS_RS_folder, "data/center_latitudes.npy", sep = "/"))
    all_boundary_masks <- np$load(paste(NCS_RS_folder, "data/all_boundary_masks.npy", sep = "/"))
    global_mask <- np$load(paste(NCS_RS_folder, "data/global_mask_0.05.npy", sep = "/"))
    window_matrix <- return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima <- np$load(paste(NCS_RS_folder, "data/frechet_transformed_year_0_maxima_all_locations.npy", sep = "/"))
    maxima <- maxima[,,location_index]
    boundary_mask <- all_boundary_masks[location_index,,]
    gb <- produce_global_mask(window_matrix, global_mask, n)
    mask <- combine_mask(gb, boundary_mask, n)
    RS_folder <- (strsplit(getwd(), "/ncs/RedSea")[[1]])[1]
    nl_estimates_file <- paste(RS_folder, "masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy", sep = "/")
    mean_nl_estimates <- np$load(nl_estimates_file)
    range <- mean_nl_estimates[location_index,1]
    smooth <- mean_nl_estimates[location_index,2]
    indices <- return_missing_interior_indices(mask, boundary_mask, n)
    print(indices)
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima))
    condsim_file_name <- "univariate_lcs_nugget_1e1_500"
    current_condsim_file_name <- paste(paste(paste("data/univariate/full_mean/location_index", sep = "/"),
                                                    as.character(location_index-1), sep = "_"), condsim_file_name,
                                                    sep = "/")
    produce_local_conditional_simulation_for_multiple_pixels(indices, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, current_condsim_file_name)
}


produce_fixed_smooth_local_conditional_simulation_per_location_index_with_variables <- function(location_index, smooth)
{ 
    np <- import("numpy")
    n <- 20
    cell_size <- .1
    range <- 1.
    smooth <- 1.
    nugget <- 1e-5
    nrep <- 500
    neighbors <- 7
    cov_mod <- "brown"
    NCS_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    residuals_type <- "residuals2"
    center_longitudes <- np$load(paste(NCS_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes <- np$load(paste(NCS_RS_folder, "data/center_latitudes.npy", sep = "/"))
    all_boundary_masks <- np$load(paste(NCS_RS_folder, "data/all_boundary_masks.npy", sep = "/"))
    global_mask <- np$load(paste(NCS_RS_folder, "data/global_mask_0.05.npy", sep = "/"))
    window_matrix <- return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    mask <- apply_global_mask(window_matrix, global_mask, all_boundary_masks, n)
    maxima_and_mask <- return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                           center_latitudes, cell_size, n, 
                                                                           residuals_type)
    maxima <- maxima_and_mask[[1]]
    boundary_mask <- maxima_and_mask[[2]]
    RS_folder <- (strsplit(getwd(), "/ncs/RedSea")[[1]])[1]
    nl_estimates_file <- paste(paste(paste(RS_folder, 
                              "masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth", sep = "/"),
                              "1.0", sep = "_"), "npy", sep = ".")
    mean_nl_estimates <- np$load(nl_estimates_file)
    range <- mean_nl_estimates[location_index]
    smooth <- 1.
    indices <- which((mask == 0))
    print(indices)
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima[,,1]))
    condsim_file_name <- paste(paste("univariate_lcs", as.character(smooth), sep = "_"), "nugget_1e5_500", sep = "_")
    current_condsim_file_name <- paste(paste(paste("data/univariate/fixed_smooth/location_index", sep = "/"),
                                                    as.character(location_index), sep = "_"), condsim_file_name,
                                                    sep = "/")
    produce_local_conditional_simulation_for_multiple_pixels(indices, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, current_condsim_file_name)
}

location_index <- 1848
produce_full_mean_local_conditional_simulation_per_location_index_with_variables(location_index)
