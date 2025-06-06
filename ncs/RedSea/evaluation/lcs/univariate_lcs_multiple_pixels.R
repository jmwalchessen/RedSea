library(dbscan)
library("parallel")
library("reticulate")
library(SpatialExtremes)
library(R.utils)
source("process_red_sea_data.R")

produce_bernoulli_mask <- function(p, n)
{
    mask <- rbern(n**2, p)
    dim(mask) <- c(n,n)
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

produce_mask_per_call <- function(p, n, all_boundary_masks, small_location_index)
{
  bmask <- produce_bernoulli_mask(p, n)
  mask <- combine_mask(bmask, all_boundary_masks[small_location_index,,], n)
  return(mask)
}

produce_mask <- function(p, n, all_boundary_masks, small_location_index)
{
  mask <- array(0, dim = c(n,n))
  while(sum(mask) == 0)
  {
    mask <- produce_mask_per_call(p, n, all_boundary_masks, small_location_index)
  }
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
  if(k >= m)
  {
    id_matrix <- 1:m
  }
  else {
    knn <- kNN(observed_spatial_grid, k = k, query = key_location)
    id_matrix <- as.matrix(knn$id)
  }
  return(id_matrix)
}

lcs_per_pixel <- function(observed_spatial_grid, observations, k, key_location,
                          cov_mod, nugget, range, smooth, nrep)
{
    id_matrix <- located_neighboring_pixels(observed_spatial_grid, k, key_location)
    print("id matrix")
    print(id_matrix)
    cond_data <- observations[id_matrix]
    print(log(cond_data))
    cond_coord <- observed_spatial_grid[id_matrix,]
    output <- SpatialExtremes::condrmaxstab(nrep, coord = key_location,
              cond.coord = cond_coord,
              cond.data = cond_data,
              cov.mod = cov_mod, 
              nugget = nugget, 
              range = range,
              smooth = smooth,
              burnin = 1000)
    condsim <- output$sim
    print(log(condsim)[1:5])
    return(condsim)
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
    print(missing_index)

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
    observed_spatial_grid <- spatial_grid[observed_indices,]
    observations <- ref_image[observed_indices]
    unobserved_indices <- (1:n**2)[-observed_indices]
    unobserved_observations <- ref_image[unobserved_indices]
    unobserved_spatial_grid <- spatial_grid[unobserved_indices,]
    key_location <- spatial_grid[missing_index,]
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
    print("interruptor")
    x <- interruptor(FUN = produce_lcs_per_pixel_via_mask, args = arglist, time.limit = 30, ALTFUN = alternative_lcs_per_pixel_via_mask)
    return(x)
}



produce_local_conditional_simulation_for_multiple_pixels <- function(indices, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, condsim_file_name)
{
  for(missing_index in indices)
  {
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

#for year 0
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
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima))
    condsim_file_name <- "univariate_lcs_nugget_1e1_4000"
    eval_folder <- strsplit(getwd(), "/lcs")[1]
    location_folder <- paste(paste(eval_folder, "data/location_index", sep = "/"),
                            as.character(location_index-1), sep = "_")
    print(location_folder)
    current_condsim_file_name <- paste(location_folder, condsim_file_name,
                                                    sep = "/")
    produce_local_conditional_simulation_for_multiple_pixels(indices[240:length(indices)], n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, current_condsim_file_name)
}

produce_full_mean_local_conditional_simulation_cv_study <- function(large_cell_size, small_location_index, large_location_index,
                                                                    mask_number, p_near, p_far)
{
    np <- import("numpy")
    n <- 20
    center_index <- c(211)
    cell_size <- .1
    nugget <- 1e-1
    nrep <- 500
    neighbors <- 7
    cov_mod <- "brown"
    NCS_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    cv_folder <- paste(NCS_RS_folder, "evaluation/cross_validation", sep = "/")
    mask_folder <- paste(paste(paste(paste(cv_folder, "data/cell_size", sep = "/"),
                         as.character(large_cell_size), sep = "_"), "mask", sep = "/"),
                         as.character(mask_number), sep = "")
    residuals_type <- "residuals2"
    center_longitudes <- np$load(paste(NCS_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes  <-  np$load(paste(NCS_RS_folder, "data/center_latitudes.npy", sep = "/"))
    large_center_longitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_longitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    large_center_latitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_latitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    all_boundary_masks <- np$load(paste(NCS_RS_folder, "data/all_boundary_masks.npy", sep = "/"))
    window_matrix <- return_window_matrix(small_location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima <- np$load(paste(NCS_RS_folder, "data/frechet_transformed_year_0_maxima_all_locations.npy", sep = "/"))
    maxima <- maxima[,,small_location_index]
    boundary_mask <- all_boundary_masks[small_location_index,,]
    near_far_mask <- np$load(paste(paste(paste(paste(paste(mask_folder, "near", sep = "/"),
                             as.character(p_near), sep = "_"), "far", sep = "_"), as.character(p_far), sep = "_"),
                             "mask.npy", sep = "_"))
    mask <- combine_mask(near_far_mask, boundary_mask, n)
    RS_folder <- (strsplit(getwd(), "/ncs/RedSea")[[1]])[1]
    nl_estimates_file <- paste(RS_folder, "masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy", sep = "/")
    mean_nl_estimates <- np$load(nl_estimates_file)
    range <- mean_nl_estimates[small_location_index,1]
    smooth <- mean_nl_estimates[small_location_index,2]
    if(smooth == 2.)
    {
      smooth <- 1.99
    }
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima))
    condsim_file_name <- paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1), sep = "_")
    current_condsim_folder <- paste(paste(mask_folder, "mean/location_index", sep = "/"),
                                            as.character(large_location_index), sep = "_")
    current_condsim_file_name <- paste(current_condsim_folder, condsim_file_name, sep = "/")
    mask_file_name <- paste(paste(paste(current_condsim_folder, "mask_year",
                            sep = "/"), as.character(year_index-1), sep = "_"), ".npy", sep = "_")
    np$save(mask_file_name, mask)
    produce_local_conditional_simulation_for_multiple_pixels(center_index, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, current_condsim_file_name)
}


produce_full_mean_lcs_with_changing_mask_cv_study <- function(large_cell_size, small_location_index, large_location_index,
                                                              p, mask_type, year_index)
{
    np <- import("numpy")
    n <- 20
    center_index <- c(211)
    cell_size <- .1
    nugget <- 1e-1
    nrep <- 500
    neighbors <- 7
    cov_mod <- "brown"
    NCS_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    cv_folder <- paste(NCS_RS_folder, "evaluation/cross_validation", sep = "/")
    mask_folder <- paste(paste(paste(cv_folder, "data/cell_size", sep = "/"),
                         as.character(large_cell_size), sep = "_"), mask_type, sep = "/")
    residuals_type <- "residuals2"
    center_longitudes <- np$load(paste(NCS_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes  <-  np$load(paste(NCS_RS_folder, "data/center_latitudes.npy", sep = "/"))
    large_center_longitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_longitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    large_center_latitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_latitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    all_boundary_masks <- np$load(paste(NCS_RS_folder, "data/all_boundary_masks.npy", sep = "/"))
    window_matrix <- return_window_matrix(small_location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima <- np$load(paste(paste(paste(NCS_RS_folder, "data/frechet_transformed_year", sep = "/"), as.character(year_index-1),
                      sep = "_"), "maxima_all_locations.npy", sep = "_"))
    maxima <- maxima[,,small_location_index]
    mask <- produce_mask(p, n, all_boundary_masks, small_location_index)
    RS_folder <- (strsplit(getwd(), "/ncs/RedSea")[[1]])[1]
    nl_estimates_file <- paste(RS_folder, "masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy", sep = "/")
    mean_nl_estimates <- np$load(nl_estimates_file)
    range <- mean_nl_estimates[small_location_index,1]
    smooth <- mean_nl_estimates[small_location_index,2]
    if(smooth == 2.)
    {
      smooth <- 1.99
    }
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima))
    condsim_file_name <- paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1), sep = "_")
    current_condsim_folder <- paste(paste(mask_folder, "mean/location_index", sep = "/"),
                                            as.character(large_location_index-1), sep = "_")
    current_condsim_file_name <- paste(current_condsim_folder, condsim_file_name,
                                                    sep = "/")
    mask_file_name <- paste(paste(paste(current_condsim_folder, "mask_year",
                            sep = "/"), as.character(year_index-1), sep = "_"), ".npy", sep = "_")
    np$save(mask_file_name, mask)
    ifelse(!dir.exists(file.path(current_condsim_folder)),
        dir.create(file.path(current_condsim_folder)),
        "Directory Exists")
    produce_local_conditional_simulation_for_multiple_pixels(center_index, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, current_condsim_file_name)
}


produce_global_mean_lcs_with_changing_mask_cv_study <- function(large_cell_size, small_location_index, large_location_index,
                                                              p, mask_type, year_index)
{
    np <- import("numpy")
    n <- 20
    center_index <- c(211)
    cell_size <- .1
    nugget <- 1e-1
    nrep <- 500
    neighbors <- 7
    cov_mod <- "brown"
    NCS_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    cv_folder <- paste(NCS_RS_folder, "evaluation/cross_validation", sep = "/")
    mask_folder <- paste(paste(paste(cv_folder, "data/cell_size", sep = "/"),
                         as.character(large_cell_size), sep = "_"), mask_type, sep = "/")
    residuals_type <- "residuals2"
    center_longitudes <- np$load(paste(NCS_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes  <-  np$load(paste(NCS_RS_folder, "data/center_latitudes.npy", sep = "/"))
    large_center_longitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_longitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    large_center_latitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_latitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    all_boundary_masks <- np$load(paste(NCS_RS_folder, "data/all_boundary_masks.npy", sep = "/"))
    window_matrix <- return_window_matrix(small_location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima <- np$load(paste(paste(paste(NCS_RS_folder, "data/frechet_transformed_year", sep = "/"), as.character(year_index-1),
                      sep = "_"), "maxima_all_locations.npy", sep = "_"))
    maxima <- maxima[,,small_location_index]
    mask <- produce_mask(p, n, all_boundary_masks, small_location_index)
    RS_folder <- (strsplit(getwd(), "/ncs/RedSea")[[1]])[1]
    nl_estimates_file <- paste(RS_folder, "masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy", sep = "/")
    mean_nl_estimates <- np$load(nl_estimates_file)
    range <- mean(mean_nl_estimates[,1])
    smooth <- mean(mean_nl_estimates[,2])
    print(range)
    print(smooth)
    if(smooth == 2.)
    {
      smooth <- 1.99
    }
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima))
    condsim_file_name <- paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1), sep = "_")
    current_condsim_folder <- paste(paste(mask_folder, "global_mean/location_index", sep = "/"),
                                            as.character(large_location_index-1), sep = "_")
    current_condsim_file_name <- paste(current_condsim_folder, condsim_file_name,
                                                    sep = "/")
    mask_file_name <- paste(paste(paste(current_condsim_folder, "mask_year",
                            sep = "/"), as.character(year_index-1), sep = "_"), ".npy", sep = "_")
    np$save(mask_file_name, mask)
    ifelse(!dir.exists(file.path(current_condsim_folder)),
        dir.create(file.path(current_condsim_folder)),
        "Directory Exists")
    produce_local_conditional_simulation_for_multiple_pixels(center_index, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, current_condsim_file_name)
}

produce_fixed_smooth_local_conditional_simulation_cv_study <- function(large_cell_size, small_location_index, large_location_index,
                                                                    mask_number, p_near, p_far, alpha, mask_type, year_index)
{
    np <- import("numpy")
    n <- 20
    smooth <- alpha
    center_index <- c(211)
    cell_size <- .1
    nugget <- 1e-1
    nrep <- 500
    neighbors <- 7
    cov_mod <- "brown"
    NCS_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    cv_folder <- paste(NCS_RS_folder, "evaluation/cross_validation", sep = "/")
    mask_folder <- paste(paste(paste(paste(cv_folder, "data/cell_size", sep = "/"),
                         as.character(large_cell_size), sep = "_"), "mask", sep = "/"),
                         as.character(mask_number), sep = "")
    residuals_type <- "residuals2"
    center_longitudes <- np$load(paste(NCS_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes  <-  np$load(paste(NCS_RS_folder, "data/center_latitudes.npy", sep = "/"))
    large_center_longitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_longitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    large_center_latitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_latitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    all_boundary_masks <- np$load(paste(NCS_RS_folder, "data/all_boundary_masks.npy", sep = "/"))
    window_matrix <- return_window_matrix(small_location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima <- np$load(paste(NCS_RS_folder, "data/frechet_transformed_year_0_maxima_all_locations.npy", sep = "/"))
    maxima <- maxima[,,small_location_index]
    boundary_mask <- all_boundary_masks[small_location_index,,]
    near_far_mask <- np$load(paste(paste(paste(paste(paste(mask_folder, "near", sep = "/"),
                             as.character(p_near), sep = "_"), "far", sep = "_"), as.character(p_far), sep = "_"),
                             "mask.npy", sep = "_"))
    mask <- combine_mask(near_far_mask, boundary_mask, n)
    RS_folder <- (strsplit(getwd(), "/ncs/RedSea")[[1]])[1]
    nl_estimates_file <- paste(paste(paste(RS_folder, "masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth",
                               sep = "/"), as.character(alpha), sep = "_"), "npy", sep = ".")
    nl_estimates <- np$load(nl_estimates_file)
    range <- mean(nl_estimates[small_location_index,])
    if(smooth == 2.)
    {
      smooth <- 1.99
    }
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima))
    condsim_file_name <- paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1), sep = "_")
    current_condsim_folder <- paste(paste(paste(paste(mask_folder, "fixed/alpha", sep = "/"), as.character(alpha), sep = "_"),
                                             "location_index", sep = "/"), as.character(large_location_index), sep = "_")
    current_condsim_file_name <- paste(current_condsim_folder, condsim_file_name, sep = "/")
    mask_file_name <- paste(paste(paste(current_condsim_folder, "mask_year",
                            sep = "/"), as.character(year_index-1), sep = "_"), ".npy", sep = "_")
    np$save(mask_file_name, mask)
    produce_local_conditional_simulation_for_multiple_pixels(center_index, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, current_condsim_file_name)
}



produce_fixed_smooth_lcs_with_changing_mask_cv_study <- function(large_cell_size, small_location_index,
                                                                 large_location_index, p, mask_type, year_index)
{
    np <- import("numpy")
    n <- 20
    smooth <- alpha
    center_index <- c(211)
    cell_size <- .1
    nugget <- 1e-1
    nrep <- 500
    neighbors <- 7
    cov_mod <- "brown"
    NCS_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    cv_folder <- paste(NCS_RS_folder, "evaluation/cross_validation", sep = "/")
    mask_folder <- paste(paste(paste(cv_folder, "data/cell_size", sep = "/"),
                         as.character(large_cell_size), sep = "_"), mask_type, sep = "/")
    residuals_type <- "residuals2"
    center_longitudes <- np$load(paste(NCS_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes  <-  np$load(paste(NCS_RS_folder, "data/center_latitudes.npy", sep = "/"))
    large_center_longitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_longitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    large_center_latitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_latitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    all_boundary_masks <- np$load(paste(NCS_RS_folder, "data/all_boundary_masks.npy", sep = "/"))
    window_matrix <- return_window_matrix(small_location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima <- np$load(paste(paste(paste(NCS_RS_folder, "data/frechet_transformed_year", sep = "/",), as.character(year_index-1),
                      sep = "_"), "maxima_all_locations.npy", sep = "_"))
    maxima <- maxima[,,small_location_index]
    mask <- produce_mask(p, n, all_boundary_masks, small_location_index)
    RS_folder <- (strsplit(getwd(), "/ncs/RedSea")[[1]])[1]
    nl_estimates_file <- paste(paste(paste(RS_folder, "masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth",
                               sep = "/"), as.character(alpha), sep = "_"), "npy", sep = ".")
    nl_estimates <- np$load(nl_estimates_file)
    range <- mean(nl_estimates[small_location_index,])

    if(smooth == 2.)
    {
      smooth <- 1.99
    }
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima))
    condsim_file_name <- paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1), sep = "_")
    current_condsim_folder <- paste(paste(paste(paste(mask_folder, "fixed/alpha", sep = "/"), as.character(alpha), sep = "_"),
                                             "location_index", sep = "/"), as.character(large_location_index-1), sep = "_")
    mask_file_name <- paste(paste(paste(current_condsim_folder, "mask_year",
                            sep = "/"), as.character(year_index-1), sep = "_"), ".npy", sep = "_")
    np$save(mask_file_name, mask)
    produce_local_conditional_simulation_for_multiple_pixels(center_index, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, current_condsim_file_name)
}



produce_fixed_smooth_lcs_with_changing_mask_cv_study_1_alpha <- function(large_cell_size, small_location_index,
                                                                 large_location_index, p, mask_type, year_index)
{
    alpha <- 1.
    smooth <- alpha
    np <- import("numpy")
    n <- 20
    smooth <- alpha
    center_index <- c(211)
    cell_size <- .1
    nugget <- 1e-1
    nrep <- 500
    neighbors <- 7
    cov_mod <- "brown"
    NCS_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    cv_folder <- paste(NCS_RS_folder, "evaluation/cross_validation", sep = "/")
    mask_folder <- paste(paste(paste(cv_folder, "data/cell_size", sep = "/"),
                         as.character(large_cell_size), sep = "_"), mask_type, sep = "/")
    residuals_type <- "residuals2"
    center_longitudes <- np$load(paste(NCS_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes  <-  np$load(paste(NCS_RS_folder, "data/center_latitudes.npy", sep = "/"))
    large_center_longitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_longitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    large_center_latitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_latitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    all_boundary_masks <- np$load(paste(NCS_RS_folder, "data/all_boundary_masks.npy", sep = "/"))
    window_matrix <- return_window_matrix(small_location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima <- np$load(paste(paste(paste(NCS_RS_folder, "data/frechet_transformed_year", sep = "/"), as.character(year_index-1), sep = "_"),
                      "maxima_all_locations.npy", sep = "_"))
    maxima <- maxima[,,small_location_index]
    mask <- produce_mask(p, n, all_boundary_masks, small_location_index)
    RS_folder <- (strsplit(getwd(), "/ncs/RedSea")[[1]])[1]
    nl_estimates_file <- paste(paste(paste(RS_folder, "masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth",
                               sep = "/"), "1.0", sep = "_"), "npy", sep = ".")
    nl_estimates <- np$load(nl_estimates_file)
    range <- mean(nl_estimates[small_location_index,])
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima))
    condsim_file_name <- paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1), sep = "_")
    current_condsim_folder <- paste(paste(paste(paste(mask_folder, "fixed/alpha", sep = "/"), "1.0", sep = "_"),
                                             "location_index", sep = "/"), as.character(large_location_index-1), sep = "_")
    current_condsim_file_name <- paste(current_condsim_folder, condsim_file_name, sep = "/")
    mask_file_name <- paste(paste(paste(current_condsim_folder, "mask_year",
                            sep = "/"), as.character(year_index-1), sep = "_"), ".npy", sep = "_")
    np$save(mask_file_name, mask)
    produce_local_conditional_simulation_for_multiple_pixels(center_index, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, current_condsim_file_name)
}



produce_fixed_smooth_lcs_with_changing_mask_cv_study <- function(large_cell_size, small_location_index,
                                                                 large_location_index, p, mask_type, smooth,
                                                                 year_index)
{
    np <- import("numpy")
    n <- 20
    smooth <- alpha
    center_index <- c(211)
    cell_size <- .1
    nugget <- 1e-1
    nrep <- 500
    neighbors <- 7
    cov_mod <- "brown"
    NCS_RS_folder <- (strsplit(getwd(), "/evaluation")[[1]])[1]
    cv_folder <- paste(NCS_RS_folder, "evaluation/cross_validation", sep = "/")
    mask_folder <- paste(paste(paste(cv_folder, "data/cell_size", sep = "/"),
                         as.character(large_cell_size), sep = "_"), mask_type, sep = "/")
    residuals_type <- "residuals2"
    center_longitudes <- np$load(paste(NCS_RS_folder, "data/center_longitudes.npy", sep = "/"))
    center_latitudes  <-  np$load(paste(NCS_RS_folder, "data/center_latitudes.npy", sep = "/"))
    large_center_longitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_longitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    large_center_latitudes <- np$load(paste(paste(paste(NCS_RS_folder, "data/center_latitudes", sep = "/"), as.character(large_cell_size),
                                      sep = "_"), "cell_size.npy", sep = "_"))
    all_boundary_masks <- np$load(paste(NCS_RS_folder, "data/all_boundary_masks.npy", sep = "/"))
    window_matrix <- return_window_matrix(small_location_index, center_longitudes, center_latitudes, cell_size, n)
    maxima <- np$load(paste(paste(paste(NCS_RS_folder, "data/frechet_transformed_year", sep = "/"), as.character(year_index-1), sep = "_"),
                      "maxima_all_locations.npy", sep = "_"))
    maxima <- maxima[,,small_location_index]
    mask <- produce_mask(p, n, all_boundary_masks, small_location_index)
    RS_folder <- (strsplit(getwd(), "/ncs/RedSea")[[1]])[1]
    nl_estimates_file <- paste(paste(paste(RS_folder, "masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth",
                               sep = "/"), as.character(alpha), sep = "_"), "npy", sep = ".")
    nl_estimates <- np$load(nl_estimates_file)
    range <- mean(nl_estimates[small_location_index,])

    if(smooth == 2.)
    {
      smooth <- 1.99
    }
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima))
    condsim_file_name <- paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1), sep = "_")
    current_condsim_folder <- paste(paste(paste(paste(mask_folder, "fixed/alpha", sep = "/"), as.character(alpha), sep = "_"),
                                             "location_index", sep = "/"), as.character(large_location_index-1), sep = "_")
    mask_file_name <- paste(paste(paste(current_condsim_folder, "mask_year",
                            sep = "/"), as.character(year_index-1), sep = "_"), ".npy", sep = "_")
    np$save(mask_file_name, mask)
    current_condsim_file_name <- paste(current_condsim_folder, condsim_file_name, sep = "/")
    produce_local_conditional_simulation_for_multiple_pixels(center_index, n, range, smooth, nugget, cov_mod, mask_file_name,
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
    boundary_mask <- all_boundary_masks[location_index,,]
    RS_folder <- (strsplit(getwd(), "/ncs/RedSea")[[1]])[1]
    nl_estimates_file <- paste(paste(paste(RS_folder, 
                              "masked_neural_likelihood/evaluate_nn/data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth", sep = "/"),
                              as.character(alpha), sep = "_"), "npy", sep = ".")
    mean_nl_estimates <- np$load(nl_estimates_file)
    range <- mean_nl_estimates[small_location_index]
    smooth <- 1.
    indices <- which((mask == 0))
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima[,,1]))
    condsim_file_name <- paste(paste("univariate_lcs", as.character(smooth), sep = "_"), "nugget_1e5_500", sep = "_")
    current_condsim_file_name <- paste(paste(paste("data/univariate/fixed_smooth/location_index", sep = "/"),
                                                    as.character(large_location_index-1), sep = "_"), condsim_file_name,
                                                    sep = "/")
    produce_local_conditional_simulation_for_multiple_pixels(indices, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                             ref_image_name, neighbors, nrep, current_condsim_file_name)
}



produce_full_mean_local_conditional_simulation_cv_study_with_variables <- function(mask_number, p_near, p_far)
{

    large_cell_size <- .3
    np <- import("numpy")
    eval_folder <- (strsplit(getwd(), "/lcs")[[1]])[1]
    small_to_large_locations <- np$load(paste(eval_folder, "cross_validation/data/large_small_.3_.1.npy", sep = "/"))
    number_of_locations <- dim(small_to_large_locations)[1]

    for(i in 407:number_of_locations)
    {
      large_location_index <- (small_to_large_locations[i,3]+1)
      small_location_index <- i

      if((large_location_index != 101))
      {
        produce_full_mean_local_conditional_simulation_cv_study(large_cell_size, small_location_index,
                                                            large_location_index, mask_number, p_near, p_far)
      }
    }
}


produce_full_mean_lcs_cv_study_with_changing_mask_and_variables <- function(p, mask_type, year_indices)
{

    large_cell_size <- .3
    np <- import("numpy")
    eval_folder <- (strsplit(getwd(), "/lcs")[[1]])[1]
    small_to_large_locations <- np$load(paste(eval_folder, "cross_validation/data/large_small_.3_.1.npy", sep = "/"))
    number_of_locations <- dim(small_to_large_locations)[1]

    for(i in 437:number_of_locations)
    {
      print(i)
      large_location_index <- i
      print(large_location_index)
      small_location_index <- (small_to_large_locations[i,3]+1)
      print(small_location_index)
      if(small_location_index != 0)
      {
        current_condsim_folder <- paste(paste(paste(paste(paste("data/cell_size", as.character(large_cell_size), sep = "_"),
                                  mask_type, sep = "/"), "mean", sep = "/"), "location_index",
                                  sep = "/"), as.character(large_location_index-1), sep = "_")
        cv_folder <- paste((strsplit(getwd(), "/lcs"))[1], "cross_validation", sep = "/")
        current_condsim_folder <- paste(cv_folder, current_condsim_folder, sep = "/")
        ifelse(!dir.exists(file.path(current_condsim_folder)),
                dir.create(file.path(current_condsim_folder)),
                "Directory Exists")
        for(year_index in year_indices)
        {
          produce_full_mean_lcs_with_changing_mask_cv_study(large_cell_size, small_location_index,
                                                          large_location_index, p, mask_type,
                                                          year_index)
        }
      }
    }
}

produce_fixed_smooth_local_conditional_simulation_cv_study_with_variables <- function(alpha, masked_number,
                                                                                      p_near, p_far)
{

    large_cell_size <- .3
    np <- import("numpy")
    eval_folder <- (strsplit(getwd(), "/lcs")[[1]])[1]
    small_to_large_locations <- np$load(paste(eval_folder, "cross_validation/data/large_small_.3_.1.npy", sep = "/"))
    number_of_locations <- dim(small_to_large_locations)[1]

    for(i in 324:number_of_locations)
    {
      print("fixed smooth")
      print(i)
      large_location_index <- i
      small_location_index <- (small_to_large_locations[i,3]+1)
      print(large_location_index)
      if((small_location_index != 0))
      {
        current_condsim_folder <- paste(paste(paste(paste(paste(paste("data/cell_size", as.character(large_cell_size), sep = "_"),
                                  mask_type, sep = "/"), "fixed/alpha", sep = "/"), as.character(alpha), sep = "_"), "location_index",
                                  sep = "/"), as.character(large_location_index-1), sep = "_")
        cv_folder <- paste((strsplit(getwd(), "/lcs"))[1], "cross_validation", sep = "/")
        current_condsim_folder <- paste(cv_folder, current_condsim_folder, sep = "/")
        ifelse(!dir.exists(file.path(current_condsim_folder)),
                dir.create(file.path(current_condsim_folder)),
                "Directory Exists")
        condsim_file_name <- "univariate_lcs_nugget_1e1_500_211.npy"
        current_condsim_folder <- paste(paste(paste(paste(paste(paste("data/cell_size", as.character(large_cell_size), sep = "_"),
                                  mask_type, sep = "/"), "fixed/alpha", sep = "/"), as.character(alpha), sep = "_"), "location_index",
                                  sep = "/"), as.character(large_location_index-1), sep = "_")
        current_condsim_file_name <- paste(current_condsim_folder, condsim_file_name, sep = "/")
        if(file.exists(current_condsim_file_name) == FALSE)
        {
          produce_fixed_smooth_local_conditional_simulation_cv_study(large_cell_size, small_location_index,
                                                            large_location_index, mask_number, p_near, p_far,
                                                            alpha)
        }
      }
    }
}





produce_fixed_smooth_lcs_cv_study_with_changing_mask_and_variables <- function(alpha, mask_type, p, year_indices)
{

    large_cell_size <- .3
    np <- import("numpy")
    eval_folder <- (strsplit(getwd(), "/lcs")[[1]])[1]
    small_to_large_locations <- np$load(paste(eval_folder, "cross_validation/data/large_small_.3_.1.npy", sep = "/"))
    number_of_locations <- dim(small_to_large_locations)[1]
  
    for(i in 436:number_of_locations)
    {
      print(i)
      large_location_index <- i
      small_location_index <- (small_to_large_locations[i,3]+1)
      print(large_location_index)
      current_condsim_folder <- paste(paste(paste(paste(paste(paste("data/cell_size", as.character(large_cell_size), sep = "_"),
                                  mask_type, sep = "/"), "fixed/alpha", sep = "/"), as.character(alpha), sep = "_"), "location_index",
                                  sep = "/"), as.character(large_location_index-1), sep = "_")
      cv_folder <- paste((strsplit(getwd(), "/lcs"))[1], "cross_validation", sep = "/")
      current_condsim_folder <- paste(cv_folder, current_condsim_folder, sep = "/")
      ifelse(!dir.exists(file.path(current_condsim_folder)),
        dir.create(file.path(current_condsim_folder)),
        "Directory Exists")
      if((small_location_index != 0))
      {
        for(year_index in year_indices)
        {
          condsim_file_name <- paste(paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1), sep = "_"),
                              "211.npy", sep = "_")
          current_condsim_file_name <- paste(current_condsim_folder, condsim_file_name, sep = "/")
          produce_fixed_smooth_lcs_with_changing_mask_cv_study(large_cell_size, small_location_index,
                                                               large_location_index, p, mask_type, alpha,
                                                               year_index)
        }
        }
    }
  }

produce_single_fixed_smooth_lcs_cv_study_with_variables <- function(large_location_index, alpha, mask_type, p, year_index)
{
    
    large_cell_size <- .3
    current_condsim_folder <- paste(paste(paste(paste(paste(paste("data/cell_size", as.character(large_cell_size), sep = "_"),
                                  mask_type, sep = "/"), "fixed/alpha", sep = "/"), as.character(alpha), sep = "_"), "location_index",
                                  sep = "/"), as.character(large_location_index-1), sep = "_")
    cv_folder <- paste((strsplit(getwd(), "/lcs"))[1], "cross_validation", sep = "/")
    current_condsim_folder <- paste(cv_folder, current_condsim_folder, sep = "/")
    ifelse(!dir.exists(file.path(current_condsim_folder)),
      dir.create(file.path(current_condsim_folder)),
      "Directory Exists")

    condsim_file_name <- paste(paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1), sep = "_"),
                            "211.npy", sep = "_")
    current_condsim_file_name <- paste(current_condsim_folder, condsim_file_name, sep = "/")
    produce_fixed_smooth_lcs_with_changing_mask_cv_study(large_cell_size, small_location_index,
                                                              large_location_index, p, mask_type, alpha,
                                                              year_index)
}

  produce_fixed_smooth_lcs_cv_study_with_changing_mask_and_variables_1_alpha <- function(mask_type, p, year_indices)
{

    alpha <- 1.
    large_cell_size <- .3
    np <- import("numpy")
    eval_folder <- (strsplit(getwd(), "/lcs")[[1]])[1]
    small_to_large_locations <- np$load(paste(eval_folder, "cross_validation/data/large_small_.3_.1.npy", sep = "/"))
    number_of_locations <- dim(small_to_large_locations)[1]
  
    for(i in 489:number_of_locations)
    {
      print(i)
      large_location_index <- i
      small_location_index <- (small_to_large_locations[i,3]+1)
      print(large_location_index)
      current_condsim_folder <- paste(paste(paste(paste(paste(paste("data/cell_size", as.character(large_cell_size), sep = "_"),
                                  mask_type, sep = "/"), "fixed/alpha", sep = "/"), "1.0", sep = "_"), "location_index",
                                  sep = "/"), as.character(large_location_index-1), sep = "_")
      cv_folder <- paste((strsplit(getwd(), "/lcs"))[1], "cross_validation", sep = "/")
      current_condsim_folder <- paste(cv_folder, current_condsim_folder, sep = "/")
      ifelse(!dir.exists(file.path(current_condsim_folder)),
        dir.create(file.path(current_condsim_folder)),
        "Directory Exists")
      if((small_location_index != 0))
      {
        for(year_index in year_indices)
        {
          condsim_file_name <- paste(paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1),
                                   sep = "_"),  "211.npy", sep = "_")
          current_condsim_file <- paste(current_condsim_folder, condsim_file_name, sep = "/")
          produce_fixed_smooth_lcs_with_changing_mask_cv_study_1_alpha(large_cell_size, small_location_index,
                                                               large_location_index, p, mask_type, year_index)
        }
    }
  }
}


  produce_global_mean_lcs_cv_study_with_changing_mask_and_variables <- function(mask_type, p, year_indices)
{

    alpha <- 1.
    large_cell_size <- .3
    np <- import("numpy")
    eval_folder <- (strsplit(getwd(), "/lcs")[[1]])[1]
    small_to_large_locations <- np$load(paste(eval_folder, "cross_validation/data/large_small_.3_.1.npy", sep = "/"))
    number_of_locations <- dim(small_to_large_locations)[1]
  
    for(i in 480:number_of_locations)
    {
      print(i)
      large_location_index <- i
      small_location_index <- (small_to_large_locations[i,3]+1)
      print(large_location_index)
      current_condsim_folder <- paste(paste(paste(paste(paste("data/cell_size", as.character(large_cell_size), sep = "_"),
                                  mask_type, sep = "/"), "global_mean", sep = "/"), "location_index",
                                  sep = "/"), as.character(large_location_index-1), sep = "_")
      cv_folder <- paste((strsplit(getwd(), "/lcs"))[1], "cross_validation", sep = "/")
      current_condsim_folder <- paste(cv_folder, current_condsim_folder, sep = "/")
      ifelse(!dir.exists(file.path(current_condsim_folder)),
        dir.create(file.path(current_condsim_folder)),
        "Directory Exists")
      if((small_location_index != 0))
      {
        for(j in 1:length(year_indices))
        {
          year_index <- year_indices[j]
          condsim_file_name <- paste(paste("univariate_lcs_nugget_1e1_500_year", as.character(year_index-1),
                                   sep = "_"),  "211.npy", sep = "_")
          current_condsim_file <- paste(current_condsim_folder, condsim_file_name, sep = "/")
          produce_global_mean_lcs_with_changing_mask_cv_study(large_cell_size, small_location_index,
                                                               large_location_index, p, mask_type, year_index)
        }
    }
  }
}



alpha <- 1.8
mask_type <- "dense"
p <- .1
year_indices <- c(5,15,20,25)
#produce_fixed_smooth_lcs_cv_study_with_changing_mask_and_variables(alpha, mask_type, p, year_indices)
#produce_fixed_smooth_lcs_cv_study_with_changing_mask_and_variables_1_alpha(mask_type,p,year_indices)
#produce_full_mean_lcs_cv_study_with_changing_mask_and_variables(p, mask_type, year_indices)
#produce_global_mean_lcs_cv_study_with_changing_mask_and_variables(mask_type, p, year_indices)
location_index <- 2326
produce_full_mean_local_conditional_simulation_per_location_index_with_variables(location_index)