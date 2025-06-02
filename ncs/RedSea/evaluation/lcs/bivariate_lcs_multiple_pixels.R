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

order_bivariate_neighbors <- function(id_matrix, neighbors_size)
{
  neighborsk <- as.vector(unique(c(id_matrix[1,1:3], id_matrix[2,1:3])))
  extra_neighbors <- as.vector(unique(c(id_matrix[1,4:7], id_matrix[2,4:7])))
  if(length(neighborsk) == as.integer(neighbors_size))
  {
    return(neighborsk)
  }
  else
  {
    extra_size <- neighbors_size - as.integer(length(neighborsk))
    extra_neighbors_size <- length(extra_neighbors)
    indices <- (sample(1:extra_neighbors_size, extra_size))
    neighbors <- c(neighborsk, as.vector(extra_neighbors[indices]))
    return(neighbors)

  }
}

bivariate_located_neighboring_pixels <- function(observed_spatial_grid, k, key_location)
{
  m <- dim(observed_spatial_grid)[1]
  if(as.integer(k) == as.integer(m))
  {
    id_matrix <- 1:m
  }
  else {
    knn <- kNN(observed_spatial_grid, k = as.integer(k), query = key_location)
    id_matrix <- knn$id
  }
  bneighbors <- order_bivariate_neighbors(id_matrix, k)
  return(bneighbors)
}


bivariate_lcs_per_pixel <- function(observed_spatial_grid, observations, k, key_location1, key_location2,
                                    cov_mod, nugget, range, smooth, nrep)
{
    two_key_locations <- data.frame(s1 = c(as.numeric(key_location1$s1), as.numeric(key_location2$s1)),
                                    s2 = c(as.numeric(key_location1$s2), as.numeric(key_location2$s2)))
    id_matrix <- as.matrix(bivariate_located_neighboring_pixels(observed_spatial_grid, k, two_key_locations))
    cond_data <- observations[id_matrix]
    cond_coord <- observed_spatial_grid[id_matrix,]
    output <- SpatialExtremes::condrmaxstab(nrep, coord = two_key_locations,
              cond.coord = cond_coord,
              cond.data = cond_data,
              cov.mod = cov_mod, 
              nugget = nugget, 
              range = range,
              smooth = smooth)
    condsim <- output$sim
    print(condsim[1:10])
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

alternative_bivariate_lcs_per_pixel_via_mask <- function(argsList)
{
    return(array(NA, dim = c(1, argsList$nrep)))
}

produce_bivariate_lcs_per_pixel_via_mask <- function(argsList)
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
    missing_index1 <- argsList$missing_index1
    missing_index2 <- argsList$missing_index2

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
    if((is.element(missing_index1, observed_indices) | is.element(missing_index2, observed_indices)))
    {
      condsim <- vec()
    }
    else {
      observed_spatial_grid <- spatial_grid[observed_indices,]
      observations <- ref_image[observed_indices]
      unobserved_indices <- (1:n**2)[-observed_indices]
      unobserved_observations <- ref_image[unobserved_indices]
      unobserved_spatial_grid <- spatial_grid[unobserved_indices,]
      key_location1 <- spatial_grid[missing_index1,]
      key_location2 <- spatial_grid[missing_index2,]
      condsim <- bivariate_lcs_per_pixel(observed_spatial_grid, observations, neighbors,
                                         key_location1, key_location2, cov_mod, nugget,
                                         range, smooth, nrep)
      print(condsim[0:10])
    }
    return(condsim)
}


produce_bivariate_lcs_per_pixel_via_mask_interrupted <- function(n, range, smooth, nugget, cov_mod, mask_file_name, ref_image_name,
                                                                 neighbors, nrep, missing_index1, missing_index2)
{
    x <- interruptor(FUN = produce_bivariate_lcs_per_pixel_via_mask, args = list(n = n, range = range, smooth = smooth,
                                                                       nugget = nugget, cov_mod = cov_mod,
                                                                       mask_file_name = mask_file_name,
                                                                       ref_image_name = ref_image_name,
                                                                       neighbors = neighbors, nrep = nrep,
                                                                       missing_index1 = missing_index1,
                                                                       missing_index2 = missing_index2),
                                                                       time.limit = 60, ALTFUN = alternative_bivariate_lcs_per_pixel_via_mask)
    return(x)
}






produce_bivariate_lcs_for_multiple_pixels <- function(indices1, indices2, n, range, smooth, nugget, cov_mod,
                                                      mask_file_name, ref_image_name, neighbors, nrep,
                                                      condsim_file_name)
{
  m <- length(indices1)
  for(i in 1:m)
  {
    missing_index1 <- indices1[i]
    missing_index2 <- indices2[i]
      if((missing_index1 != missing_index2))
      {
        y <- produce_bivariate_lcs_per_pixel_via_mask_interrupted(n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                ref_image_name, neighbors, nrep, missing_index1,
                                                                missing_index2)
        print(dim(y))
        current_condsim_file <- paste(paste(paste(condsim_file_name, as.character((missing_index1-1)), sep = "_"),
                                          as.character((missing_index2-1)), sep = "_"), "npy", sep = ".")
        np <- import("numpy")
        np$save(current_condsim_file, y)
      }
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


produce_full_mean_bivariate_lcs_per_location_index_with_variables <- function(location_index)
{ 
    np <- import("numpy")
    n <- 20
    cell_size <- .1
    nugget <- 1e-5
    nrep <- 4000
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
    print(dim(mean_nl_estimates))
    range <- mean_nl_estimates[location_index,1]
    smooth <- mean_nl_estimates[location_index,2]
    indices <- return_missing_interior_indices(mask, boundary_mask, n)
    indices1 <- sample(indices, size = 100)
    indices2 <- sample(indices, size = 100)
    ref_image_name <- "temporary_ref_image.npy"
    mask_file_name <- "temporary_mask.npy"
    np$save(mask_file_name, mask)
    np$save(ref_image_name, log(maxima))
    condsim_file_name <- "bivariate_lcs_nugget_1e5_4000"
    eval_folder <- strsplit(getwd(), "/lcs")[1]
    location_folder <- paste(paste(eval_folder, "data/location_index", sep = "/"),
                            as.character(location_index-1), sep = "_")
    current_condsim_file_name <- paste(location_folder, condsim_file_name,
                                                    sep = "/")
    produce_bivariate_lcs_for_multiple_pixels(indices1, indices2, n, range, smooth, nugget, cov_mod, mask_file_name,
                                              ref_image_name, neighbors, nrep, current_condsim_file_name)
}

produce_full_mean_bivariate_lcs_per_location_index_with_variables(3774)