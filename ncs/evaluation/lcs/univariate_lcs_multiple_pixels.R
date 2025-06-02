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
    spatial_grid <- expand.grid(s1 = s1, s2 = s2)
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
    x <- interruptor(FUN = produce_lcs_per_pixel_via_mask, args = arglist, time.limit = 30, ALTFUN = alternative_lcs_per_pixel_via_mask)
    return(x)
}



produce_univariate_lcs_for_multiple_pixels <- function(indices, n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                     ref_image_name, neighbors, nrep, condsim_file_name)
{
  for(missing_index in indices)
  {
    print("missing index")
    print(missing_index)
    y <- produce_lcs_per_pixel_via_mask_interrupted(n, range, smooth, nugget, cov_mod, mask_file_name,
                                                                   ref_image_name, neighbors, nrep, missing_index)
    current_condsim_file <- paste(paste(condsim_file_name, as.character(missing_index), sep = "_"), "npy", sep = ".")
    np <- import("numpy")
    np$save(current_condsim_file, y)
  }
}


produce_univariate_lcs_image_for_multiple_pixels_with_variables <- function()

{
  smooth_values <- c(.5,1.,1.25,1.5,1.75)
  range_values <- c(1.75,1.5,.75,.5,.25)
  ref_numbers <- c(16,2,25,32,44)
  mask_numbers <- c(1837,2707,1429,402,509)
  n <- 20
  nugget <- 1e-5
  p <- .05
  cov_mod <- "brown"
  eval_folder <- (strsplit(getwd(), "/lcs"))[1]
  np <- import("numpy")
  for(i in 2:3)
  {
    print(i)
    ref_folder <- paste(paste(eval_folder, "diffusion_generation/data/conditional/ref_image", sep = "/"),
                      as.character(ref_numbers[i]), sep = "")
    mask_file_name <- paste(ref_folder, "mask.npy", sep = "/")
    ref_image_name <- paste(ref_folder, "ref_image.npy", sep = "/")
    neighbors <- 7
    nrep <- 1000
    mask <- np$load(mask_file_name)
    flatten_mask <- flatten_matrix(mask, n)
    observed_indices <- (1:n**2)[flatten_mask == 1]
    print(observed_indices)
    unobserved_indices <- (1:n**2)[-observed_indices]
    print(unobserved_indices)
    condsim_file_name <- paste(paste(paste(paste(ref_folder, "lcs/univariate_lcs_nugget_1e5_range", sep = "/"), as.character(range_values[i],
                                sep = "_"), "smooth", sep = "_"), as.character(smooth_values[i]), sep = "_"), "_nrep_1000", sep = "")
    indices <- unobserved_indices
    produce_univariate_lcs_for_multiple_pixels(indices, n, range_values[i], smooth_values[i], nugget, cov_mod,
                                                      mask_file_name, ref_image_name, neighbors, nrep,
                                                      condsim_file_name)
  }
}



produce_univariate_lcs_for_multiple_pixels_with_variables <- function()

{
  print("enter")
  smooth_values <- c(.5,1.,1.25,1.5,1.75)
  range_values <- c(1.75,1.5,.75,.5,.25)
  ref_numbers <- c(16,2,25,32,44)
  mask_numbers <- c(1837,2707,1429,402,509)
  indices <- c((14*20+17+1),(9*20+9+1), (3*20+16+1),(6*20+13+1),(8*20+4+1))
  n <- 20
  nugget <- 1e-5
  p <- .05
  cov_mod <- "brown"
  eval_folder <- (strsplit(getwd(), "/lcs"))[1]
  for(i in 1:2)
  {
    ref_folder <- paste(paste(eval_folder, "diffusion_generation/data/conditional/ref_image", sep = "/"),
                      as.character(ref_numbers[i]), sep = "")
    mask_file_name <- paste(ref_folder, "mask.npy", sep = "/")
    ref_image_name <- paste(ref_folder, "ref_image.npy", sep = "/")
    neighbors <- 7
    nrep <- 1000
    print(ref_folder)
    condsim_file_name <- paste(paste(paste(paste(ref_folder, "lcs/univariate_lcs_nugget_1e5_range", sep = "/"), as.character(range_values[i],
                                sep = "_"), "smooth", sep = "_"), as.character(smooth_values[i]), sep = "_"), "_nrep_1000", sep = "")
    print(condsim_file_name)
    produce_univariate_lcs_for_multiple_pixels(indices[i], n, range_values[i], smooth_values[i], nugget, cov_mod,
                                                      mask_file_name, ref_image_name, neighbors, nrep,
                                                      condsim_file_name)
  }
}


produce_univariate_lcs_image_for_multiple_pixels_with_variables()