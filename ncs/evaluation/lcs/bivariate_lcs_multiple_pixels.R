library(dbscan)
library("parallel")
library("reticulate")
library(SpatialExtremes)
library(R.utils)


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
    smooth <- as.numeric(argsList$smooth)
    nugget <- as.numeric(argsList$nugget)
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
    print(ref_image)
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
    argsList <- list(n = n, range = range, smooth = smooth, nugget = nugget, cov_mod = cov_mod,
                                                                       mask_file_name = mask_file_name,
                                                                       ref_image_name = ref_image_name,
                                                                       neighbors = neighbors, nrep = nrep,
                                                                       missing_index1 = missing_index1,
                                                                       missing_index2 = missing_index2)
    x <- interruptor(FUN = produce_bivariate_lcs_per_pixel_via_mask, args = argsList,
                                                                       time.limit = 60, ALTFUN = alternative_bivariate_lcs_per_pixel_via_mask)
    return(x)
}






produce_bivariate_lcs_for_multiple_pixels <- function(indices1, indices2, n, range, smooth, nugget, cov_mod,
                                                      mask_file_name, ref_image_name, neighbors, nrep,
                                                      condsim_file_name)
{
  m <- (length(indices1)+1)
  print(m)

  missing_index1 <- indices1[1]
  missing_index2 <- indices2[1]
  print(missing_index1)
  print(missing_index2)
    if((missing_index1 != missing_index2))
    {
      y <- produce_bivariate_lcs_per_pixel_via_mask_interrupted(n, range, smooth, nugget, cov_mod, mask_file_name,
                                                              ref_image_name, neighbors, nrep, missing_index1,
                                                              missing_index2)
      current_condsim_file <- paste(paste(paste(condsim_file_name, as.character((missing_index1-1)), sep = "_"),
                                        as.character((missing_index2-1)), sep = "_"), "npy", sep = ".")
      np <- import("numpy")
      np$save(current_condsim_file, y)
}

}

produce_bivariate_lcs_for_multiple_pixels_with_variables <- function()

{
  smooth_values <- c(.5,1.,1.25,1.5,1.75)
  range_values <- c(1.75,1.5,.75,.5,.25)
  ref_numbers <- c(16,2,25,32,44)
  mask_numbers <- c(1837,2707,1429,402,509)
  indices1 = c((6*20+10+1),(8*20+11+1), (17*20+18+1),(1*20+14+1),(13*20+7+1))
  indices2 = c((4*20+14+1),(10*20+13+1),(15*20+16+1),(1*20+12+1),(14*20+5+1))
  n <- 20
  nugget <- 1e-5
  p <- .05
  cov_mod <- "brown"
  eval_folder <- (strsplit(getwd(), "/lcs"))[1]
  for(i in 4:5)
  {
    ref_folder <- paste(paste(eval_folder, "diffusion_generation/data/conditional/ref_image", sep = "/"),
                      as.character(ref_numbers[i]), sep = "")
    
    mask_file_name <- paste(ref_folder, "mask.npy", sep = "/")
    ref_image_name <- paste(ref_folder, "ref_image.npy", sep = "/")
    neighbors <- 7
    nrep <- 1000
    condsim_file_name <- paste(paste(paste(paste(ref_folder, "lcs/bivariate_lcs_nugget_1e5_range", sep = "/"), as.character(range_values[i],
                                sep = "_"), "smooth", sep = "_"), as.character(smooth_values[i]), sep = "_"), "_nrep_1000", sep = "")
    print(condsim_file_name)
    produce_bivariate_lcs_for_multiple_pixels(indices1[i], indices2[i], n, range_values[i], smooth_values[i], nugget, cov_mod,
                                                      mask_file_name, ref_image_name, neighbors, nrep,
                                                      condsim_file_name)
  }
}


produce_bivariate_lcs_for_multiple_pixels_with_variables()