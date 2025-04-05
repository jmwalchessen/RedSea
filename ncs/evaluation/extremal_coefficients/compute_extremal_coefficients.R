library(SpatialExtremes)
library(reticulate)

np <- import("numpy")

produce_coordinates <- function(n, cell_size)
{
  x <- seq(from = cell_size, to = n*cell_size, by = cell_size)
  y <- seq(cell_size, n*cell_size, cell_size)
  coord <- as.matrix(expand.grid(x,y))
  return(coord)  
}


approximate_simulation <- function(coord, range, smooth, nrep, n)
{
    y <- rmaxstab(n = nrep, coord = coord, cov.mod = "brown", range = range, smooth = smooth)
    dim(y) <- c(nrep, n**2)
    return(y)
}

generate_brown_resnick_process <- function(range, smooth, number_of_replicates, n, cell_size)
{
    coord <- produce_coordinates(n, cell_size)
    brimages <- approximate_simulation(coord, range, smooth, number_of_replicates, n)
    return(brimages)
}

process_ncs <- function(ncs_images, n, padded_n)
{
    pad_size <- as.integer((padded_n-n)/2)
    included_indices <- seq((pad_size+1),(padded_n-pad_size),1)
    ncs_images <- ncs_images[,,included_indices,included_indices]
    return(ncs_images)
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

compute_true_extremal_coefficients_with_variables <- function()
{
    number_of_replicates <- 4000
    range_values <- c(.75,.95,.95,.55,.55)
    smooth_values <- c(1.75,1.55,1.95,1.95,1.55)
    cell_size <- .1
    n <- 20
    nbins <- 100
    data_folder <- "data/unconditional/true"

    for(i in 1:length(range_values))
    {
        ext_file <- paste(paste(paste(paste(data_folder, "true_extremal_matrix_range", sep = "/"), as.character(range_values[i]), sep = "_"), "smooth", sep = "_"),
                          as.character(smooth_values[i]), sep = "_")
        compute_true_extremal_coefficient(number_of_replicates,
                                          range_values[i], smooth_values[i], nbins,
                                          ext_file, n, cell_size)
    }
}



compute_ncs_extremal_coefficient <- function(range, smooth, nbins, ext_file, n, padded_n,
                                             cell_size, model_version, p_begin, p_end, nrep)
{

    coord <- produce_coordinates(n, cell_size)
    evaluate_folder <- (strsplit(getwd(), "/extremal_coefficients")[[1]])[1]
    ncs_file_name <- paste(paste(paste(paste(paste(paste(paste(paste(evaluate_folder,
                          "diffusion_generation/data/unconditional", sep = "/"),
                          model_version, sep = "/"), "unconditional",sep = "/"), model_version, sep = "_"),
                          "ncs_images_range", sep = "_"), as.character(range), sep = "_"), "smooth", sep = "_"),
                          as.character(smooth), sep = "_")
    ncs_file_name <- paste(paste(paste(paste(paste(ncs_file_name, "p", sep = "_"), as.character(p_begin), sep = "_"),
                           as.character(p_end), sep = "_"), as.character(nrep), sep = "_"), "npy", sep = ".")
    ncs_images <- exp(process_ncs(np$load(ncs_file_name), n, padded_n))
    dim(ncs_images) <- c(nrep,n**2)
    mado <- madogram(data = ncs_images, coord = as.matrix(coord), which = "ext", n.bins = nbins)
    np$save(ext_file, mado)
}


compute_ncs_extremal_coefficients_with_variables <- function()
{
    range_values <- c(.75,.95,.95,.55,.55)
    smooth_values <- c(1.75,1.55,1.95,1.95,1.55)
    nbins <- 100
    n <- 20
    padded_n <- 24
    cell_size <- .1
    model_version <- "model1"
    p_begin <- .01
    p_end <- .1
    nrep <- 4000
    data_folder <- paste("data/unconditional", model_version, sep = "/")
    
    for(i in 1:length(range_values))
    {
        ext_file <- paste(paste(paste(paste(data_folder, "ncs_extremal_matrix_range", sep = "/"), as.character(range_values[i]), sep = "_"), "smooth", sep = "_"),
                          as.character(smooth_values[i]), sep = "_")
        ext_file <- paste(paste(paste(paste(paste(ext_file, "p", sep = "_"), as.character(p_begin), sep = "_"),
                           as.character(p_end), sep = "_"), as.character(nbins), sep = "_"), "npy", sep = ".")
        print(ext_file)
        compute_ncs_extremal_coefficient(range_values[i], smooth_values[i], nbins, ext_file, n,
                                         padded_n, cell_size, model_version, p_begin, p_end, nrep)
    }
}


compute_true_extremal_coefficients_with_variables()