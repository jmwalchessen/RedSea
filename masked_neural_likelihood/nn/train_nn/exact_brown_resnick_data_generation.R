source("simu_Dombry_et_al.R")
library(reticulate)
library(parallel)

args = commandArgs(trailingOnly=TRUE)
n <- as.numeric(args[1])
cell_size <- as.numeric(args[2])
number_of_reps <- as.numeric(args[3])
image_file_name <- args[4]
number_of_masks <- as.numeric(args[5])
parameter_file <- args[6]
np <- import("numpy")
parameters <- np$load(parameter_file)
number_of_parameter <- dim(parameters)[1]
parameter_dim <- dim(parameters)[2]
image_file_name <- paste("data/one_tenth/15_by_15/images", image_file_name, sep = "/")

produce_coordinates <- function(n, cell_size)
{
  x <- seq(cell_size, n*cell_size, cell_size)
  y <- seq(cell_size, n*cell_size, cell_size)
  coord <- as.matrix(expand.grid(x,y))
  return(coord)  
}

exact_simulation_with_variogram <- function(coord, range, smooth, parameter_index, nrep, npfile)
{
    vario <- function(x) 2*((sqrt(sum(x^2))/range)**smooth)
    res <- simu_extrfcts(model="brownresnick", no.simu=nrep, dof=1.5, coord=coord, vario = vario)
    y <- res$res
    dim(y) <- c(nrep,n**2)
    npfile <- paste(paste(npfile, as.character(parameter_index), sep = "_"), "npy", sep = ".")
    np$save(npfile, y)
}

exact_simulation_with_semivariogram <- function(coord, range, smooth, parameter_index, nrep, nmask, npfile)
{
    vario <- function(x) (sqrt(sum(x^2))/range)**smooth
    tnrep <- nrep*nmask
    res <- simu_extrfcts(model="brownresnick", no.simu=tnrep, dof=1.5, coord=coord, vario = vario)
    y <- res$res
    dim(y) <- c(nmask,nrep, n**2)
    npfile <- paste(paste(npfile, as.character(parameter_index), sep = "_"),  "npy", sep = ".")
    np$save(npfile, y)
}

parallelize_simulated_data <- function()
{
    cores <- (detectCores(logical = TRUE)-1)
    cluster <- makeCluster(cores)
    clusterCall(cluster, function() library(SpatialExtremes))
    clusterExport(cluster, c("n", "exact_simulation_with_semivariogram",
                             "number_of_reps", "parameters", "number_of_masks",
                             "image_file_name", "coords", "image_file_name"))

    start_time <- Sys.time()
    mclapply(1:number_of_parameter, function(parameter_index)
                            exact_simulation_with_semivariogram(coords, parameters[parameter_index,1], parameters[parameter_index,2],
                                                                parameter_index, number_of_reps, number_of_masks, image_file_name), mc.cores = cores)
    stopCluster(cluster)
    end_time <- Sys.time()
    print(end_time - start_time)
}

coords <- produce_coordinates(n, cell_size)
parameter_index <- 1
exact_simulation_with_semivariogram(coords, parameters[parameter_index,1], parameters[parameter_index,2],
                                                                parameter_index, number_of_reps, number_of_masks, image_file_name)
parallelize_simulated_data()