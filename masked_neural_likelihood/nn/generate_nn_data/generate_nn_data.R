library(SpatialExtremes)
library(jsonlite)
library(lhs)
library(parallel)
library(reticulate)

nn <- 15
n.beginning <- .1
n.end <- 1.5
x <- y <- seq(n.beginning, n.end, length = nn)
coord <- expand.grid(x,y)
cov.type <- "brown"
number_of_reps <- 500
version <- "model1"

number_of_parameters <- 3000
local_folder <- "data/one_tenth/15_by_15"
parameters_file_name <- paste(paste(paste(paste(paste(local_folder, "nn/15_by_15/", sep = "/"), 
                                                as.character(version), sep = "/"), "data", sep = "/"), "train", sep = "/"),
                              "train_lhs_parameters_15_by_15_3000.npy", sep = "/")
false_parameters_file_name <- paste(paste(paste(paste(paste(local_folder, "nn/15_by_15/", sep = "/"), 
                                                      as.character(version), sep = "/"), "data", sep = "/"), "train", sep = "/"),
                                    "train_false_parameters_indices_15_by_15_3000.npy", sep = "/")


np <- import("numpy")

data_y <- np$load(parameters_file_name)
#np$save(parameters_file_name, data_y)

image_name <- paste(paste(as.character(nn), "by", sep = "_"), as.character(nn), sep = "_")

#false_indices_matrix <- matrix(NA, nrow = number_of_reps, ncol = number_of_parameters)
#for (i in 1:number_of_reps)
#{
#false_indices_matrix[i,] <- sample(number_of_parameters, number_of_parameters)
#}

#np$save(false_parameters_file_name, false_indices_matrix)
false_indices_matrix <- np$load(false_parameters_file_name)

simu_samp_per_parameter_pair <- function(data_y, false_indices_matrix, observation_number, number_of_reps, nn, coord, 
                                         cov.type)
{
  simu.data <- list()
  y_matrix <- array(rmaxstab(number_of_reps, coord, cov.mod = cov.type, range = data_y[observation_number,1], 
                             smooth = data_y[observation_number, 2]), dim = c(number_of_reps, nn, nn))
  for(i in 1:number_of_reps)
  {
    simu.data[[i]] <- list("y" = y_matrix[i,,], "parameters" = c(data_y[observation_number,1], 
                                                                 data_y[observation_number,2]), "class" = c(1))
    false_ii <- false_indices_matrix[i, observation_number]
    simu.data[[number_of_reps + i]] <- list("y" = y_matrix[i,,], "parameters" = c(data_y[false_ii,1], data_y[false_ii, 2]), 
                                            "class" = c(0))
  }
  
  data_list_name <- paste(paste(paste(paste(paste(paste(local_folder, "nn", sep = "/"), 
                                                  image_name, sep = "/"),
                                            "final_version/data/train/train_samples_25_by_25_3000_reps_500_", 
                                            sep = "/"), as.character(observation_number), sep = "_"), sep = "_"),
                          "json", sep = ".")
  write_json(simu.data, data_list_name)
  
}

ipreds <- c(1172, 1901, 2001, 2101, 2201, 2301, 2401, 2501, 2601, 2701, 2801, 2901)
cores <- (detectCores(logical = TRUE)-2)
print("number of cores")
print(cores)
cluster <- makeCluster(cores)
clusterCall(cluster, function() library(SpatialExtremes))
clusterExport(cluster, c("nn", "coord", "data_y", "simu_samp_per_parameter_pair", "ipreds",
                         "number_of_reps", "cov.type", "rmaxstab", "write_json", "false_indices_matrix", "local_folder", "image_name"))

start_time <- Sys.time()
parSapply(cluster, ipreds, function(m)
{simu_samp_per_parameter_pair(data_y, false_indices_matrix, m, number_of_reps, nn, coord, cov.type)})
stopCluster(cluster)
end_time <- Sys.time()
print(end_time - start_time)