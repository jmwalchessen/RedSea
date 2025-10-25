library(reticulate)
library(splines)
source("process_red_sea_data.R")

np <- import("numpy")
home_folder <- "home/julia/Dropbox/RedSea/masked_neural_likelihood/evaluate_nn"
data_folder <- "data/one_tenth/20_by_20/model2"
cell_size <- .1
n <- 10
center_longitudes <- np$load("center_longitudes.npy")
center_latitudes <- np$load("center_latitudes.npy")
working_directory <- (strsplit(getwd(), "/parameter_estimates")[[1]])[1]
multiple_params_file <- paste(paste(working_directory, data_folder, sep = "/"),
                              "gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy", sep = "/")
multi_params <- np$load(multiple_params_file)
range_params <- multi_params[,,2]
smooth_params <- multi_params[,,1]
location_index <- 1037
window_matrix <- return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
window_indices <- window_matrix[,,3]
dim(window_indices) <- n**2
window_indices <- window_indices[window_indices > 0]
local_range_params <- range_params[window_indices,]


years <- rep(seq(1,31),dim(local_range_params)[1])
dim(local_range_params) <- c(31*dim(local_range_params)[1])
print(dim(local_range_params))
j <- 1
trainData <- data.frame("year" = years, "range" = local_range_params)
fit.train = lm(log(range) ~ poly(year,j), data=trainData)
spline_fit <- lm(log(range) ~ bs(year, knots=NULL), data = trainData)
print(fit.train$coefficients)

local_log_regression <- function(location_index, n, j, k)
{
    window_matrix <- return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    window_indices <- window_matrix[,,3]
    dim(window_indices) <- n**2
    window_indices <- window_indices[window_indices > 0]
    local_smooth_params <- smooth_params[window_indices,]
    years <- rep(seq(1,31),dim(local_smooth_params)[1])
    dim(local_smooth_params) <- c(31*dim(local_smooth_params)[1])
    trainData <- data.frame("year" = years, "smooth" = local_smooth_params)
    fit.train = lm(log(smooth) ~ poly(year,j), data=trainData)
    return(fit.train$coefficients[2])
}

local_range_log_regression <- function(location_index, n, j, k)
{
    window_matrix <- return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    window_indices <- window_matrix[,,3]
    dim(window_indices) <- n**2
    window_indices <- window_indices[window_indices > 0]
    local_range_params <- range_params[window_indices,]
    years <- rep(seq(1,31),dim(local_range_params)[1])
    dim(local_range_params) <- c(31*dim(local_range_params)[1])
    trainData <- data.frame("year" = years, "range" = local_range_params)
    fit.train = lm(log(range) ~ poly(year,j), data=trainData)
    return(fit.train$coefficients[2])
}

all_local_log_smooth_regression <- function(n,j)
{
    location_indices <- 4379
    lin_slopes <- c()
    for(i in 1:location_indices)
    {   
        lin_slopes[i] <- local_log_regression(i, n, j)
    }
    return(lin_slopes)
}

all_local_log_range_regression <- function(n,j)
{
    location_indices <- 4379
    lin_slopes <- c()
    for(i in 1:location_indices)
    {
        lin_slopes[i] <- local_range_log_regression(i, n, j)
    }
    return(lin_slopes)
}


local_log_regression_intercept <- function(location_index, n, j, k)
{
    window_matrix <- return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    window_indices <- window_matrix[,,3]
    dim(window_indices) <- n**2
    window_indices <- window_indices[window_indices > 0]
    local_smooth_params <- smooth_params[window_indices,]
    years <- rep(seq(1,31),dim(local_smooth_params)[1])
    dim(local_smooth_params) <- c(31*dim(local_smooth_params)[1])
    trainData <- data.frame("year" = years, "smooth" = local_smooth_params)
    fit.train = lm(log(smooth) ~ poly(year,j), data=trainData)
    return(fit.train$coefficients[1])
}

local_range_log_regression_intercept <- function(location_index, n, j, k)
{
    window_matrix <- return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    window_indices <- window_matrix[,,3]
    dim(window_indices) <- n**2
    window_indices <- window_indices[window_indices > 0]
    local_range_params <- range_params[window_indices,]
    years <- rep(seq(1,31),dim(local_range_params)[1])
    dim(local_range_params) <- c(31*dim(local_range_params)[1])
    trainData <- data.frame("year" = years, "range" = local_range_params)
    fit.train = lm(log(range) ~ poly(year,j), data=trainData)
    return(fit.train$coefficients[1])
}

all_local_log_smooth_regression_intercept <- function(n,j)
{
    location_indices <- 4379
    lin_intercept <- c()
    for(i in 1:location_indices)
    {   
        lin_intercept[i] <- local_log_regression_intercept(i, n, j)
    }
    return(lin_intercept)
}

all_local_log_range_regression_intercept <- function(n,j)
{
    location_indices <- 4379
    lin_intercept <- c()
    for(i in 1:location_indices)
    {
        lin_intercept[i] <- local_range_log_regression_intercept(i, n, j)
    }
    return(lin_intercept)
}

n <- 10
j <- 1
lin_intercept <- all_local_log_range_regression_intercept(n,j)
print(dim(lin_intercept))
np$save("range_log_linear_regression_intercept.npy", lin_intercept)