library(reticulate)

wd <- getwd()
evaluate_nn_folder <- strsplit(wd, "/parameter_estimates")[1]
param_file <- paste(evaluate_nn_folder,
                    "data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy",
                    sep = "/")
np <- import("numpy")
params <- np$load(param_file)
paramts <- ts(data = params[1001,,1], start = 1, end = 31, frequency = 1)
deparamts <- decompose(paramts)

plot(deparamts, main = "Yearly Parameter Estimates (Range)", ylab = "range")