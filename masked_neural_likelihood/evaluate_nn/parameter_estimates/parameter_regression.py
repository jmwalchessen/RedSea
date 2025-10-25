import numpy as np
import sklearn
from append_directories import *
import sys
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from sklearn.linear_model import LinearRegression
from process_red_sea_data import *


home_folder = "/home/julia/Dropbox/RedSea/masked_neural_likelihood/evaluate_nn"
data_folder = "data/one_tenth/20_by_20/model2"
multiple_params_file = (home_folder + "/" + data_folder + "/" +
                              "gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy")
multi_params = np.load(multiple_params_file)
centers = return_all_centers()
center_longitudes = centers[0]
center_latitudes = centers[1]
cell_size = .1
n = 20
location_index = 1000
window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
location_indices = (window_matrix[:,:,2].reshape((n**2)))
location_indices = (location_indices[location_indices != -1]).astype(int)
window_mles = multi_params[location_indices,:,:]
years = np.tile((np.array([i for i in range(0,31)])).reshape((1,31)), reps = (window_mles.shape[0],1))
flattened_years = years.reshape((31*window_mles.shape[0],1))
range_mles = window_mles[:,:,0].reshape((31*window_mles.shape[0],1))
linmodel = LinearRegression().fit(flattened_years, np.log(range_mles))
print(linmodel) 
